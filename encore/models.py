"""Baselines. Every model exposes fit(train_df) and rank(uids, k) -> (len(uids), k) item ids."""

from __future__ import annotations

import numpy as np
import polars as pl
import scipy.sparse as sp


class Popularity:
    """Global top-k by time-decayed event count (Yambda's popularity baseline).

    Each train event gets weight 0.9 ** (age / window), age measured back from the last train event.
    window_hours=0 means plain counts.
    """

    def __init__(self, window_hours: float = 0.0):
        self.window_hours = window_hours

    def fit(self, train: pl.DataFrame) -> "Popularity":
        t_max = train["timestamp"].max()
        if self.window_hours == 0:
            w = pl.lit(1.0)
        else:
            w = (np.log(0.9) * (t_max - pl.col("timestamp")).cast(pl.Float64) / (self.window_hours * 3600)).exp()
        s = train.group_by("item_id").agg(w.sum().alias("score") if self.window_hours else pl.len().alias("score"))
        s = s.sort(["score", "item_id"], descending=[True, False])
        self.order = s["item_id"].to_numpy()
        self.n_items = len(self.order)
        return self

    def rank(self, uids: np.ndarray, k: int) -> np.ndarray:
        return np.broadcast_to(self.order[:k], (len(uids), k)).copy()


class PersonalPopularity:
    """The user's own most-played tracks (time-decayed counts), backfilled with global popularity.

    About 68% of test-day listen+ events are re-listens of a track the user played in train, so this
    "repeat" baseline is the honest bar for any personalised model on this dataset.
    """

    def __init__(self, window_hours: float = 0.0):
        self.window_hours = window_hours

    def fit(self, train: pl.DataFrame) -> "PersonalPopularity":
        self.glob = Popularity(self.window_hours).fit(train)
        t_max = train["timestamp"].max()
        if self.window_hours == 0:
            w = pl.lit(1.0)
        else:
            w = (np.log(0.9) * (t_max - pl.col("timestamp")).cast(pl.Float64) / (self.window_hours * 3600)).exp()
        s = (train.group_by("uid", "item_id").agg(w.sum().alias("score"))
             .sort(["uid", "score", "item_id"], descending=[False, True, False])
             .group_by("uid", maintain_order=True).head(200)
             .group_by("uid", maintain_order=True).agg("item_id"))
        self.hist = dict(zip(s["uid"].to_list(), s["item_id"].to_list()))
        self.n_items = self.glob.n_items
        return self

    def rank(self, uids: np.ndarray, k: int) -> np.ndarray:
        fill = self.glob.order[: 2 * k]
        out = np.empty((len(uids), k), dtype=np.int64)
        for i, u in enumerate(uids):
            own = self.hist.get(int(u), [])[:k]
            if len(own) < k:
                own_set = set(own)
                own = own + [x for x in fill if x not in own_set][: k - len(own)]
            out[i] = own
        return out


class Indexer:
    """Dense 0..n-1 ids for users and items seen in train."""

    def __init__(self, train: pl.DataFrame):
        self.users = np.sort(train["uid"].unique().to_numpy())
        self.items = np.sort(train["item_id"].unique().to_numpy())

    def u(self, uids) -> np.ndarray:
        idx = np.searchsorted(self.users, uids)
        assert np.all(self.users[np.minimum(idx, len(self.users) - 1)] == uids), "unknown user"
        return idx

    def i(self, items) -> np.ndarray:
        return np.searchsorted(self.items, items)

    def matrix(self, train: pl.DataFrame, weighting: str = "log") -> sp.csr_matrix:
        """User x item matrix of event counts c, transformed by `weighting` (log: 1 + log c; raw: c; binary)."""
        agg = train.group_by("uid", "item_id").agg(pl.len().alias("c"))
        r, c = self.u(agg["uid"].to_numpy()), self.i(agg["item_id"].to_numpy())
        v = agg["c"].to_numpy().astype(np.float32)
        if weighting == "log":
            v = 1.0 + np.log(v)
        elif weighting == "binary":
            v = np.ones_like(v)
        elif weighting != "raw":
            raise ValueError(weighting)
        return sp.csr_matrix((v, (r, c)), shape=(len(self.users), len(self.items)), dtype=np.float32)


class ALS:
    """Implicit-feedback ALS (Hu, Koren & Volinsky 2008) via the `implicit` library, CPU."""

    def __init__(self, factors=64, regularization=0.01, alpha=1.0, iterations=15, weighting="log", seed=0, threads=4):
        self.kw = dict(factors=factors, regularization=regularization, alpha=alpha, iterations=iterations,
                       random_state=seed, num_threads=threads, calculate_training_loss=False)
        self.weighting = weighting

    def fit(self, train: pl.DataFrame) -> "ALS":
        from implicit.cpu.als import AlternatingLeastSquares

        self.idx = Indexer(train)
        self.X = self.idx.matrix(train, self.weighting)
        self.model = AlternatingLeastSquares(**self.kw)
        self.model.fit(self.X, show_progress=False)
        self.n_items = len(self.idx.items)
        return self

    def rank(self, uids: np.ndarray, k: int, batch: int = 64) -> np.ndarray:
        rows = self.idx.u(uids)
        out = np.empty((len(uids), k), dtype=np.int64)
        for s in range(0, len(rows), batch):
            r = rows[s : s + batch]
            ids, _ = self.model.recommend(r, self.X[r], N=k, filter_already_liked_items=False)
            out[s : s + batch] = self.idx.items[ids]
        return out



class EASE:
    """EASE (Steck 2019) restricted to the `n_top` most-played train items; closed form, solved with torch.

    B = I - P / diag(P), P = (X^T X + lambda I)^-1, X = user x top-item matrix (log-count weights).
    Items outside the top set can never be recommended; coverage is still reported against all train items.
    """

    def __init__(self, n_top=15000, lam=500.0, weighting="log", device=None):
        self.n_top, self.lam, self.weighting, self.device = n_top, lam, weighting, device

    def fit(self, train: pl.DataFrame) -> "EASE":
        import torch

        dev = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.n_items = train["item_id"].n_unique()
        top = train.group_by("item_id").agg(pl.len().alias("n")).sort(["n", "item_id"], descending=[True, False])
        self.items = np.sort(top["item_id"].head(self.n_top).to_numpy())
        sub = train.filter(pl.col("item_id").is_in(self.items.tolist()))
        self.users = np.sort(train["uid"].unique().to_numpy())
        agg = sub.group_by("uid", "item_id").agg(pl.len().alias("c"))
        r = np.searchsorted(self.users, agg["uid"].to_numpy())
        c = np.searchsorted(self.items, agg["item_id"].to_numpy())
        v = agg["c"].to_numpy().astype(np.float32)
        v = 1 + np.log(v) if self.weighting == "log" else np.ones_like(v)
        self.X = sp.csr_matrix((v, (r, c)), shape=(len(self.users), len(self.items)), dtype=np.float32)
        if dev == "cuda":
            torch.cuda.empty_cache()
        G = torch.from_numpy((self.X.T @ self.X).toarray()).to(dev)
        G.diagonal().add_(self.lam)
        Lc = torch.linalg.cholesky(G)  # G is symmetric positive definite (lambda > 0)
        del G
        P = torch.cholesky_inverse(Lc)  # inverse needs ~3 n_top^2 floats on the GPU
        del Lc
        d = P.diagonal().clone()
        P.div_(-d[None, :])  # in place
        P.diagonal().zero_()
        self.B = P
        self.dev = dev
        return self

    def rank(self, uids: np.ndarray, k: int, batch: int = 1024) -> np.ndarray:
        import torch

        rows = np.searchsorted(self.users, uids)
        out = np.empty((len(uids), k), dtype=np.int64)
        for s in range(0, len(rows), batch):
            x = torch.from_numpy(self.X[rows[s : s + batch]].toarray()).to(self.dev)
            idx = torch.topk(x @ self.B, k, dim=1).indices.cpu().numpy()
            out[s : s + batch] = self.items[idx]
        return out


class Cached:
    """A ranking produced earlier (saved by the runner as <name>_ranked.npz); fit() is a no-op."""

    def __init__(self, path, n_items: int):
        d = np.load(path)
        self.uids, self.ranked, self.n_items = d["uids"], d["ranked"], n_items

    def fit(self, train):
        return self

    def rank(self, uids, k):
        return self.ranked[np.searchsorted(self.uids, uids), :k]


class ReplayBlend:
    """First `n_replay` slots from the user's own history (PersonalPopularity order), the rest from `base`."""

    def __init__(self, replay: "PersonalPopularity", base, n_replay: int):
        self.replay, self.base, self.n_replay = replay, base, n_replay

    def fit(self, train):
        self.replay.fit(train)
        self.base.fit(train)
        self.n_items = max(self.replay.n_items, self.base.n_items)
        return self

    def rank(self, uids, k):
        rep = self.replay.rank(uids, k)
        base = self.base.rank(uids, k)
        out = np.empty((len(uids), k), dtype=np.int64)
        for i, u in enumerate(uids):
            own = [x for x in self.replay.hist.get(int(u), [])[: self.n_replay]]
            seen = set(own)
            rest = [x for x in base[i] if x not in seen]
            merged = own + rest
            if len(merged) < k:
                seen |= set(rest)
                merged += [x for x in rep[i] if x not in seen]
            out[i] = merged[:k]
        return out


class SeenFilter:
    """Wraps a model and drops items the user already interacted with in train (non-protocol variant)."""

    def __init__(self, base):
        self.base = base

    def fit(self, train):
        self.base.fit(train)
        g = train.group_by("uid").agg(pl.col("item_id").unique())
        self.seen = {u: set(v) for u, v in zip(g["uid"].to_list(), g["item_id"].to_list())}
        self.n_items = self.base.n_items
        return self

    def rank(self, uids, k, batch: int = 256):
        out = np.empty((len(uids), k), dtype=np.int64)
        for s in range(0, len(uids), batch):  # overfetch by the batch's largest history so k always survive
            ub = uids[s : s + batch]
            n = min(k + max(len(self.seen.get(int(u), ())) for u in ub), self.n_items)
            r = self.base.rank(ub, n)
            for i, u in enumerate(ub):
                seen = self.seen.get(int(u), set())
                keep = [x for x in r[i] if x not in seen][:k]
                assert len(keep) == k, "not enough unseen items"
                out[s + i] = keep
        return out
