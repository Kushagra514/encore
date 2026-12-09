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

