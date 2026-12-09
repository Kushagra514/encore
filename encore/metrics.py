"""Ranking metrics, per user, so they can be bootstrapped.

Definitions follow Yambda's fixed benchmark code (benchmarks/yambda/evaluation/metrics.py):
- a ranked position is a hit if its item is anywhere in the user's target list;
- the ideal DCG assumes min(#targets, K) hits at the top, where #targets counts duplicates;
- Recall@k = hits in top-k / min(#targets, k);
- NDCG is averaged per user (mean of ratios), not a ratio of sums;
- Coverage@k = distinct items in anyone's top-k / number of items the model can rank.
"""

from __future__ import annotations

import numpy as np


def hit_matrix(ranked: np.ndarray, users: np.ndarray, targets: dict[int, list[int]]) -> tuple[np.ndarray, np.ndarray]:
    """ranked: (n_users, K) item ids for `users`. Returns (hits (n_eval, K) bool, n_targets (n_eval,)).

    Only users present in `targets` are scored; row order follows sorted target uids.
    """
    row_of = {int(u): i for i, u in enumerate(users)}
    eval_uids = sorted(targets)
    missing = [u for u in eval_uids if u not in row_of]
    if missing:
        raise ValueError(f"{len(missing)} target users were not ranked, e.g. {missing[:3]}")
    K = ranked.shape[1]
    hits = np.zeros((len(eval_uids), K), dtype=bool)
    n_t = np.zeros(len(eval_uids), dtype=np.int64)
    for i, u in enumerate(eval_uids):
        t = np.asarray(targets[u])
        n_t[i] = len(t)
        hits[i] = np.isin(ranked[row_of[u]], t)
    return hits, n_t


def per_user(hits: np.ndarray, n_targets: np.ndarray, ks=(10, 100)) -> dict[str, np.ndarray]:
    K = hits.shape[1]
    disc = 1.0 / np.log2(np.arange(2, K + 2))
    out = {}
    for k in ks:
        assert 0 < k <= K
        dcg = (hits[:, :k] * disc[:k]).sum(1)
        n_ideal = np.minimum(n_targets, k)
        idcg = np.cumsum(disc[:k])[np.maximum(n_ideal - 1, 0)] * (n_ideal > 0)
        out[f"ndcg@{k}"] = np.where(idcg > 0, dcg / np.where(idcg > 0, idcg, 1), 0.0)
        out[f"recall@{k}"] = np.where(n_ideal > 0, hits[:, :k].sum(1) / np.maximum(n_ideal, 1), 0.0)
    return out


def coverage(ranked: np.ndarray, n_items: int, ks=(10, 100)) -> dict[str, float]:
    return {f"coverage@{k}": len(np.unique(ranked[:, :k])) / n_items for k in ks}


def bootstrap_ci(x: np.ndarray, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    means = x[idx].mean(1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n_boot: int = 1000, seed: int = 0) -> dict[str, float]:
    """CI for mean(a - b) over the same users, and the share of resamples where a <= b."""
    assert a.shape == b.shape
    d = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    means = d[idx].mean(1)
    return {
        "diff": float(d.mean()),
        "ci_low": float(np.quantile(means, 0.025)),
        "ci_high": float(np.quantile(means, 0.975)),
        "p_a_not_better": float((means <= 0).mean()),
    }


def summarize(per_user_metrics: dict[str, np.ndarray], n_boot: int = 1000, seed: int = 0) -> dict[str, dict]:
    res = {}
    for name, v in per_user_metrics.items():
        lo, hi = bootstrap_ci(v, n_boot=n_boot, seed=seed)
        res[name] = {"mean": float(v.mean()), "ci_low": lo, "ci_high": hi}
    return res
