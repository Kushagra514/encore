import numpy as np
import polars as pl
import pytest

from encore.data import GAP, temporal_split, targets_by_user
from encore.metrics import coverage, hit_matrix, paired_bootstrap, per_user
from encore.models import Indexer, Popularity

DAY = 86400
T = 10 * DAY


def _events():
    # user 1 active throughout; user 2 only in test (cold -> must be dropped); user 3 only in train
    rows = [
        (1, 100, 0), (1, 101, T - 3 * DAY), (1, 102, T - GAP // 2),  # inside the val->test gap
        (1, 103, T - DAY),  # val day
        (1, 104, T), (1, 105, T + 100),  # test
        (2, 106, T + 5),
        (3, 100, 5), (3, 100, 6),
    ]
    return pl.DataFrame(rows, schema=["uid", "item_id", "timestamp"], orient="row")


def test_test_split_boundaries():
    s = temporal_split(_events(), "test", test_timestamp=T, val_size=DAY)
    assert s.train["timestamp"].max() < T - GAP
    assert set(s.eval["item_id"]) == {104, 105}
    assert 2 not in set(s.eval["uid"])  # cold user dropped
    # gap events (between T-GAP and T) are in neither set
    assert (s.train["timestamp"] < T - GAP).all() and (s.eval["timestamp"] >= T).all()
    assert 102 not in set(s.train["item_id"]) | set(s.eval["item_id"])


def test_val_split_boundaries():
    s = temporal_split(_events(), "val", test_timestamp=T, val_size=DAY)
    assert s.train_end == T - 2 * GAP - DAY
    assert s.train["timestamp"].max() < s.train_end
    assert set(s.eval["item_id"]) == {103}
    assert s.eval["timestamp"].max() < T - GAP


def test_targets_keep_duplicates_in_order():
    ev = pl.DataFrame({"uid": [1, 1, 1], "item_id": [7, 5, 7], "timestamp": [3, 1, 2]})
    assert targets_by_user(ev) == {1: [5, 7, 7]}


def test_metrics_hand_computed():
    ranked = np.array([[1, 2, 3, 4], [9, 8, 7, 6]])
    users = np.array([10, 20])
    targets = {10: [3, 1], 20: [5]}
    hits, n = hit_matrix(ranked, users, targets)
    m = per_user(hits, n, ks=(2, 4))
    d = 1 / np.log2(np.arange(2, 6))
    # user 10: hits at ranks 1 and 3; ideal = 2 hits at ranks 1,2
    assert m["ndcg@2"][0] == pytest.approx(d[0] / (d[0] + d[1]))
    assert m["ndcg@4"][0] == pytest.approx((d[0] + d[2]) / (d[0] + d[1]))
    assert m["recall@2"][0] == pytest.approx(0.5)
    assert m["recall@4"][0] == pytest.approx(1.0)
    assert m["ndcg@4"][1] == 0 and m["recall@4"][1] == 0
    assert coverage(ranked, n_items=16, ks=(2,))["coverage@2"] == pytest.approx(4 / 16)


def test_metrics_unranked_target_user_raises():
    with pytest.raises(ValueError):
        hit_matrix(np.array([[1]]), np.array([1]), {2: [1]})


def test_recall_denominator_capped_at_k():
    hits = np.array([[True, True, False]])
    m = per_user(hits, np.array([50]), ks=(2,))
    assert m["recall@2"][0] == 1.0 and m["ndcg@2"][0] == pytest.approx(1.0)


def test_popularity_decay_prefers_recent():
    df = pl.DataFrame({"uid": [1, 1, 1, 2], "item_id": [1, 1, 2, 2],
                       "timestamp": [0, 1, 100 * DAY, 100 * DAY]})
    assert list(Popularity(0).fit(df).rank(np.array([1]), 2)[0]) == [1, 2]  # tie 2 vs 2 -> lower id first
    assert list(Popularity(1).fit(df).rank(np.array([1]), 2)[0]) == [2, 1]


def test_paired_bootstrap_sign():
    a, b = np.ones(200), np.zeros(200)
    r = paired_bootstrap(a, b)
    assert r["diff"] == 1 and r["ci_low"] == 1 and r["p_a_not_better"] == 0


def test_indexer_matrix_log_weights():
    df = pl.DataFrame({"uid": [5, 5, 5, 9], "item_id": [3, 3, 4, 4], "timestamp": [0, 1, 2, 3]})
    ix = Indexer(df)
    X = ix.matrix(df, "log").toarray()
    assert X.shape == (2, 2)
    assert X[0, 0] == pytest.approx(1 + np.log(2)) and X[1, 1] == 1


def test_personal_popularity_own_history_then_backfill():
    from encore.models import PersonalPopularity
    df = pl.DataFrame({"uid": [1, 1, 1, 2, 2, 2], "item_id": [5, 5, 6, 7, 7, 7], "timestamp": [0, 1, 2, 3, 4, 5]})
    m = PersonalPopularity(0).fit(df)
    r = m.rank(np.array([1, 2]), 3)
    assert list(r[0]) == [5, 6, 7]  # own items by count, then global top (7) as backfill
    assert list(r[1][:1]) == [7] and len(set(r[1])) == 3


def test_ease_recovers_cooccurrence():
    from encore.models import EASE
    # items 1 and 2 always co-occur; user 3 has only item 1 -> item 2 should rank first
    rows = [(1, 1, 0), (1, 2, 1), (2, 1, 2), (2, 2, 3), (4, 1, 4), (4, 2, 5), (3, 1, 6), (5, 3, 7)]
    df = pl.DataFrame(rows, schema=["uid", "item_id", "timestamp"], orient="row")
    m = EASE(n_top=3, lam=0.1, device="cpu").fit(df)
    assert m.rank(np.array([3]), 1)[0, 0] == 2


def test_replay_blend_and_seen_filter():
    from encore.models import PersonalPopularity, ReplayBlend, SeenFilter
    df = pl.DataFrame({"uid": [1, 1, 1, 2, 2, 2, 2], "item_id": [5, 5, 6, 7, 7, 8, 9], "timestamp": range(7)})
    b = ReplayBlend(PersonalPopularity(0), Popularity(0), n_replay=1).fit(df)
    assert list(b.rank(np.array([1]), 3)[0]) == [5, 7, 6]  # own top-1, then global order minus duplicates
    f = SeenFilter(Popularity(0), overfetch=5).fit(df)
    assert list(f.rank(np.array([1]), 2)[0]) == [7, 8]


def test_sasrec_windows_and_forward():
    torch = pytest.importorskip("torch")
    from encore.sasrec import SASRec, make_windows
    w = make_windows([np.arange(1, 8)], max_len=3)  # 7 items -> transitions covered once
    assert w.shape[1] == 4 and list(w[0]) == [4, 5, 6, 7] and list(w[-1]) == [1, 2, 3, 4]
    targets = np.concatenate([r[1:][r[:-1] > 0] for r in w])
    assert sorted(targets) == list(range(2, 8))
    m = SASRec(10, d=8, n_heads=2, max_len=5)
    h = m(torch.tensor([[0, 0, 0, 3, 4]]))
    assert torch.isfinite(h).all() and h.shape == (1, 5, 8)
