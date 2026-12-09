"""Profile Yambda-50M: sizes, time range, history lengths, and what the test day looks like.

Writes reports/data_profile.json. Uses lazy/streaming polars so it stays well under 1 GB.
"""

import json
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from encore.data import GAP, TEST_TIMESTAMP, VAL_SIZE, scan, task_events  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "reports" / "data_profile.json"


def q(s: pl.Series) -> dict:
    return {f"p{int(p * 100)}": float(s.quantile(p)) for p in (0.1, 0.5, 0.9, 0.99)} | {"max": float(s.max())}


def split_stats(ev: pl.LazyFrame, stage: str) -> dict:
    """Split statistics without materialising the (large) train window: start from the small eval day."""
    if stage == "val":
        train_end, lo, hi = TEST_TIMESTAMP - 2 * GAP - VAL_SIZE, TEST_TIMESTAMP - VAL_SIZE - GAP, TEST_TIMESTAMP - GAP
    else:
        train_end, lo, hi = TEST_TIMESTAMP - GAP, TEST_TIMESTAMP, None
    train = ev.filter(pl.col("timestamp") < train_end)
    cond = pl.col("timestamp") >= lo
    if hi is not None:
        cond = cond & (pl.col("timestamp") < hi)
    train_users = train.select("uid").unique().collect(engine="streaming")
    e = ev.filter(cond).collect(engine="streaming").join(train_users, on="uid", how="semi")
    eval_pairs = e.select("uid", "item_id").unique()
    seen_pairs = train.join(eval_pairs.lazy(), on=["uid", "item_id"], how="semi").select(
        "uid", "item_id").unique().collect(engine="streaming")
    warm_items = train.join(e.select("item_id").unique().lazy(), on="item_id", how="semi").select(
        "item_id").unique().collect(engine="streaming")
    agg = train.select(pl.len().alias("n"), pl.col("item_id").n_unique().alias("items")).collect(
        engine="streaming").to_dicts()[0]
    return {
        "train_end": train_end, "train_events": agg["n"], "train_users": train_users.height,
        "train_items": agg["items"], "eval_events": e.height, "eval_users": e["uid"].n_unique(),
        "eval_distinct_user_item": eval_pairs.height,
        "eval_targets_seen_by_user_in_train_share": e.join(seen_pairs, on=["uid", "item_id"], how="semi").height / max(e.height, 1),
        "eval_targets_item_in_train_share": e.join(warm_items, on="item_id", how="semi").height / max(e.height, 1),
    }


def main():
    prof = {"files": {}}
    for name in ("listens", "likes", "dislikes", "unlikes", "undislikes"):
        lf = scan(name)
        r = lf.select(
            pl.len().alias("events"), pl.col("uid").n_unique().alias("users"),
            pl.col("item_id").n_unique().alias("items"), pl.col("timestamp").min().alias("t_min"),
            pl.col("timestamp").max().alias("t_max"), pl.col("is_organic").mean().alias("organic_share"),
        ).collect(engine="streaming").to_dicts()[0]
        r["days_spanned"] = (r["t_max"] - r["t_min"]) / 86400
        prof["files"][name] = r
        print(name, r, flush=True)

    listens = scan("listens")
    pr = listens.select(
        (pl.col("played_ratio_pct") >= 50).mean().alias("listen_plus_share"),
        pl.col("played_ratio_pct").median().alias("played_ratio_median"),
    ).collect(engine="streaming").to_dicts()[0]
    prof["listens_extra"] = pr

    prof["constants"] = {"test_timestamp": TEST_TIMESTAMP, "gap_s": GAP, "val_size_s": VAL_SIZE}
    for task in ("listens", "likes"):
        ev = task_events(task)
        per_user = ev.group_by("uid").agg(pl.len().alias("n")).collect(engine="streaming")["n"]
        per_item = ev.group_by("item_id").agg(pl.len().alias("n")).collect(engine="streaming")["n"]
        t = {"events": int(per_user.sum()), "users": len(per_user), "items": len(per_item),
             "events_per_user": q(per_user), "events_per_item": q(per_item),
             "items_with_1_event_share": float((per_item == 1).mean())}
        top = per_item.sort(descending=True)
        t["top1pct_items_event_share"] = float(top.head(max(1, len(top) // 100)).sum() / top.sum())
        for stage in ("val", "test"):
            t[stage] = split_stats(ev, stage)
        prof[task] = t
        print(task, json.dumps(t, indent=1), flush=True)

    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(prof, indent=2))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
