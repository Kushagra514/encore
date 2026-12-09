"""Loading Yambda-50M flat event files and the global temporal split.

The split mirrors Yambda's benchmark code (benchmarks/yambda/processing/timesplit.py):
train = [0, test_ts - gap - val - gap) when a validation day is requested, else [0, test_ts - gap);
val   = [test_ts - val - gap, test_ts - gap);  test = [test_ts, +inf).
Val/test keep only users that appear in train. Items are not filtered (cold items just can't be hit).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import polars as pl

HOUR = 3600
DAY = 24 * HOUR
GAP = HOUR // 2
VAL_SIZE = DAY
TEST_SIZE = DAY
LAST_TIMESTAMP = 26_000_000
TEST_TIMESTAMP = LAST_TIMESTAMP - TEST_SIZE
LISTEN_THRESHOLD = 50  # played_ratio_pct >= 50 counts as a "listen+"

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "raw" / "yambda" / "flat" / "50m"
TASKS = ("listens", "likes")


def scan(name: str, data_dir: Path = DATA_DIR) -> pl.LazyFrame:
    return pl.scan_parquet(Path(data_dir) / f"{name}.parquet")


def task_events(task: str, data_dir: Path = DATA_DIR) -> pl.LazyFrame:
    """Events that define both the training signal and the targets for a task.

    listens -> listen+ events (played >= 50%); likes -> like events. Columns: uid, item_id, timestamp.
    """
    if task == "listens":
        df = scan("listens", data_dir).filter(pl.col("played_ratio_pct") >= LISTEN_THRESHOLD)
    elif task == "likes":
        df = scan("likes", data_dir)
    else:
        raise ValueError(f"unknown task {task!r}")
    return df.select("uid", "item_id", "timestamp")


@dataclass
class Split:
    train: pl.DataFrame
    eval: pl.DataFrame  # validation or test events, users restricted to train users
    train_end: int  # exclusive upper bound of train timestamps
    eval_start: int
    eval_end: int | None


def temporal_split(
    df: pl.LazyFrame | pl.DataFrame,
    stage: str,
    test_timestamp: int = TEST_TIMESTAMP,
    val_size: int = VAL_SIZE,
    gap: int = GAP,
) -> Split:
    """stage='val' -> (train, val) for tuning; stage='test' -> (train, test) for the final number."""
    df = df.lazy()
    if stage == "val":
        train_end = test_timestamp - gap - val_size - gap
        eval_start, eval_end = test_timestamp - val_size - gap, test_timestamp - gap
    elif stage == "test":
        train_end = test_timestamp - gap
        eval_start, eval_end = test_timestamp, None
    else:
        raise ValueError(stage)
    assert train_end > 0

    train = df.filter(pl.col("timestamp") < train_end).collect(engine="streaming")
    cond = pl.col("timestamp") >= eval_start
    if eval_end is not None:
        cond = cond & (pl.col("timestamp") < eval_end)
    users = train.select(pl.col("uid").unique())
    ev = df.filter(cond).collect(engine="streaming").join(users, on="uid", how="semi")
    return Split(train=train, eval=ev, train_end=train_end, eval_start=eval_start, eval_end=eval_end)


def targets_by_user(ev: pl.DataFrame) -> dict[int, "list[int]"]:
    """uid -> list of target item ids in time order (duplicates kept, as in Yambda's protocol)."""
    g = ev.sort("uid", "timestamp").group_by("uid", maintain_order=True).agg("item_id")
    return dict(zip(g["uid"].to_list(), g["item_id"].to_list()))
