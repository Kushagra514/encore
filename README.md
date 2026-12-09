# Encore

Next-track recommendation on **Yambda-50M**, Yandex Music's public listening dataset, evaluated the way
the dataset's authors evaluate it: a single **global temporal split** (train on everything before the
last day, test on the last day), so no model ever sees the future.

The question: on real streaming logs, how much does each step up in model complexity buy over
"just recommend what is popular right now", and how sure can we be about the gap?

> Status: work in progress. Numbers below are filled in only after a run finishes; see the status table.

## Data

[Yambda](https://huggingface.co/datasets/yandex/yambda) (Apache-2.0, preprint
[arXiv:2505.22238](https://arxiv.org/abs/2505.22238)). The 50M variant: 10,000 users, 934,057 tracks,
46.5M listens, 0.88M likes, 0.11M dislikes, ~300 days. Timestamps are seconds, binned to 5 s.

Files used (downloaded 2026-12-10 from `https://huggingface.co/datasets/yandex/yambda/resolve/main/`,
stored in `data/raw/yambda/`, not committed):

| File | Size | Used for |
|---|---:|---|
| `flat/50m/listens.parquet` | 369.1 MB | training signal, *listen+* targets |
| `flat/50m/likes.parquet` | 7.2 MB | *like* targets, extra signal |
| `flat/50m/dislikes.parquet` | 1.0 MB | negative feedback (later milestone) |
| `flat/50m/unlikes.parquet` | 2.2 MB | to cancel likes (later milestone) |
| `flat/50m/undislikes.parquet` | 0.2 MB | to cancel dislikes (later milestone) |

Not downloaded: `embeddings.parquet` (13.8 GB audio embeddings; does not fit the RAM budget, see
"Stacked for later"), `multi_event.parquet` (same events as above, merged), the 500M/5B variants.
`scripts/download.sh` reproduces the download.

## Evaluation protocol (matches Yambda's benchmark code)

- **Split.** `TEST_TIMESTAMP = 26,000,000 − 86,400` s. Test = every event at or after it (1 day).
  Train = everything before `TEST_TIMESTAMP − 30 min` (a 30-minute gap so a session can't straddle the
  boundary). For tuning, the same rule is applied one level up: validation = the day before the test
  gap, train = everything before that. Hyperparameters are picked on validation, then the model is
  refit on the full train window and scored once on test.
- **Targets.** Two tasks, as in the paper: *listen+* (listens with `played_ratio_pct ≥ 50`) and *like*.
  Test users must appear in train (Yambda has no cold users in test). Already-heard tracks are **not**
  filtered out: re-listening is the main behaviour in music, and the paper does not filter them either.
- **Metrics.** NDCG@{10,100}, Recall@{10,100} (divided by `min(#targets, k)`, as in Yambda's fixed
  code), Coverage@{10,100} (share of the catalogue that appears in anyone's top-k).
- **Uncertainty.** Each model gets mean ± sd over 5 training seeds (where training is stochastic) and a
  95% bootstrap CI over test users (1,000 resamples). Model-vs-model comparisons use a *paired*
  bootstrap on the per-user metric difference, since all models are scored on the same users.

## Models

| Tier | Model | Why it's here |
|---|---|---|
| B0 | Global popularity, time-decayed (decay window tuned on validation) | the bar to beat; strong in music |
| B1 | Implicit ALS (`implicit` library, CPU) | classic matrix factorisation |
| B2 | Item-kNN or EASE on the top-N item catalogue | strong non-neural baseline in recent recsys papers |
| M1 | SASRec (self-attention over the user's last listens) | the main model; trained only if it fits the CPU/RAM budget |

## Constraints (and why some choices look conservative)

- CPU only (no working GPU driver on this laptop right now).
- RAM: 14 GB total, ~5 GB usable for one job. Every heavy step runs as a `systemd-run --user` unit with
  `MemoryMax=6G`, one at a time, and is resumable (each stage writes its output and is skipped if it
  already exists).

## Repo layout

```
encore/        python package: data loading, split, metrics, models
scripts/       download, profiling, pipeline runner
tests/         unit tests (split boundaries, metric values on hand-made examples)
reports/       JSON results and the data profile (committed)
data/          raw parquet + cached splits (git-ignored)
```

## Status

| Milestone | State | Notes |
|---|---|---|
| Scope + README plan | done | this file |
| Data download | done | 5 files, 380 MB |
| Data profile | – | |
| M1: loader, temporal split, metrics, popularity, ALS | – | |
| M2: item-kNN / EASE, paired bootstrap table | – | |
| M3: SASRec | – | |

## Limitations (known up front)

- One dataset, one test day. A single global split is honest about time but gives one draw of
  "tomorrow"; the bootstrap covers user sampling, not day-to-day variation.
- 10,000 users is the smallest Yambda scale; rankings of models can change at 500M/5B (the paper shows
  this for some baselines).
