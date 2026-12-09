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

### What the data looks like (`scripts/profile_data.py` → `reports/data_profile.json`)

| | listen+ task | like task |
|---|---:|---:|
| events (all 300 days) | 29.4M (63% of 46.5M listens reach ≥50% played) | 0.88M |
| users / items | 9,209 / 631,003 | 8,283 / 181,304 |
| events per user, median (p90) | 1,798 (8,114) | 44 (270) |
| items seen once | 32% | 54% |
| share of events on the top 1% of items | 43% | 24% |
| test day: events / users | 157,695 / 4,599 | 4,200 / 1,301 |
| test targets the user already had in train | **68%** | 3% |
| test targets whose item exists in train | 98.8% | 87.0% |

Two things follow. For listens, most of "tomorrow" is replay, so a model that just repeats the user's
own favourites is the real bar, not global popularity: it was added as a baseline. For likes, almost
every target is new to the user, so a different model is needed for each task. Also, the like
test day has only 1,301 users, so its confidence intervals will be wide.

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
| B0 | Global popularity, time-decayed (decay window tuned on validation) | the protocol's reference baseline |
| B0′ | Personal popularity: the user's own most-played tracks, time-decayed, backfilled with B0 | 68% of listen+ targets are replays, so this is the real bar |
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
| Data profile | done | table above; peak 0.77 GB |
| M1: loader, temporal split, metrics, popularity, personal popularity, ALS | queued | code + 10 unit tests done; 500-user smoke run passed (0.46 GB peak); full run queued as `encore-m1`, starts when Downshift finishes |
| M2: item-kNN / EASE, paired bootstrap table | – | |
| M3: SASRec | – | |

## Morning summary (2026-12-10, written overnight)

**Decided**
- Yambda-50M flat files only (380 MB). Evaluation copies Yambda's own benchmark code: global
  temporal split, 30-min gap, 1-day validation for tuning, 1-day test, NDCG/Recall/Coverage with their
  fixed definitions, seen items not filtered. 5 seeds for stochastic models; user-level bootstrap CIs;
  paired bootstrap for model gaps.
- `implicit` ALS on CPU in a Python 3.12 venv (Python 3.14 has no `implicit` wheels).
- Added **personal popularity** after the profile showed 68% of test listens are replays.
  On the 500-user smoke sample it scored NDCG@10 ≈ 0.21 vs ≈ 0.02 for both global popularity and ALS
  (sample numbers only, 230 users; full numbers will come from `reports/m1/summary.md`).
- Grids widened after the smoke run hit their edges: decay window up to 30 days; ALS factors
  {64,128,256} × alpha {3,10,30}, regularization 0.01 (it made no difference on the sample), 15 iterations.

**Not done / needs you**
- The GitHub repo `Kushagra514/encore` is **not created yet**: the overnight session was not permitted
  to create a public repo. All commits are local on `main`. To publish:
  `gh repo create Kushagra514/encore --public --source ~/encore --push`
- Milestone 1 has not run on the full data yet. It is queued behind `downshift-pipeline`
  (`systemctl --user status encore-m1`, log `logs/m1.log`). If the desktop crashed overnight, restart it;
  finished steps are skipped:
  `systemd-run --user --unit=encore-m1 -p MemoryHigh=5G -p MemoryMax=6G -p MemorySwapMax=0 --working-directory=$HOME/encore $HOME/encore/scripts/queue_m1.sh`

**Stacked for later**
1. Paste `reports/m1/summary.md` into this README and check its numbers against the Yambda paper's 50M table.
2. M2: EASE / item-kNN on the top-N items (the full 631k-item EASE is impossible in RAM), and a
   "replay + ALS" blend for listens (personal history first, model for the new-track slots).
3. A *likes* variant that filters already-liked items (3% re-like rate), reported separately from the protocol number.
4. M3: SASRec on CPU (last 200 listens per user, ~630k-item softmax → sampled softmax or
   restricted catalogue); check memory with a 500-user run first.
5. Use dislikes/unlikes as negatives; audio embeddings (13.8 GB file) only via a streamed top-N-item subset.

## Limitations (known up front)

- One dataset, one test day. A single global split is honest about time but gives one draw of
  "tomorrow"; the bootstrap covers user sampling, not day-to-day variation.
- 10,000 users is the smallest Yambda scale; rankings of models can change at 500M/5B (the paper shows
  this for some baselines).
