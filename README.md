# Encore

Next-track recommendation on **Yambda-50M**, Yandex Music's public listening dataset, evaluated the way
the dataset's authors evaluate it: a single **global temporal split** (train on everything before the
last day, test on the last day), so no model ever sees the future.

The question: on real streaming logs, how much does each step up in model complexity buy over
"just recommend what is popular right now", and how sure can we be about the gap?

> Status: milestones 1–3 done (baselines, EASE + blends, SASRec). All numbers below come from finished runs;
> full tables with every metric are in [`reports/results.md`](reports/results.md).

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

| Tier | Model | Notes |
|---|---|---|
| B0 | Global popularity, time-decayed | decay window tuned on validation; the protocol's reference baseline |
| B0′ | **Personal popularity ("replay")**: the user's own most-played tracks, time-decayed, backfilled with B0 | added after the profile: 68% of listen+ targets are replays |
| B1 | Implicit ALS (`implicit`, CPU) | grid over factors × alpha, 15 iterations, log-count confidence |
| B2 | EASE on the 15,000 most-played items (closed form on the GPU) | 20k items needs ~4.5 GB for the inverse, more than the 6 GB card leaves |
| B3 | Replay + model blend | first *n* slots from replay, the rest from ALS or EASE; *n* tuned on validation |
| M1 | SASRec: 2 causal self-attention blocks over the last 200 listen+ events | sampled softmax (4,096 unigram negatives, logQ-corrected); vocabulary = items with ≥ 3 train events (352k of 628k) |

## Results (test day)

Mean over test users, 95% bootstrap CI over users. Seeded models: mean ± sd over seeds (ALS 5, SASRec 3). "Δ vs ref" is a
paired bootstrap over the same users (the reference is replay for listen+, popularity for like).

### listen+ (4,599 test users)

| model | NDCG@10 | NDCG@100 | Recall@100 | Coverage@100 | Δ NDCG@100 vs replay |
|---|---|---|---|---|---|
| Popularity (decayed, 2 h) | 0.0250 [0.0227, 0.0273] | 0.0313 [0.0293, 0.0334] | 0.0486 | 0.0002 | −0.185 |
| ALS (512 f, α=1), 5 seeds | 0.0437 ± 0.0002 | 0.0722 ± 0.0002 | 0.1177 | 0.0457 | −0.144 |
| EASE (15k items, λ=100) | 0.0975 [0.0922, 0.1024] | 0.1276 [0.1233, 0.1319] | 0.1894 | 0.0238 | −0.088 |
| **Replay** (decayed, 24 h) | **0.2108** [0.2022, 0.2190] | 0.2158 [0.2085, 0.2230] | 0.2688 | 0.2570 | reference |
| Replay + EASE (70 replay slots) | 0.2108 (same top-10) | **0.2207** [0.2135, 0.2275] | **0.2800** | 0.2115 | **+0.0049 [+0.0038, +0.0059]** |
| SASRec (d=128, 18 epochs), 3 seeds | 0.1373 ± 0.0003 | 0.1569 ± 0.0005 | 0.2141 | 0.2048 | −0.059 |
| Replay + SASRec (70 replay slots) | 0.2108 (same top-10) | 0.2202 [0.2133, 0.2270] | **0.2812** | 0.2496 | +0.0043 [+0.0032, +0.0053] |

### like (1,301 test users)

| model | NDCG@10 | NDCG@100 | Recall@100 | Coverage@100 | Δ NDCG@10 vs popularity |
|---|---|---|---|---|---|
| **Popularity (decayed, 3 h)** | **0.0227** [0.0169, 0.0292] | **0.0306** [0.0247, 0.0375] | 0.0651 | 0.0006 | reference |
| Replay | 0.0113 [0.0072, 0.0159] | 0.0197 | 0.0550 | 0.6117 | −0.0114 [−0.0192, −0.0036] |
| ALS, 5 seeds | 0.0071 ± 0.0006 | 0.0194 ± 0.0008 | 0.0627 | 0.1363 | −0.0146 [−0.0218, −0.0076] |
| EASE (10k items) | 0.0069 [0.0041, 0.0103] | 0.0194 | 0.0651 | 0.0540 | −0.0157 [−0.0230, −0.0090] |
| EASE, already-liked removed † | 0.0084 | 0.0227 | 0.0722 | 0.0509 | −0.0142 [−0.0215, −0.0073] |
| SASRec (d=128, 12 epochs), 3 seeds | 0.0128 ± 0.0011 | 0.0256 ± 0.0014 | 0.0747 | 0.2599 | −0.0110 [−0.0184, −0.0034] |

† Not part of the Yambda protocol; shown because only 3% of test likes are re-likes.

### Does the pipeline reproduce the paper?

Yes, for the baselines both share ([`reports/paper_check.md`](reports/paper_check.md), paper v2 Tables 6–7):
decayed popularity on listen+ gets NDCG@10 0.0250 here vs 0.0260 in the paper, and ALS gets 0.0381 (M1 grid)
vs 0.0407. The paper's best 50M listen+ model is ItemKNN at 0.0781, and its SASRec gets 0.0748; the SASRec here
gets 0.1373 (sampled softmax with 4,096 logQ-corrected negatives, 200-event context, d tuned on validation).

### What the results say

1. **On listen+, "play the user's favourites from the last day or so" beats every learned model by a wide
   margin** (NDCG@10 0.211 vs 0.098 for the best collaborative model, EASE; ~2.7× the paper's best 50M number).
   The paper reports no such baseline. Two thirds of test-day listens are replays, so this is expected
   once the data profile is in hand, but it changes what "beating the baseline" should mean here.
2. **Collaborative models help only around the replay list, not instead of it.** Filling the slots after the
   user's top-70 replays with EASE adds +0.0049 NDCG@100 and +0.011 Recall@100 (paired CIs exclude zero);
   the top-10 is unchanged because validation chose ≥ 10 replay slots.
3. **On like, nothing beats time-decayed global popularity.** With 1,301 test users and 3% re-likes, ALS and
   EASE are significantly worse at NDCG@10; removing already-liked tracks helps EASE a little but not enough.
4. **SASRec is the best learned model but still loses to replay.** On listen+ it beats EASE by +0.040 NDCG@10
   (CIs far apart) and is stable across seeds (sd 0.0003), yet sits 0.074 below replay. As a filler behind
   the replay list it adds +0.0043 NDCG@100, the same as EASE within noise (0.2202 vs 0.2207) but with
   higher coverage (0.25 vs 0.21 of items). On like it is the best learned model at
   NDCG@100 (0.0256) but still below popularity at NDCG@10 (paired CI excludes zero).
5. All three learned models chose values at the edge of their grids (ALS: most factors, smallest alpha;
   EASE: smallest λ and largest item set the GPU allows; SASRec: d=128, the larger of two), so all are probably
   slightly under-tuned. That does not change the ordering: the gaps to replay are several times the
   plausible tuning headroom.

## Constraints

- RAM: 14 GB total, ~5 GB usable for one job. Every heavy step runs as a `systemd-run --user` unit with
  `MemoryHigh=5G, MemoryMax=6G, MemorySwapMax=0`, one at a time, and is resumable (each result is a file;
  existing files are skipped; SASRec checkpoints every epoch). Peak RSS so far: 4.3 GB (EASE).
- GPU: RTX 3050 Laptop, 6 GB. Used for EASE and SASRec (`.venv-gpu`, system CUDA torch on Python 3.14);
  ALS runs on CPU in `.venv` (Python 3.12, because `implicit` has no 3.14 wheels).

## Reproduce

```bash
scripts/download.sh                                   # 380 MB
.venv/bin/python scripts/profile_data.py
.venv/bin/python scripts/run_m1.py                    # popularity, replay, ALS
.venv/bin/python scripts/run_m2.py --part als         # wider ALS grid (+ rankings for blends)
.venv-gpu/bin/python scripts/run_m2.py --part ease
.venv-gpu/bin/python scripts/run_m2.py --part blend
.venv-gpu/bin/python scripts/run_m3.py                # SASRec
.venv/bin/python scripts/report.py                    # -> reports/results.md
.venv/bin/python -m pytest                            # 13 tests
```

Every script accepts `--quick` (500-user sample) for a smoke test.

## Repo layout

```
encore/        data loading + split, metrics, baselines (models.py), SASRec (sasrec.py)
scripts/       download, profile, milestone runners, report, systemd queue scripts
tests/         unit tests: split boundaries, metric values on hand-made cases, models
reports/       results JSON per run, results.md, data profile, paper check (committed)
data/, artifacts/, logs/   raw parquet, per-user metric arrays + rankings, logs (git-ignored)
```

## Status

| Milestone | State | Notes |
|---|---|---|
| Scope, download, profile | done | 380 MB; profile peak 0.77 GB |
| M1: split, metrics, popularity, replay, ALS | done | `reports/m1/`; baselines match the paper |
| M2: EASE, wider ALS grid, replay blends, seen-filtered likes | done | `reports/m2/` |
| M3: SASRec (GPU), replay + SASRec blend | done | `reports/m3/`; ~110–150 s/epoch on listen+, peak RSS 4.0 GB |

## Morning summary (2026-12-10)

**Decided overnight**
- Yambda-50M flat files only; evaluation copied from Yambda's benchmark code (global temporal split, 30-min gap,
  1-day validation, 1-day test; NDCG/Recall/Coverage with their fixed definitions; seen items not filtered).
- Added the replay baseline after the profile; it turned out to be the headline result.
- ALS on CPU (`implicit`, Python 3.12 venv); EASE and SASRec on the GPU once it came back (the Downshift
  session reported the driver working after 05:30).
- EASE capped at 15k items by GPU memory; grids widened twice when the chosen value sat on an edge.

**Needs you**
- Nothing blocking. The repo is public at https://github.com/Kushagra514/encore (created on your go-ahead in the morning).
- If the desktop crashed, resume milestones 2–3 with (finished steps are skipped):
  `systemd-run --user --unit=encore-m23 -p MemoryHigh=5G -p MemoryMax=6G -p MemorySwapMax=0 --working-directory=$HOME/encore $HOME/encore/scripts/queue_m2_m3.sh`

**Stacked for later**
1. SASRec with the seen filter on likes; a wider SASRec grid (d=128 was the top of {64, 128}; more layers, longer context).
2. Item-kNN (the paper's best 50M baseline) for a like-for-like comparison with EASE.
3. Tune ALS/EASE past their grid edges (ALS > 512 factors; EASE > 15k items needs a CPU solve or float16).
4. A second test day (shift the split back one day) to see day-to-day variance, which the user bootstrap ignores.
5. Dislikes/unlikes as negatives; audio embeddings (13.8 GB) via a streamed top-N-item subset.

## Limitations

- One dataset, one test day. The bootstrap covers user sampling, not day-to-day variation.
- 10,000 users is the smallest Yambda scale; model rankings can change at 500M/5B.
- Replay wins partly because the protocol doesn't filter seen items and test is one day after train;
  a product that wants discovery would score models on new-to-user items only (not done here).
- Hyperparameters are tuned on a single validation day with small grids (not Optuna as in the paper).
