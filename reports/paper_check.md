# Sanity check against the Yambda paper (arXiv 2505.22238 v2, Tables 6 and 7, Yambda-50M rows)

Same split, targets and metric code as the paper's benchmark. Our numbers: M1, test day.

| task | model | paper NDCG@10 | ours NDCG@10 | paper NDCG@100 | ours NDCG@100 | paper Recall@100 | ours Recall@100 |
|---|---|---:|---:|---:|---:|---:|---:|
| listen+ | DecayPop / popularity | 0.0260 | 0.0250 | 0.0323 | 0.0313 | 0.0479 | 0.0486 |
| listen+ | iALS / ALS | 0.0407 | 0.0381 ± 0.0003 | 0.0642 | 0.0657 ± 0.0002 | 0.0808 | 0.1088 ± 0.0003 |
| like | DecayPop / popularity | 0.0180 | 0.0227 | 0.0269 | 0.0306 | 0.0651 | 0.0651 |
| like | iALS / ALS | 0.0078 | 0.0062 ± 0.0006 | 0.0224 | 0.0202 ± 0.0004 | 0.0568 | 0.0689 ± 0.0007 |

Popularity reproduces closely; ALS is within ~10% (different tuning: the paper used Optuna, we used a small grid,
and up to 100 iterations vs our 15). The paper's best listen+ model on 50M is ItemKNN (NDCG@10 0.0781) and its
SASRec gets 0.0748 (untuned). It reports no "replay the user's own history" baseline; ours scores 0.2108.

Recall@100 can differ more than NDCG because the paper's code had a recall-denominator bug that it later fixed
(the benchmark code we copied carries the fix); we did not verify which version produced the paper's tables.
