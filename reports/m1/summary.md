# Milestone 1 results (test day)

Mean over test users, 95% bootstrap CI over users in brackets. ALS: mean ± sd over 5 seeds (CI shown for seed 0). Coverage = share of rankable items appearing in anyone's top-k.

## listens (4,599 test users)

Chosen on validation: popularity window 2.0 h; personal-popularity window 24.0 h; ALS {'factors': 256, 'regularization': 0.01, 'alpha': 3.0}.

| model | NDCG@10 | NDCG@100 | Recall@10 | Recall@100 | Cov@10 | Cov@100 |
|---|---|---|---|---|---|---|
| popularity | 0.0250 [0.0227, 0.0273] | 0.0313 [0.0293, 0.0334] | 0.0250 [0.0226, 0.0275] | 0.0486 [0.0453, 0.0522] | 0.0000 | 0.0002 |
| personal popularity | 0.2108 [0.2022, 0.2190] | 0.2158 [0.2085, 0.2230] | 0.2054 [0.1969, 0.2137] | 0.2688 [0.2602, 0.2772] | 0.0624 | 0.2570 |
| ALS | 0.0381 ± 0.0003 [0.0352, 0.0408] | 0.0657 ± 0.0002 [0.0631, 0.0684] | 0.0382 ± 0.0005 [0.0356, 0.0410] | 0.1088 ± 0.0003 [0.1040, 0.1134] | 0.0173 ± 0.0000 | 0.0510 ± 0.0001 |

Paired bootstrap on the same test users (A minus B, 95% CI; share of resamples with A ≤ B):

- als_s0 − pop, ndcg@10: +0.0130 [+0.0095, +0.0163]; 0.000
- als_s0 − pop, ndcg@100: +0.0344 [+0.0314, +0.0374]; 0.000
- ppop − pop, ndcg@10: +0.1858 [+0.1772, +0.1942]; 0.000
- ppop − pop, ndcg@100: +0.1845 [+0.1773, +0.1917]; 0.000
- als_s0 − ppop, ndcg@10: -0.1729 [-0.1810, -0.1640]; 1.000
- als_s0 − ppop, ndcg@100: -0.1501 [-0.1570, -0.1432]; 1.000

## likes (1,301 test users)

Chosen on validation: popularity window 3.0 h; personal-popularity window 12.0 h; ALS {'factors': 64, 'regularization': 0.01, 'alpha': 30.0}.

| model | NDCG@10 | NDCG@100 | Recall@10 | Recall@100 | Cov@10 | Cov@100 |
|---|---|---|---|---|---|---|
| popularity | 0.0227 [0.0169, 0.0292] | 0.0306 [0.0247, 0.0375] | 0.0335 [0.0251, 0.0433] | 0.0651 [0.0539, 0.0774] | 0.0001 | 0.0006 |
| personal popularity | 0.0113 [0.0072, 0.0159] | 0.0197 [0.0148, 0.0249] | 0.0164 [0.0104, 0.0231] | 0.0550 [0.0438, 0.0663] | 0.1902 | 0.6117 |
| ALS | 0.0062 ± 0.0006 [0.0031, 0.0091] | 0.0202 ± 0.0004 [0.0164, 0.0241] | 0.0091 ± 0.0004 [0.0048, 0.0133] | 0.0689 ± 0.0007 [0.0566, 0.0805] | 0.0292 ± 0.0002 | 0.0923 ± 0.0006 |

Paired bootstrap on the same test users (A minus B, 95% CI; share of resamples with A ≤ B):

- als_s0 − pop, ndcg@10: -0.0168 [-0.0240, -0.0101]; 1.000
- als_s0 − pop, ndcg@100: -0.0106 [-0.0177, -0.0038]; 0.998
- ppop − pop, ndcg@10: -0.0114 [-0.0192, -0.0036]; 0.999
- ppop − pop, ndcg@100: -0.0109 [-0.0182, -0.0033]; 0.997
- als_s0 − ppop, ndcg@10: -0.0054 [-0.0106, -0.0007]; 0.982
- als_s0 − ppop, ndcg@100: +0.0003 [-0.0052, +0.0058]; 0.467
