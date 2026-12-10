# Results on the Yambda-50M test day

Mean over test users with a 95% bootstrap CI over users in brackets. Models trained with several seeds show mean ± sd over seeds (CI from seed 0). Coverage is the share of train items that appear in anyone's top-k. † = already-seen items removed, which the Yambda protocol does not do; reported separately. Δ columns: paired bootstrap over the same test users (seed 0 for seeded models).

## listens (4,599 test users)

| model | seeds | ndcg@10 | ndcg@100 | recall@10 | recall@100 | coverage@10 | coverage@100 | Δ NDCG@10 vs Personal popularity (replay) |
|---|---|---|---|---|---|---|---|---|
| Popularity (time-decayed) | 1 | 0.0250 [0.0227, 0.0273] | 0.0313 [0.0293, 0.0334] | 0.0250 [0.0226, 0.0275] | 0.0486 [0.0453, 0.0522] | 0.0000 | 0.0002 | -0.1858 [-0.1942, -0.1772] | -0.1845 [-0.1917, -0.1773] |
| Personal popularity (replay) | 1 | 0.2108 [0.2022, 0.2190] | 0.2158 [0.2085, 0.2230] | 0.2054 [0.1969, 0.2137] | 0.2688 [0.2602, 0.2772] | 0.0624 | 0.2570 | reference | reference |
| ALS | 5 | 0.0437 ± 0.0002 [0.0409, 0.0471] | 0.0722 ± 0.0002 [0.0694, 0.0751] | 0.0445 ± 0.0002 [0.0417, 0.0477] | 0.1177 ± 0.0007 [0.1135, 0.1233] | 0.0133 ± 0.0000 | 0.0457 ± 0.0000 | -0.1669 [-0.1749, -0.1582] | -0.1436 [-0.1504, -0.1370] |
| EASE (top-N items) | 1 | 0.0975 [0.0922, 0.1024] | 0.1276 [0.1233, 0.1319] | 0.0965 [0.0913, 0.1014] | 0.1894 [0.1829, 0.1961] | 0.0198 | 0.0238 | -0.1133 [-0.1209, -0.1054] | -0.0883 [-0.0942, -0.0821] |
| Replay + ALS blend | 1 | 0.2108 [0.2022, 0.2190] | 0.2157 [0.2086, 0.2228] | 0.2054 [0.1969, 0.2137] | 0.2688 [0.2604, 0.2773] | 0.0625 | 0.2430 | +0.0000 [+0.0000, +0.0000] | -0.0001 [-0.0006, +0.0004] |
| Replay + EASE blend | 1 | 0.2108 [0.2022, 0.2190] | 0.2207 [0.2135, 0.2275] | 0.2054 [0.1969, 0.2137] | 0.2800 [0.2715, 0.2889] | 0.0624 | 0.2115 | +0.0000 [+0.0000, +0.0000] | +0.0049 [+0.0038, +0.0059] |

Hyperparameters chosen on the validation day:

- m1/chosen: `{"pop_window_hours": 2.0, "ppop_window_hours": 24.0, "als": {"factors": 256, "regularization": 0.01, "alpha": 3.0}}`
- m2/chosen_als: `{"factors": 512, "regularization": 0.01, "alpha": 1.0}`
- m2/chosen_blend_als: `{"n_replay": 90, "window_h": 24.0}`
- m2/chosen_blend_ease: `{"n_replay": 70, "window_h": 24.0}`
- m2/chosen_ease: `{"n_top": 15000, "lam": 100.0}`

## likes (1,301 test users)

| model | seeds | ndcg@10 | ndcg@100 | recall@10 | recall@100 | coverage@10 | coverage@100 | Δ NDCG@10 vs Popularity (time-decayed) |
|---|---|---|---|---|---|---|---|---|
| Popularity (time-decayed) | 1 | 0.0227 [0.0169, 0.0292] | 0.0306 [0.0247, 0.0375] | 0.0335 [0.0251, 0.0433] | 0.0651 [0.0539, 0.0774] | 0.0001 | 0.0006 | reference | reference |
| Personal popularity (replay) | 1 | 0.0113 [0.0072, 0.0159] | 0.0197 [0.0148, 0.0249] | 0.0164 [0.0104, 0.0231] | 0.0550 [0.0438, 0.0663] | 0.1902 | 0.6117 | -0.0114 [-0.0192, -0.0036] | -0.0109 [-0.0182, -0.0033] |
| ALS | 5 | 0.0071 ± 0.0006 [0.0046, 0.0121] | 0.0194 ± 0.0008 [0.0167, 0.0252] | 0.0107 ± 0.0011 [0.0073, 0.0180] | 0.0627 ± 0.0025 [0.0551, 0.0781] | 0.0411 ± 0.0005 | 0.1363 ± 0.0004 | -0.0146 [-0.0218, -0.0076] | -0.0098 [-0.0172, -0.0026] |
| EASE (top-N items) | 1 | 0.0069 [0.0041, 0.0103] | 0.0194 [0.0159, 0.0236] | 0.0113 [0.0070, 0.0166] | 0.0651 [0.0543, 0.0766] | 0.0222 | 0.0540 | -0.0157 [-0.0230, -0.0090] | -0.0112 [-0.0185, -0.0044] |
| Popularity, seen filtered † | 1 | 0.0226 [0.0167, 0.0292] | 0.0301 [0.0241, 0.0370] | 0.0329 [0.0247, 0.0424] | 0.0620 [0.0513, 0.0740] | 0.0001 | 0.0007 | -0.0001 [-0.0007, +0.0003] | -0.0005 [-0.0014, +0.0001] |
| EASE, seen filtered † | 1 | 0.0084 [0.0053, 0.0117] | 0.0227 [0.0188, 0.0267] | 0.0134 [0.0085, 0.0189] | 0.0722 [0.0605, 0.0844] | 0.0200 | 0.0509 | -0.0142 [-0.0215, -0.0073] | -0.0079 [-0.0151, -0.0013] |
| ALS, seen filtered † | 1 | 0.0078 [0.0046, 0.0114] | 0.0207 [0.0168, 0.0249] | 0.0122 [0.0075, 0.0176] | 0.0658 [0.0543, 0.0777] | 0.0363 | 0.1059 | -0.0148 [-0.0221, -0.0080] | -0.0099 [-0.0172, -0.0031] |

Hyperparameters chosen on the validation day:

- m1/chosen: `{"pop_window_hours": 3.0, "ppop_window_hours": 12.0, "als": {"factors": 64, "regularization": 0.01, "alpha": 30.0}}`
- m2/chosen_als: `{"factors": 64, "regularization": 0.01, "alpha": 100.0}`
- m2/chosen_ease: `{"n_top": 10000, "lam": 2000.0}`
