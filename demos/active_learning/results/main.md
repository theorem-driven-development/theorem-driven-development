# Results on the held-out seeds

Written by `uv run python -m support.report` from these runs of `experiment.py`, in `results/runs/`:

- `uv run experiment.py` (`additive-seeds20-59.json`), at commit 1fcbfe7898f7, on Linux x86_64, CPU, 32 cores with torch 2.14.1+cu126, in 334 s (600 calls of Lean, 262 s). The proof, `demos.active_learning.proofs.Proof`, checked.

The target RMSE of each rule after k of the 15 queries, mean ± s.e. over the 40 seeds (sd / √40 with the sample sd), and the mean P(additive) after the last query. Every rule predicts with the same posterior mixture; they differ only in where they query.

| rule | start | after 3 | after 6 | after 9 | after 15 | mean over 1–15 | final P(additive) |
|---|---|---|---|---|---|---|---|
| hp-aware EPIG | 0.458 | 0.510 ± 0.014 | 0.470 ± 0.022 | 0.236 ± 0.023 | 0.100 ± 0.009 | 0.309 ± 0.010 | 0.97 |
| EPIG (θ-averaged) | 0.458 | 0.470 ± 0.013 | 0.321 ± 0.014 | 0.356 ± 0.020 | 0.393 ± 0.024 | 0.391 ± 0.013 | 0.37 |
| EPIG (MAP θ) | 0.458 | 0.556 ± 0.016 | 0.589 ± 0.014 | 0.597 ± 0.016 | 0.564 ± 0.019 | 0.569 ± 0.011 | 0.30 |
| random | 0.458 | 0.522 ± 0.021 | 0.455 ± 0.028 | 0.360 ± 0.022 | 0.275 ± 0.020 | 0.397 ± 0.015 | 0.89 |

## Paired differences

The other rule's target RMSE minus hp-aware EPIG's, seed by seed (positive: hp-aware EPIG's error is lower), mean ± s.e., and the numbers of seeds in which hp-aware EPIG's error is lower / the same / higher.

| rule | mean RMSE over queries 1–15 | final RMSE |
|---|---|---|
| EPIG (θ-averaged) | +0.081 ± 0.013 (33 / 0 / 7) | +0.293 ± 0.027 (38 / 0 / 2) |
| EPIG (MAP θ) | +0.259 ± 0.015 (40 / 0 / 0) | +0.464 ± 0.022 (40 / 0 / 0) |
| random | +0.088 ± 0.017 (32 / 0 / 8) | +0.175 ± 0.019 (38 / 0 / 2) |

## Query by query: hp-aware against θ-averaged EPIG

| k | hp-aware EPIG | θ-averaged EPIG | θ-averaged minus hp-aware | seeds where hp-aware is lower / the same / higher |
|---|---|---|---|---|
| 1 | 0.487 | 0.475 | -0.012 | 1 / 35 / 4 |
| 2 | 0.482 | 0.481 | -0.001 | 15 / 9 / 16 |
| 3 | 0.510 | 0.470 | -0.039 | 11 / 4 / 25 |
| 4 | 0.514 | 0.415 | -0.099 | 4 / 3 / 33 |
| 5 | 0.460 | 0.344 | -0.116 | 6 / 1 / 33 |
| 6 | 0.470 | 0.321 | -0.149 | 5 / 0 / 35 |
| 7 | 0.407 | 0.324 | -0.083 | 14 / 0 / 26 |
| 8 | 0.293 | 0.343 | +0.050 | 23 / 0 / 17 |
| 9 | 0.236 | 0.356 | +0.120 | 32 / 0 / 8 |
| 10 | 0.181 | 0.365 | +0.183 | 36 / 0 / 4 |
| 11 | 0.160 | 0.382 | +0.222 | 35 / 0 / 5 |
| 12 | 0.126 | 0.387 | +0.261 | 37 / 0 / 3 |
| 13 | 0.111 | 0.399 | +0.288 | 37 / 0 / 3 |
| 14 | 0.103 | 0.404 | +0.301 | 38 / 0 / 2 |
| 15 | 0.100 | 0.393 | +0.293 | 38 / 0 / 2 |

Seeds in which hp-aware EPIG ends with a higher error than θ-averaged EPIG (final target RMSE and P(additive), hp-aware first): seed 29: 0.323 against 0.233, P(additive) 0.51 against 0.56; seed 59: 0.107 against 0.035, P(additive) 0.99 against 0.97.
