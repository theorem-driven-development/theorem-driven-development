# The control: f is not additive

Written by `uv run python -m support.report` from these runs of `experiment.py`, in `results/runs/`:

- `uv run experiment.py --truth interaction` (`interaction-seeds20-59.json`), at commit 1fcbfe7898f7, on Linux x86_64, CPU, 32 cores with torch 2.14.1+cu126, in 1026 s (600 calls of Lean, 786 s). The proof, `demos.active_learning.proofs.Proof`, checked.

f = sin 2πx1 − 0.7 sin 2πx2 + 6 (x1 − 0.5)(x2 − 0.5), on seeds 20–59. The target RMSE after k queries, mean ± s.e. over the seeds, and the mean P(additive) after the last query:

| rule | start | after 3 | after 6 | after 9 | after 15 | mean over 1–15 | final P(additive) |
|---|---|---|---|---|---|---|---|
| hp-aware EPIG | 0.919 | 1.034 ± 0.040 | 1.090 ± 0.046 | 1.051 ± 0.040 | 1.024 ± 0.035 | 1.056 ± 0.035 | 0.00 |
| EPIG (θ-averaged) | 0.919 | 1.080 ± 0.045 | 1.121 ± 0.042 | 1.123 ± 0.043 | 1.066 ± 0.041 | 1.081 ± 0.037 | 0.00 |
| EPIG (MAP θ) | 0.919 | 0.981 ± 0.038 | 1.082 ± 0.036 | 1.084 ± 0.039 | 1.072 ± 0.038 | 1.059 ± 0.034 | 0.16 |
| random | 0.919 | 0.984 ± 0.039 | 1.078 ± 0.039 | 0.973 ± 0.038 | 0.995 ± 0.042 | 1.008 ± 0.032 | 0.02 |

The other rule's target RMSE minus hp-aware EPIG's, seed by seed (positive: hp-aware EPIG's error is lower), mean ± s.e., and the numbers of seeds in which hp-aware EPIG's error is lower / the same / higher.

| rule | mean RMSE over queries 1–15 | final RMSE |
|---|---|---|
| EPIG (θ-averaged) | +0.025 ± 0.016 (23 / 0 / 17) | +0.043 ± 0.038 (23 / 0 / 17) |
| EPIG (MAP θ) | +0.003 ± 0.018 (24 / 0 / 16) | +0.048 ± 0.034 (25 / 0 / 15) |
| random | -0.048 ± 0.043 (19 / 0 / 21) | -0.029 ± 0.052 (21 / 0 / 19) |

| rule | probes per run | runs with a probe |
|---|---|---|
| hp-aware EPIG | 1.7 | 33/40 |
| EPIG (θ-averaged) | 0.0 | 0/40 |
| EPIG (MAP θ) | 0.0 | 1/40 |
| random | 3.3 | 40/40 |
