# One run, step by step: seed 24

Written by `uv run python -m support.report` from these runs of `experiment.py`, in `results/runs/`:

- `uv run experiment.py` (`additive-seeds20-59.json`), at commit 1fcbfe7898f7, on Linux x86_64, CPU, 32 cores with torch 2.14.1+cu126, in 334 s (600 calls of Lean, 262 s). The proof, `demos.active_learning.proofs.Proof`, checked.

The history alone gives P(additive) = 0.28 and target RMSE 0.446. Each row is query k of each rule: the point, its kind, and P(additive) and the target RMSE after it. For hp-aware EPIG, its score at the point and the θ-averaged EPIG part of it (nats); for θ-averaged EPIG, the target RMSE of its additive hypotheses alone.

| k | hp-aware EPIG | kind | P(add) | RMSE | score | θ-averaged part | θ-averaged EPIG | kind | P(add) | RMSE | RMSE if additive |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | (0.55, 0.55) | line | 0.35 | 0.454 | 0.191 | 0.241 | (0.55, 0.55) | line | 0.35 | 0.454 | 0.526 |
| 2 | (0.15, 0.95) | edge | 0.33 | 0.444 | 0.013 | 0.036 | (0.10, 1.00) | edge | 0.35 | 0.439 | 0.437 |
| 3 | (0.95, 0.15) | edge | 0.48 | 0.468 | 0.138 | 0.324 | (0.95, 0.10) | edge | 0.48 | 0.442 | 0.428 |
| 4 | (0.15, 0.75) | edge | 0.25 | 0.405 | 0.079 | 0.096 | (0.10, 0.80) | edge | 0.26 | 0.368 | 0.216 |
| 5 | (0.75, 0.10) | edge | 0.50 | 0.305 | 0.078 | 0.042 | (0.80, 0.10) | edge | 0.41 | 0.257 | 0.095 |
| 6 | (0.80, 0.30) | edge | 0.16 | 0.513 | 0.064 | 0.027 | (0.10, 0.90) | edge | 0.36 | 0.262 | 0.112 |
| 7 | **(0.10, 0.35)** | **probe** | 0.85 | 0.181 | 0.113 | 0.007 | (1.00, 0.10) | edge | 0.36 | 0.266 | 0.104 |
| 8 | (0.30, 0.80) | edge | 0.93 | 0.151 | 0.124 | 0.066 | (0.85, 0.10) | edge | 0.36 | 0.268 | 0.096 |
| 9 | **(0.35, 0.10)** | **probe** | 0.98 | 0.133 | 0.069 | 0.011 | (0.10, 0.70) | edge | 0.37 | 0.276 | 0.097 |
| 10 | (0.10, 0.90) | edge | 0.96 | 0.099 | 0.039 | 0.040 | (0.10, 0.10) | line | 0.38 | 0.267 | 0.108 |
| 11 | (0.90, 0.05) | edge | 0.90 | 0.118 | 0.052 | 0.048 | (0.10, 0.85) | edge | 0.36 | 0.280 | 0.102 |
| 12 | (0.00, 1.00) | edge | 0.98 | 0.063 | 0.066 | 0.032 | (0.45, 0.45) | line | 0.37 | 0.331 | 0.105 |
| 13 | (0.00, 0.80) | edge | 0.99 | 0.060 | 0.049 | 0.032 | (0.60, 0.50) | line | 0.38 | 0.379 | 0.105 |
| 14 | (1.00, 0.10) | edge | 0.99 | 0.049 | 0.048 | 0.047 | (0.45, 0.65) | edge | 0.32 | 0.402 | 0.100 |
| 15 | (0.00, 0.15) | line | 1.00 | 0.050 | 0.023 | 0.014 | (0.45, 0.50) | line | 0.31 | 0.412 | 0.100 |
