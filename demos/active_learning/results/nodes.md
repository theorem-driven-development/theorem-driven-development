# The quadrature rule's size

Written by `uv run python -m support.report` from these runs of `experiment.py`, in `results/runs/`:

- `uv run experiment.py --nodes 10` (`additive-seeds20-59-nodes10.json`), at commit 1fcbfe7898f7, on Linux x86_64, CPU, 32 cores with torch 2.14.1+cu126, in 142 s (600 calls of Lean, 71 s). The proof, `demos.active_learning.proofs.Proof`, checked.
- `uv run experiment.py` (`additive-seeds20-59.json`), at commit 1fcbfe7898f7, on Linux x86_64, CPU, 32 cores with torch 2.14.1+cu126, in 334 s (600 calls of Lean, 262 s). The proof, `demos.active_learning.proofs.Proof`, checked.
- `uv run experiment.py --nodes 40` (`additive-seeds20-59-nodes40.json`), at commit 1fcbfe7898f7, on Linux x86_64, CPU, 32 cores with torch 2.14.1+cu126, in 1099 s (600 calls of Lean, 1022 s). The proof, `demos.active_learning.proofs.Proof`, checked.

hp-aware EPIG with the probabilists' Gauss–Hermite rule of n nodes, on seeds 20–59 with the default settings: its final target RMSE and its mean over queries 1–15 (mean ± s.e.), the mean P(additive) after the last query, θ-averaged EPIG's target RMSE minus hp-aware EPIG's (mean ± s.e., and the numbers of seeds in which hp-aware's is lower / the same / higher), and the seconds per call of Lean in the run. The other rules do not use the rule.

| nodes | final RMSE | mean RMSE over queries 1–15 | final P(additive) | θ-averaged minus hp-aware, final | θ-averaged minus hp-aware, mean | seconds per call of Lean |
|---|---|---|---|---|---|---|
| 10 | 0.095 ± 0.012 | 0.308 ± 0.011 | 0.96 | +0.298 ± 0.027 (39 / 0 / 1) | +0.083 ± 0.013 (35 / 0 / 5) | 0.12 |
| 20 | 0.100 ± 0.009 | 0.309 ± 0.010 | 0.97 | +0.293 ± 0.027 (38 / 0 / 2) | +0.081 ± 0.013 (33 / 0 / 7) | 0.44 |
| 40 | 0.088 ± 0.008 | 0.311 ± 0.011 | 0.98 | +0.305 ± 0.025 (40 / 0 / 0) | +0.080 ± 0.014 (33 / 0 / 7) | 1.70 |
