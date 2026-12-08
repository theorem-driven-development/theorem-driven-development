# When the effect appears

Written by `uv run python -m support.report` from these runs of `experiment.py`, in `results/runs/`:

- `uv run experiment.py --first-seed 0 --seeds 20` (`additive-seeds0-19.json`), at commit 1fcbfe7898f7, on Linux x86_64, CPU, 32 cores with torch 2.14.1+cu126, in 547 s (300 calls of Lean, 455 s). The proof, `demos.active_learning.proofs.Proof`, checked.
- `uv run experiment.py --first-seed 0 --seeds 20 --jitter 0.01` (`additive-seeds0-19-jitter0.01.json`), at commit 1fcbfe7898f7, on Linux x86_64, CPU, 32 cores with torch 2.14.1+cu126, in 545 s (300 calls of Lean, 455 s). The proof, `demos.active_learning.proofs.Proof`, checked.
- `uv run experiment.py --first-seed 0 --seeds 20 --jitter 0.02` (`additive-seeds0-19-jitter0.02.json`), at commit 1fcbfe7898f7, on Linux x86_64, CPU, 32 cores with torch 2.14.1+cu126, in 548 s (300 calls of Lean, 458 s). The proof, `demos.active_learning.proofs.Proof`, checked.
- `uv run experiment.py --first-seed 0 --seeds 20 --jitter 0.05` (`additive-seeds0-19-jitter0.05.json`), at commit 1fcbfe7898f7, on Linux x86_64, CPU, 32 cores with torch 2.14.1+cu126, in 494 s (300 calls of Lean, 412 s). The proof, `demos.active_learning.proofs.Proof`, checked.
- `uv run experiment.py --first-seed 0 --seeds 20 --prior-add 0.3` (`additive-seeds0-19-prioradd0.3.json`), at commit 1fcbfe7898f7, on Linux x86_64, CPU, 32 cores with torch 2.14.1+cu126, in 497 s (300 calls of Lean, 414 s). The proof, `demos.active_learning.proofs.Proof`, checked.
- `uv run experiment.py --first-seed 0 --seeds 20 --prior-add 0.5` (`additive-seeds0-19-prioradd0.5.json`), at commit 1fcbfe7898f7, on Linux x86_64, CPU, 32 cores with torch 2.14.1+cu126, in 496 s (300 calls of Lean, 415 s). The proof, `demos.active_learning.proofs.Proof`, checked.
- `uv run experiment.py --first-seed 0 --seeds 20 --budget 1.0` (`additive-seeds0-19-budget1.json`), at commit 1fcbfe7898f7, on Linux x86_64, CPU, 32 cores with torch 2.14.1+cu126, in 441 s (300 calls of Lean, 337 s). The proof, `demos.active_learning.proofs.Proof`, checked.
- `uv run experiment.py --first-seed 0 --seeds 20 --budget 1.2` (`additive-seeds0-19-budget1.2.json`), at commit 1fcbfe7898f7, on Linux x86_64, CPU, 32 cores with torch 2.14.1+cu126, in 599 s (300 calls of Lean, 484 s). The proof, `demos.active_learning.proofs.Proof`, checked.
- `uv run experiment.py --first-seed 0 --seeds 20 --budget 1.3` (`additive-seeds0-19-budget1.3.json`), at commit 1fcbfe7898f7, on Linux x86_64, CPU, 32 cores with torch 2.14.1+cu126, in 635 s (300 calls of Lean, 507 s). The proof, `demos.active_learning.proofs.Proof`, checked.
- `uv run experiment.py --first-seed 0 --seeds 20 --truth exact` (`exact-seeds0-19.json`), at commit 1fcbfe7898f7, on Linux x86_64, CPU, 32 cores with torch 2.14.1+cu126, in 560 s (300 calls of Lean, 445 s). The proof, `demos.active_learning.proofs.Proof`, checked.
- `uv run experiment.py --first-seed 0 --seeds 20 --truth phase` (`phase-seeds0-19.json`), at commit 1fcbfe7898f7, on Linux x86_64, CPU, 32 cores with torch 2.14.1+cu126, in 330 s (300 calls of Lean, 261 s). The proof, `demos.active_learning.proofs.Proof`, checked.
- `uv run experiment.py --first-seed 0 --seeds 20 --truth no-cancel` (`no-cancel-seeds0-19.json`), at commit 1fcbfe7898f7, on Linux x86_64, CPU, 32 cores with torch 2.14.1+cu126, in 232 s (300 calls of Lean, 185 s). The proof, `demos.active_learning.proofs.Proof`, checked.

On seeds 0–19, the seeds on which the settings were chosen, with one setting changed at a time: the mean target RMSE over queries 1–15 of hp-aware and θ-averaged EPIG; their paired difference (θ-averaged minus hp-aware, mean ± s.e., and the numbers of seeds in which hp-aware's is lower / the same / higher); the final target RMSE of both, with the same counts; the paired difference of the mean RMSE from MAP EPIG; and the mean P(additive) after the history alone, and after the last query of hp-aware and of θ-averaged EPIG.

| change from the default | hp-aware | θ-averaged | difference | final hp-aware / θ-averaged | MAP minus hp-aware | P(additive) start | P(additive) end, hp-aware / θ-averaged |
|---|---|---|---|---|---|---|---|
| none (default) | 0.293 | 0.393 | +0.100 ± 0.019 (18 / 0 / 2) | 0.086 / 0.400 (18 / 0 / 2) | +0.280 ± 0.020 (20 / 0 / 0) | 0.25 | 0.98 / 0.38 |
| history jitter σ = 0.01 | 0.289 | 0.415 | +0.125 ± 0.018 (19 / 0 / 1) | 0.107 / 0.384 (19 / 0 / 1) | +0.276 ± 0.024 (20 / 0 / 0) | 0.26 | 0.97 / 0.39 |
| history jitter σ = 0.02 | 0.282 | 0.374 | +0.093 ± 0.022 (16 / 0 / 4) | 0.100 / 0.313 (16 / 0 / 4) | +0.286 ± 0.027 (20 / 0 / 0) | 0.26 | 0.97 / 0.53 |
| history jitter σ = 0.05 | 0.280 | 0.312 | +0.032 ± 0.024 (9 / 0 / 11) | 0.117 / 0.200 (13 / 0 / 7) | +0.230 ± 0.036 (18 / 0 / 2) | 0.23 | 0.93 / 0.78 |
| prior P(additive) = 0.3 | 0.223 | 0.296 | +0.074 ± 0.019 (17 / 0 / 3) | 0.090 / 0.213 (17 / 0 / 3) | +0.218 ± 0.022 (20 / 0 / 0) | 0.45 | 0.99 / 0.66 |
| prior P(additive) = 0.5 | 0.218 | 0.230 | +0.012 ± 0.010 (11 / 0 / 9) | 0.097 / 0.147 (14 / 0 / 6) | +0.028 ± 0.014 (15 / 0 / 5) | 0.65 | 0.99 / 0.79 |
| budget 1.0 | 0.276 | 0.361 | +0.085 ± 0.013 (18 / 0 / 2) | 0.103 / 0.266 (18 / 0 / 2) | +0.265 ± 0.016 (20 / 0 / 0) | 0.25 | 0.97 / 0.62 |
| budget 1.2 | 0.371 | 0.452 | +0.080 ± 0.019 (18 / 0 / 2) | 0.103 / 0.440 (19 / 0 / 1) | +0.157 ± 0.027 (19 / 0 / 1) | 0.26 | 0.92 / 0.25 |
| budget 1.3 | 0.352 | 0.396 | +0.044 ± 0.017 (16 / 0 / 4) | 0.105 / 0.303 (18 / 0 / 2) | +0.141 ± 0.020 (19 / 0 / 1) | 0.27 | 0.92 / 0.36 |
| exact cancellation, f = sin 2πx1 − sin 2πx2 | 0.318 | 0.450 | +0.131 ± 0.017 (20 / 0 / 0) | 0.105 / 0.439 (18 / 0 / 2) | +0.324 ± 0.025 (20 / 0 / 0) | 0.28 | 0.99 / 0.37 |
| phase-shifted, f = sin 2πx1 − sin 2π(x2 − 0.1) | 0.335 | 0.379 | +0.044 ± 0.020 (13 / 0 / 7) | 0.095 / 0.242 (17 / 0 / 3) | +0.280 ± 0.030 (20 / 0 / 0) | 0.24 | 0.99 / 0.60 |
| no cancellation, f = sin 2πx1 + 0.8 cos 1.5πx2 | 0.278 | 0.275 | -0.003 ± 0.028 (8 / 0 / 12) | 0.106 / 0.194 (13 / 0 / 7) | +0.126 ± 0.026 (18 / 0 / 2) | 0.14 | 0.98 / 0.69 |
