# The quadrature along hp-aware EPIG's runs

Written by `uv run python -m support.quadrature` in 437 s, from `results/runs/additive-seeds20-59.json` (`uv run experiment.py`, at commit 1fcbfe7898f7). The proof checked.

hp-aware EPIG's saved runs on seeds 20–29, replayed: 150 steps. At each, Lean scores the whole pool with the probabilists' Gauss–Hermite rule of 10, 20, 40 nodes; the run chose the best candidate with 20 nodes. The relative error is (score − score with 40 nodes) / score with 40 nodes. A best candidate that is the mirror image of the chosen point, while all the data lie on x1 = x2, is an exact tie over the reals, which rounding decides.

| nodes | size of the relative error at the chosen point: median, 90th percentile, largest | mean relative error | steps whose best candidate differs from 40 nodes' | of which a mirror image at an exact tie |
|---|---|---|---|---|
| 10 | 0.6%, 9.4%, 33.1% | +0.5% | 20 of 150 | 4 |
| 20 | 0.2%, 1.6%, 7.1% | +0.2% | 13 of 150 | 6 |

Over the whole pool, 10 nodes are at most 190% from 40 (seed 21, query 4), on candidates of small score; among the candidates that score at least half the best with 40 nodes, at most 45%.

The 6 chosen points where 10 nodes are furthest from 40, with a Monte Carlo estimate of the mixture's mutual information (100000 draws, ± one standard error), in nats:

| seed | query | point | kind | P(additive) | 10 nodes | 20 nodes | 40 nodes | best with 40 nodes | Monte Carlo |
|---|---|---|---|---|---|---|---|---|---|
| 21 | 3 | (0.95, 0.10) | edge | 0.38 | 0.0951 | 0.1421 | 0.1421 | (0.95, 0.10) | 0.1425 ± 0.0011 |
| 29 | 4 | (0.95, 0.10) | edge | 0.39 | 0.1076 | 0.1475 | 0.1519 | (0.95, 0.10) | 0.1508 ± 0.0012 |
| 23 | 4 | (0.95, 0.15) | edge | 0.29 | 0.0769 | 0.1068 | 0.0998 | (0.90, 0.15) | 0.0991 ± 0.0009 |
| 22 | 4 | (0.95, 0.10) | edge | 0.39 | 0.1772 | 0.1485 | 0.1475 | (0.95, 0.10) | 0.1457 ± 0.0011 |
| 22 | 7 | (0.05, 0.60) | edge | 0.48 | 0.0760 | 0.0645 | 0.0647 | (0.05, 0.60) | 0.0647 ± 0.0006 |
| 28 | 4 | (0.10, 0.95) | edge | 0.44 | 0.2217 | 0.1901 | 0.1892 | (0.10, 0.95) | 0.1867 ± 0.0013 |
