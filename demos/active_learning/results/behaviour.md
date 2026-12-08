# What each rule does

Written by `uv run python -m support.report` from these runs of `experiment.py`, in `results/runs/`:

- `uv run experiment.py` (`additive-seeds20-59.json`), at commit 1fcbfe7898f7, on Linux x86_64, CPU, 32 cores with torch 2.14.1+cu126, in 334 s (600 calls of Lean, 262 s). The proof, `demos.active_learning.proofs.Proof`, checked.

Kinds of query: a probe is off the line (|x1 − x2| ≥ 0.2) with both inputs at most 0.5; line is within 0.2 of x1 = x2; edge is the rest (off the line, one input high). Means over the seeds. The first probe is the median query number of the first probe, over the runs that make one, with its interquartile range. The error if additive is the target RMSE of the prediction of the additive hypotheses alone, weighted by their posterior weights.

| rule | P(additive) start | P(additive) end | seeds ending above 0.9 | line / edge / probe queries | runs with a probe | probes per run | first probe | final RMSE (if additive) | RMSE after 6 (if additive) |
|---|---|---|---|---|---|---|---|---|---|
| hp-aware EPIG | 0.26 | 0.97 | 39/40 | 19% / 68% / 12% | 40/40 | 1.8 | 8 (7–9) | 0.100 (0.094) | 0.470 (0.243) |
| EPIG (θ-averaged) | 0.26 | 0.37 | 1/40 | 36% / 64% / 0% | 0/40 | 0.0 | none | 0.393 (0.103) | 0.321 (0.134) |
| EPIG (MAP θ) | 0.26 | 0.30 | 0/40 | 77% / 23% / 0% | 0/40 | 0.0 | none | 0.564 (0.442) | 0.589 (0.450) |
| random | 0.26 | 0.89 | 28/40 | 26% / 53% / 22% | 40/40 | 3.3 | 4 (2–7) | 0.275 (0.257) | 0.455 (0.393) |

## hp-aware EPIG's score

At the queries hp-aware EPIG made, the mean of its score (the rule's estimate of the mixture's mutual information, in nats), of θ-averaged EPIG at the same point and posterior, and of the rest, the extra term: the rule's estimate of I(y; θ) − I(y; θ | y*) (claims 2 and 6 of `Spec.lean`), with its 5th and 95th percentiles.

| queries | number | score | θ-averaged EPIG | the extra term (5% to 95%) |
|---|---|---|---|---|
| probes | 73 | 0.086 | 0.014 | +0.072 (+0.009 to +0.173) |
| other queries | 527 | 0.069 | 0.069 | +0.000 (-0.103 to +0.103) |

## Query by query

The kinds of each rule's query k, as numbers of seeds (line / edge / probe), and the extra term of hp-aware EPIG's query k, mean with 5th and 95th percentiles over the seeds.

| k | hp-aware EPIG | EPIG (θ-averaged) | EPIG (MAP θ) | random | hp-aware EPIG's extra term |
|---|---|---|---|---|---|
| 1 | 40 / 0 / 0 | 36 / 4 / 0 | 40 / 0 / 0 | 10 / 22 / 8 | -0.019 (-0.068 to +0.002) |
| 2 | 32 / 8 / 0 | 7 / 33 / 0 | 40 / 0 / 0 | 9 / 23 / 8 | -0.005 (-0.026 to +0.011) |
| 3 | 18 / 22 / 0 | 0 / 40 / 0 | 40 / 0 / 0 | 14 / 19 / 7 | -0.049 (-0.212 to +0.002) |
| 4 | 9 / 31 / 0 | 2 / 38 / 0 | 40 / 0 / 0 | 10 / 21 / 9 | -0.064 (-0.221 to +0.001) |
| 5 | 2 / 37 / 1 | 0 / 40 / 0 | 40 / 0 / 0 | 14 / 18 / 8 | -0.035 (-0.159 to +0.032) |
| 6 | 1 / 36 / 3 | 10 / 30 / 0 | 40 / 0 / 0 | 10 / 24 / 6 | -0.011 (-0.099 to +0.042) |
| 7 | 3 / 28 / 9 | 2 / 38 / 0 | 38 / 2 / 0 | 4 / 22 / 14 | +0.032 (-0.075 to +0.117) |
| 8 | 1 / 24 / 15 | 17 / 23 / 0 | 34 / 6 / 0 | 6 / 23 / 11 | +0.048 (-0.030 to +0.146) |
| 9 | 3 / 28 / 9 | 13 / 27 / 0 | 32 / 8 / 0 | 5 / 26 / 9 | +0.046 (-0.040 to +0.168) |
| 10 | 0 / 35 / 5 | 22 / 18 / 0 | 18 / 22 / 0 | 15 / 15 / 10 | +0.047 (-0.024 to +0.167) |
| 11 | 1 / 31 / 8 | 20 / 20 / 0 | 18 / 22 / 0 | 11 / 23 / 6 | +0.047 (-0.003 to +0.149) |
| 12 | 0 / 32 / 8 | 23 / 17 / 0 | 13 / 27 / 0 | 10 / 20 / 10 | +0.044 (-0.001 to +0.179) |
| 13 | 2 / 32 / 6 | 27 / 13 / 0 | 17 / 23 / 0 | 8 / 26 / 6 | +0.019 (-0.002 to +0.085) |
| 14 | 1 / 35 / 4 | 20 / 20 / 0 | 24 / 16 / 0 | 16 / 15 / 9 | +0.016 (-0.001 to +0.062) |
| 15 | 3 / 32 / 5 | 19 / 21 / 0 | 26 / 14 / 0 | 11 / 19 / 10 | +0.019 (-0.000 to +0.086) |
