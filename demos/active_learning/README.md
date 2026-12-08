# Active learning: when to spend a query on testing the model

A Gaussian process (GP) must predict a region that it cannot query. The prediction is possible only if the unknown function is additive. The history cannot show this, because all its points are on the line $x_1 = x_2$.

Hyperparameter-aware EPIG (hp-aware EPIG; EPIG is the expected predictive information gain) spends about two queries on a test of additivity. Its final target error is 0.100. $\theta$-averaged EPIG ends at 0.393 and MAP EPIG at 0.564 (40 held-out seeds).

| Rule | Score of a candidate $x$ | Where it runs |
|---|---|---|
| hp-aware EPIG | $I(y; y^\ast)$ under the posterior mixture over the hyperparameters $\theta$, averaged over the targets $x^\ast$. $y$ is the label at $x$, and $y^\ast$ is the label at $x^\ast$. | Lean ([`algorithm/Methods.lean`](algorithm/Methods.lean)), through the [bridge](../../bridge) |
| $\theta$-averaged EPIG | EPIG under each $\theta$, averaged with the posterior weights $p(\theta \mid D)$ | torch ([`support/baseline_epig.py`](support/baseline_epig.py)) |
| MAP EPIG | EPIG under the most probable $\theta$ | torch (the same file) |
| random | Uniform over the pool | torch |

All rules predict with the same posterior mixture. They differ only in the points that they query.

The chain rule of mutual information gives the difference between the first two rules:

```math
I(y; y^\ast) = \sum_\theta p(\theta \mid D)\, I_\theta(y; y^\ast) + \bigl(I(y; \theta) - I(y; \theta \mid y^\ast)\bigr)
```

The left side is hp-aware EPIG. The first term on the right is $\theta$-averaged EPIG. The second term is the *extra term*: what $y$ shows about $\theta$, less what $y$ still shows about $\theta$ when $y^\ast$ is known. Lean proves ([`Spec.lean`](Spec.lean)) that the score in the code is $\theta$-averaged EPIG plus the quadrature rule's estimate of the extra term. It also proves that $\theta$-averaged EPIG can be 0 where hp-aware EPIG is positive. See [What is verified](#what-is-verified).

## The problem

- **Inputs:** $x = (x_1, x_2)$ on a 21 by 21 grid over $[0, 1]^2$. For example, two drug doses.
- **Function:** $f(x) = \sin 2\pi x_1 - 0.7 \sin 2\pi x_2$. It is additive. Its two effects partly cancel on the line. A label is $y = f(x) + \varepsilon$ with $\varepsilon \sim \mathcal{N}(0, 0.1^2)$.
- **History:** 7 labels at $(t, t)$ with $t \sim \mathcal{U}(0, 0.55)$. All of them are on the line.
- **Pool:** the 270 grid points with $x_1 + x_2 \le 1.1$ (the budget). A rule makes 15 queries, one at a time, each at a different point.
- **Target:** $f$ on the corner $T = [0.75, 1]^2$. $T$ is over budget, so no rule can query it.
- **Model:** a GP with zero mean, known noise and six hypotheses $\theta$: an additive kernel or a joint kernel, each with a lengthscale $\ell \in \lbrace 0.15, 0.25, 0.4 \rbrace$. $k_\ell$ is the one-dimensional RBF kernel. The additive kernel is $k_\ell(x_1, x_1') + k_\ell(x_2, x_2')$. The joint kernel is $2 k_\ell(x_1, x_1') k_\ell(x_2, x_2')$.
- **Prior and posterior:** P(additive) = 0.15, split equally over the lengthscales. The posterior $p(\theta \mid D)$ is exact and is updated after each query. The prediction is the posterior mixture.
- **Scores:** the targets $x^\ast$ are a 6 by 6 grid in $T$. Under one $\theta$, $(y, y^\ast)$ is bivariate Gaussian with correlation $\rho$, and EPIG is $-\frac{1}{2} \log(1 - \rho^2)$. The mixture has no closed form. hp-aware EPIG integrates $\log p(y, y^\ast) - \log p(y) - \log p(y^\ast)$ against the Gaussian of each $\theta$ with a 20 by 20 Gauss-Hermite rule.
- **Metrics:** after each query, the RMSE of the prediction against $f$ on a 12 by 12 grid in $T$, and P(additive | D).
- **Seeds:** a seed fixes the history and the noise of every label. The settings were chosen on seeds 0 to 19. The results are on the held-out seeds 20 to 59.
- **Probe:** a query with $\lvert x_1 - x_2 \rvert \ge 0.2$ and both inputs at most 0.5. It is off the line and far from $T$.

Why standard EPIG fails here:

- **Points on the line cannot separate the structures.** A function on the line fits an additive model and a joint model equally well.
- **The structures disagree about which points help.** If $f$ is additive, points with one input high and the other low (edge points) fix the two effects over the range of $T$. If $f$ is joint, only points near $T$ help, and none is in the pool.
- **A test of additivity needs a probe.** Under a fixed $\theta$, a probe shows almost nothing about $T$. Only the extra term can make it worth a query.

## Run it

From the repository root, one time: `uv sync` and `lake exe cache get`. Then, in this folder:

```sh
uv run experiment.py                         # held-out seeds 20 to 59
uv run experiment.py --truth interaction     # the control
uv run experiment.py --nodes 10              # held-out seeds with 10 nodes (also run with 40)
uv run python -m support.quadrature          # the check of the quadrature rule
uv run python -m support.report              # the tables and figures
```

The sensitivity table uses seeds 0 to 19: `uv run experiment.py --first-seed 0 --seeds 20`, one time alone and one time with each of `--jitter 0.01`, `--jitter 0.02`, `--jitter 0.05`, `--prior-add 0.3`, `--prior-add 0.5`, `--budget 1.0`, `--budget 1.2`, `--budget 1.3`, `--truth exact`, `--truth phase` and `--truth no-cancel`.

- A run plays the four rules on each seed and saves its data to `results/runs/`.
- Before a run, `LeanProcess` checks that the proof builds against the code that runs. The saved run records the result as `proved`.
- `support.report` writes all tables and figures of this README into `results/` from the saved runs.
- `uv run experiment.py` took 334 s on a Linux VM with 32 cores (CPU only). The 600 calls of Lean took 262 s of this. Each table in `results/` gives the times of its runs. `--seeds 10` makes a shorter run.
- The test, from the repository root: `uv run pytest demos/active_learning/tests`.

Read in this order: [`experiment.py`](experiment.py) (`grep -n VERIFIED experiment.py` shows where it relies on the proof), [`Spec.lean`](Spec.lean) (the claims), [`algorithm/Export.lean`](algorithm/Export.lean) (the messages and their checks), [`algorithm/Methods.lean`](algorithm/Methods.lean) (the score). The proofs are in [`proofs/`](proofs).

## Results (held-out seeds 20 to 59)

Target RMSE after $k$ of the 15 queries, mean $\pm$ s.e. over 40 seeds ([`results/main.md`](results/main.md)):

| rule | start | after 3 | after 6 | after 9 | after 15 | mean over 1 to 15 | final P(additive) |
|---|---|---|---|---|---|---|---|
| hp-aware EPIG | 0.458 | 0.510 $\pm$ 0.014 | 0.470 $\pm$ 0.022 | 0.236 $\pm$ 0.023 | 0.100 $\pm$ 0.009 | 0.309 $\pm$ 0.010 | 0.97 |
| $\theta$-averaged EPIG | 0.458 | 0.470 $\pm$ 0.013 | 0.321 $\pm$ 0.014 | 0.356 $\pm$ 0.020 | 0.393 $\pm$ 0.024 | 0.391 $\pm$ 0.013 | 0.37 |
| MAP EPIG | 0.458 | 0.556 $\pm$ 0.016 | 0.589 $\pm$ 0.014 | 0.597 $\pm$ 0.016 | 0.564 $\pm$ 0.019 | 0.569 $\pm$ 0.011 | 0.30 |
| random | 0.458 | 0.522 $\pm$ 0.021 | 0.455 $\pm$ 0.028 | 0.360 $\pm$ 0.022 | 0.275 $\pm$ 0.020 | 0.397 $\pm$ 0.015 | 0.89 |

Paired differences: the RMSE of the other rule minus the RMSE of hp-aware EPIG, seed by seed, mean $\pm$ s.e. The counts are the seeds in which the error of hp-aware EPIG is lower / the same / higher.

| rule | mean RMSE over queries 1 to 15 | final RMSE |
|---|---|---|
| $\theta$-averaged EPIG | +0.081 $\pm$ 0.013 (33 / 0 / 7) | +0.293 $\pm$ 0.027 (38 / 0 / 2) |
| MAP EPIG | +0.259 $\pm$ 0.015 (40 / 0 / 0) | +0.464 $\pm$ 0.022 (40 / 0 / 0) |
| random | +0.088 $\pm$ 0.017 (32 / 0 / 8) | +0.175 $\pm$ 0.019 (38 / 0 / 2) |

![Where each rule queried, over the 40 held-out seeds](results/queries.png)

![Target error, posterior on the structure, and the share of probes, query by query](results/dynamics.png)

What each rule does ([`results/behaviour.md`](results/behaviour.md)):

- **MAP EPIG** commits to the joint structure (P(joint) = 0.74 after the history). It queries the points nearest to $T$: 77% of its queries are on the line. It makes no probes.
- **$\theta$-averaged EPIG** queries the edge points, which the additive hypotheses need. With those hypotheses alone, its final RMSE would be 0.103. But it makes no probes, so P(additive) rises only from 0.26 to 0.37, and its prediction stays a mix of the two structures.
- **hp-aware EPIG** makes 1.8 probes per run, the first at query 8 (median). At its probes, its mean score is 0.086 nats, of which the extra term gives 0.072. P(additive) rises to 0.97, so the prediction becomes the additive one.
- **hp-aware EPIG pays for this early.** At query 6, its error is higher than that of $\theta$-averaged EPIG in 35 of 40 seeds. From query 9, its error is lower in 32 to 38 seeds.
- **Random** makes 3.3 probes per run by chance, and its final error is lower than that of $\theta$-averaged EPIG. $\theta$-averaged EPIG does not lack information. It lacks a reason to test the structure.

[`results/seed24.md`](results/seed24.md) shows one run query by query. At query 7, hp-aware EPIG scores a probe at 0.113 nats, of which $\theta$-averaged EPIG gives 0.007. The label moves P(additive) from 0.16 to 0.85.

### The quadrature rule

The experiment uses a Gauss-Hermite rule of 20 nodes.

- **Results:** rules of 10, 20 and 40 nodes agree within their standard errors ([`results/nodes.md`](results/nodes.md)). A call of Lean takes 0.12 s, 0.44 s and 1.70 s.
- **Accuracy:** along the hp-aware runs on seeds 20 to 29, the 20-node score at the chosen point differs from the 40-node score by 0.2% at the median, 1.6% at the 90th percentile and 7.1% at worst ([`results/quadrature.md`](results/quadrature.md)). With 10 nodes, this error is 9.4% at the 90th percentile and 33% at worst.
- **Monte Carlo:** at the six chosen points where the 10-node rule is worst, Monte Carlo agrees with the 40-node rule within two standard errors.

## When does the effect appear?

Seeds 0 to 19, with one setting changed at a time. The table gives the mean target RMSE over queries 1 to 15. The difference is $\theta$-averaged minus hp-aware, seed by seed, mean $\pm$ s.e., with the same counts as above. The full table is [`results/sensitivity.md`](results/sensitivity.md).

| change from the default | hp-aware | $\theta$-averaged | difference |
|---|---|---|---|
| none (default) | 0.293 | 0.393 | +0.100 $\pm$ 0.019 (18 / 0 / 2) |
| history jitter $\sigma = 0.01$ | 0.289 | 0.415 | +0.125 $\pm$ 0.018 (19 / 0 / 1) |
| history jitter $\sigma = 0.02$ | 0.282 | 0.374 | +0.093 $\pm$ 0.022 (16 / 0 / 4) |
| history jitter $\sigma = 0.05$ | 0.280 | 0.312 | +0.032 $\pm$ 0.024 (9 / 0 / 11) |
| prior P(additive) = 0.3 | 0.223 | 0.296 | +0.074 $\pm$ 0.019 (17 / 0 / 3) |
| prior P(additive) = 0.5 | 0.218 | 0.230 | +0.012 $\pm$ 0.010 (11 / 0 / 9) |
| budget 1.0 | 0.276 | 0.361 | +0.085 $\pm$ 0.013 (18 / 0 / 2) |
| budget 1.2 | 0.371 | 0.452 | +0.080 $\pm$ 0.019 (18 / 0 / 2) |
| budget 1.3 | 0.352 | 0.396 | +0.044 $\pm$ 0.017 (16 / 0 / 4) |
| exact cancellation, $f = \sin 2\pi x_1 - \sin 2\pi x_2$ | 0.318 | 0.450 | +0.131 $\pm$ 0.017 (20 / 0 / 0) |
| phase-shifted, $f = \sin 2\pi x_1 - \sin 2\pi(x_2 - 0.1)$ | 0.335 | 0.379 | +0.044 $\pm$ 0.020 (13 / 0 / 7) |
| no cancellation, $f = \sin 2\pi x_1 + 0.8 \cos 1.5\pi x_2$ | 0.278 | 0.275 | -0.003 $\pm$ 0.028 (8 / 0 / 12) |

A budget also changes the history: its points are at $(t, t)$ with $t$ uniform between 0 and half the budget. The gain needs three conditions:

1. **The history shows little about the separate effects.** Jitter of 0.05 removes the gain. The effects must also partly cancel on the line. With no cancellation, the edge queries of $\theta$-averaged EPIG move P(additive) from 0.14 to 0.69 without a probe.
2. **No pool point is near the target in both inputs.** With a budget of 1.3, the gain decreases from +0.100 to +0.044.
3. **The posterior starts on the wrong structure.** With a prior P(additive) of 0.5, the history gives P(additive) = 0.65, and the gain is +0.012 $\pm$ 0.010.

**Control.** `uv run experiment.py --truth interaction` adds the interaction $6(x_1 - 0.5)(x_2 - 0.5)$ to $f$, so $f$ is not additive ([`results/control.md`](results/control.md)). hp-aware EPIG still makes 1.7 probes per run. Its mean RMSE is not worse: $\theta$-averaged minus hp-aware is +0.025 $\pm$ 0.016. This control is weak, because no pool point predicts $T$ under a joint truth, and the error of each rule stays near 1.0. It can exclude a large cost, but it cannot show a benefit. The "no cancellation" row above is the better check.

## What is verified

The theorems are about real numbers, and the code runs in floating point. Verification excludes implementation bugs in the score as read over $\mathbb{R}$. It does not exclude rounding error, or a method whose floating-point run differs from that reading by more than rounding.

**Proved** in [`proofs/`](proofs), for every posterior and every valid predictive. Each $\theta$'s Gaussian makes $(y, y^\ast)$ from two noise numbers. The Spec defines one `score` for any distribution of this noise, and states its claims about that score:

1. With normal noise (two independent $\mathcal{N}(0, 1)$ numbers), the score is hp-aware EPIG. It is finite.
2. With standardised noise (mean 0, variance 1, covariance 0), the score is $\theta$-averaged EPIG plus the extra term. If $\theta$ is known, the score is EPIG under $\theta$.
3. With normal noise, the extra term is $I(y; \theta) - I(y; \theta \mid y^\ast)$.
4. If the noise converges to normal noise, the score converges to hp-aware EPIG.
5. Normal noise is standardised.
6. The code computes the score with the noise of its quadrature rule. This noise is standardised for every valid rule, so claim 2 applies to the code: all the error of the rule is in the extra term. For some sequence of valid rules, the noise converges to normal noise.
7. Monte Carlo is the score with the noise of $M$ independent draws, which converges to normal noise. The Monte Carlo score is unbiased, and its variance is at most $C / M$.
8. $\theta$-averaged EPIG can be 0 where hp-aware EPIG is positive.
9. An estimator that sees only $M$ samples of the hyperparameters is biased for some posterior.

**Checked:**

- By `Export.lean`, at run time: the weights of the rule are positive, and two of its nodes differ.
- By `Export.lean`, for each request: the size is correct and the numbers are finite. The posterior weights are at least 0 and sum to 1 within $10^{-9}$. Each pair $(y, y^\ast)$ is a valid bivariate Gaussian. Each score is finite.
- By `LeanProcess`, before a run: the proof builds against the code that runs.
- By `bash check.sh active_learning`, at build time: `proof` proves exactly `Spec`, with the standard axioms.

**Tested** in [`tests/test_reference.py`](tests/test_reference.py): on posteriors of the experiment, Lean's scores equal those of a torch twin of `Methods.lean` (`support/reference_hp_epig.py`) to $10^{-12}$ of the score. The test uses the same wrapper as the experiment (`LeanHpEpig`), so it also covers the layout of the arrays.

**Assumed:**

- The code's `exp`, `log` and `sqrt` are the real functions (`Float.exp` and `Float.log` come from the C library).
- Real numbers stand in for floating-point numbers.
- Python's GP computes the posterior weights and the predictive correctly. `Export.lean` checks only that they are valid.
- The noise of Gauss-Hermite rules converges to normal noise as the number of nodes increases. Claim 6 proves convergence for a different sequence of rules.

**Not covered:**

- Rounding. It decides exact ties: before a rule queries off the line, a point and its mirror image have the same score over $\mathbb{R}$. A different machine, BLAS or order of operations can select the other point, which changes the queries of that seed. The means over 40 seeds should agree within their standard errors.
- Three steps of `Methods.lean` that are for floating point only. They change nothing over $\mathbb{R}$, so the proof cannot see them: the shift in `logMix`; the hypotheses of weight 0 that the choice of the shift ignores; and the hypotheses of weight 0 that `hpEpig` skips, where 0 times NaN would be NaN. No test makes them visible.
- The accuracy of the 20-node rule. Lean proves convergence, not a rate. The accuracy is measured (see [The quadrature rule](#the-quadrature-rule)).
- The input checks of `Export.lean`, and the torch code: the GP, the baselines, the active-learning loop and the metrics. No test covers them.
- The timings.

Only Linux on an x86-64 CPU was tested. Nothing was run on macOS or on a GPU.

## Caveats

- The setting is chosen to show the effect. The settings were tuned on seeds 0 to 19, and the sensitivity table also uses these seeds.
- The probe count is a lower bound. hp-aware EPIG sometimes tests the structure with queries off the line that have one input high. These count as edge queries.
- The grid is coarse (6 hypotheses, 270 pool points), so the posterior and the predictive of the mixture are exact.

## Research task

For an agent: make `hpEpig` cheaper per call while `proof : Spec` still holds and the results do not change. In `uv run experiment.py`, its 600 calls took 262 s (`seconds.lean` in the saved run). Each call has up to 270 candidates, 36 targets and 6 hypotheses, with the 20 by 20 rule. Claim 6 of `Spec.lean` fixes the value of the score over $\mathbb{R}$, so the task is to compute the same function in fewer operations.

- Change only `algorithm/Methods.lean` and the `.lean` files in `proofs/` (see the root `AGENTS.md`).
- `bash check.sh active_learning` and `uv run pytest demos/active_learning/tests` must pass.
- Keep the three steps that are for floating point only (see Not covered), or replace them with steps that keep each score finite.
- Rounding decides exact ties. Compare the tables of `uv run experiment.py` before and after within their standard errors, not seed by seed.
