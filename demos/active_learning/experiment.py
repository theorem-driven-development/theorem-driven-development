"""Active learning with hyperparameter-aware EPIG, computed in Lean

THE EXPERIMENT. Two inputs (x1, x2) in [0, 1]^2, such as two doses. Every past run raised both
inputs together (a fixed-ratio protocol), so the history lies on the line x1 = x2. A budget
x1 + x2 <= 1.1 rules out running both high, but predictions are wanted in that corner,
T = [0.75, 1]^2. A Gaussian process (GP) does not know whether the unknown f is additive,
f1(x1) + f2(x2), or a general function of both, and that decides everything. If f is additive,
affordable runs with one input high and the other low pin down f on T. If it is not, no
affordable run helps much. Runs on the line cannot tell the two apart, but runs off it with
both inputs low (probes) can.

The model has six hypotheses θ (additive or joint, each with three lengthscales), an exact
posterior over them, and predicts with the posterior mixture of their GPs. Four rules choose 15
queries, one at a time, from the affordable points of a grid:

* `hp_epig`: hyperparameter-aware EPIG, the mutual information between a candidate's label and a
  target's label when both come from the mixture over θ, computed in Lean;
* `epig_avg`: EPIG under each θ, averaged with the posterior weights (`support/baseline_epig.py`);
* `epig_map`: EPIG under the most probable θ (`support/baseline_epig.py`);
* `random`: an affordable point drawn uniformly.

All four predict with the same mixture, so they differ only in where they query. A seed fixes
the history and every label's noise, and every rule sees the same draws. Run it inside this
folder:

    uv run experiment.py                                            # held-out seeds 20-59
    uv run experiment.py --truth interaction                        # the control: f is not additive
    uv run experiment.py --first-seed 0 --seeds 20 --jitter 0.02    # a row of the sensitivity table

`uv run experiment.py --help` lists the other settings. A run writes `results/runs/<settings>.json`
and prints a summary, and `uv run python -m support.report` makes the tables and figures from
the saved runs.

Bridge: `bridge/`. One Lean session (`lake exe active_learning`) serves the whole run. For each
query of `hp_epig`, Python sends Lean the posterior weights and, under each θ, the bivariate
Gaussian of the labels (y, y*) for every candidate and target. Lean answers with every
candidate's score.

Claim relied on: `ActiveLearning.Spec` in `Spec.lean`, over the reals, for valid inputs
(`Export.lean` checks them, in floating point). Lean's score is the Spec's `score` with the
quadrature rule's noise (claim 6). So it is θ-averaged EPIG plus the rule's estimate of
I(y; θ) - I(y; θ | y*), and EPIG under θ when θ is known (claim 2). How close the 20-node rule
is to hyperparameter-aware EPIG is not part of the claim: `support/quadrature.py` measures it.

A run records whether the proof checked (`proved`). If it did not, the run goes on, with a
warning that the score is NOT verified.
"""

import math
import os
import platform
import shlex
import subprocess
import sys
import time
from argparse import ArgumentParser, Namespace
from pathlib import Path
from typing import Any, Literal, NamedTuple, Self

import numpy as np
import torch
from torch import Tensor

from lean_bridge import LeanProcess
from support.baseline_epig import epig_averaged, epig_map, epig_per_theta
from support.runs import summary, write

# The defaults of the settings, which the command line can change. They were chosen on seeds
# 0-19; the results in README.md are on seeds 20-59.
NOISE = 0.1  # the standard deviation of the label noise, known to the model
CORNER = 0.75  # the target region T = [CORNER, 1]^2
BUDGET = 1.1  # affordable runs: x1 + x2 <= BUDGET
HISTORY = 7  # past runs, at (t, t) with t ~ U(0, BUDGET / 2)
LEVELS = 21  # the grid of runs: 21 levels of each input, 0.05 apart
ACQUISITION_SIDE = 6  # EPIG averages over a 6 x 6 grid of targets in T
EVALUATION_SIDE = 12  # the error is measured on a 12 x 12 grid in T
LENGTHSCALES = (0.15, 0.25, 0.4)
PRIOR_ADDITIVE = 0.15  # the prior probability that f is additive
STEPS = 15  # queries per run
FIRST_SEED, SEEDS = 20, 40
# The quadrature rule: probabilists' Gauss-Hermite with 20 nodes. Along hp_epig's runs, its
# scores are within 2% of a 40-node rule's in 90% of steps (`uv run python -m support.quadrature`).
NODES = 20
DTYPE = torch.float64  # as Lean's Float
DEMO = Path(__file__).resolve().parent
RUNS = DEMO / "results" / "runs"
PROOF = "demos.active_learning.proofs.Proof"

Truth = Literal["additive", "exact", "phase", "no-cancel", "interaction"]
Method = Literal["hp_epig", "epig_avg", "epig_map", "random"]
METHODS: tuple[Method, ...] = ("hp_epig", "epig_avg", "epig_map", "random")


# The problem

# The unknown f, of which `additive` is the experiment's and `interaction` the control's. In
# the first four the effects of x1 and x2 cancel along x1 = x2, partly, exactly, with a phase
# shift, or not at all.
TRUTHS: dict[Truth, str] = {
    "additive": "sin 2πx1 − 0.7 sin 2πx2",
    "exact": "sin 2πx1 − sin 2πx2",
    "phase": "sin 2πx1 − sin 2π(x2 − 0.1)",
    "no-cancel": "sin 2πx1 + 0.8 cos 1.5πx2",
    "interaction": "sin 2πx1 − 0.7 sin 2πx2 + 6 (x1 − 0.5)(x2 − 0.5)",
}


def truth(x: Tensor, name: Truth) -> Tensor:
    """f at the points x, [Q, 2] -> [Q]."""
    x1, x2 = x[:, 0], x[:, 1]
    if name == "additive":
        return (2 * math.pi * x1).sin() - 0.7 * (2 * math.pi * x2).sin()
    if name == "exact":
        return (2 * math.pi * x1).sin() - (2 * math.pi * x2).sin()
    if name == "phase":
        return (2 * math.pi * x1).sin() - (2 * math.pi * (x2 - 0.1)).sin()
    if name == "no-cancel":
        return (2 * math.pi * x1).sin() + 0.8 * (1.5 * math.pi * x2).cos()
    if name == "interaction":
        return truth(x, "additive") + 6 * (x1 - 0.5) * (x2 - 0.5)
    raise AssertionError(name)


def affordable(budget: float) -> Tensor:
    """The pool: the points of the grid with x1 + x2 <= budget, [P, 2]."""
    levels = torch.linspace(0, 1, LEVELS, dtype=DTYPE)
    grid = torch.cartesian_prod(levels, levels)
    return grid[grid.sum(1) <= budget + 1e-9]


def history(gen: torch.Generator, budget: float, jitter: float) -> Tensor:
    """The past runs, [HISTORY, 2]: on the line x1 = x2 within the budget, moved off it by
    Gaussian noise of standard deviation `jitter` (none by default)."""
    t = torch.rand(HISTORY, generator=gen, dtype=DTYPE) * budget / 2
    off = jitter * torch.randn(HISTORY, 2, generator=gen, dtype=DTYPE)  # drawn even for jitter 0
    return (torch.stack([t, t], 1) + off).clamp(0, 1)


def draw(seed: int, name: Truth, budget: float, jitter: float) -> tuple[Tensor, ...]:
    """The history and its labels, and the pool and the label each point would get, all drawn
    up front from the seed: the same for every rule."""
    gen = torch.Generator().manual_seed(seed)
    x = history(gen, budget, jitter)
    y = truth(x, name) + NOISE * torch.randn(len(x), generator=gen, dtype=DTYPE)
    pool = affordable(budget)
    y_pool = truth(pool, name) + NOISE * torch.randn(len(pool), generator=gen, dtype=DTYPE)
    return x, y, pool, y_pool


def grid_in(low: float, side: int) -> Tensor:
    """The cell centres of a side x side grid on [low, 1]^2, [side², 2]."""
    g = low + (1 - low) * (torch.arange(side, dtype=DTYPE) + 0.5) / side
    return torch.cartesian_prod(g, g)


ACQUISITION = grid_in(CORNER, ACQUISITION_SIDE)  # the targets x* of EPIG
EVALUATION = grid_in(CORNER, EVALUATION_SIDE)  # where the error is measured


def kind(x: Tensor) -> list[str]:
    """Each query's kind, for the report: a `probe` is off the line (|x1 - x2| >= 0.2) and far
    from T in both inputs (both at most 0.5), so that under any fixed θ it says little about T;
    `line` is within 0.2 of x1 = x2; `edge` is the rest, off the line with one input high."""
    off = (x[..., 0] - x[..., 1]).abs() >= 0.2 - 1e-9
    low = x.max(-1).values <= 0.5 + 1e-9
    return [
        "probe" if o and lo else "edge" if o else "line" for o, lo in zip(off, low, strict=True)
    ]


# The model: six hypotheses θ = (structure, lengthscale), and a GP under each

ADDITIVE = torch.tensor([True] * len(LENGTHSCALES) + [False] * len(LENGTHSCALES))  # [K]
ELL = torch.tensor(LENGTHSCALES * 2, dtype=DTYPE)  # [K]
K = len(ELL)


def log_prior(p_additive: float) -> Tensor:
    """log p(θ), [K]: P(additive) = p_additive, split evenly over the lengthscales, and so for
    joint."""
    n = len(LENGTHSCALES)
    return torch.tensor([p_additive / n] * n + [(1 - p_additive) / n] * n, dtype=DTYPE).log()


def kernel(a: Tensor, b: Tensor) -> Tensor:
    """k_θ(a, b) under every θ, [K, n, m]: additive, k_ℓ(a1, b1) + k_ℓ(a2, b2), or joint,
    2 k_ℓ(a1, b1) k_ℓ(a2, b2), with k_ℓ the RBF kernel. Both have prior variance 2."""
    k1 = torch.exp(-0.5 * (a[:, None, 0] - b[None, :, 0]) ** 2 / ELL[:, None, None] ** 2)
    k2 = torch.exp(-0.5 * (a[:, None, 1] - b[None, :, 1]) ** 2 / ELL[:, None, None] ** 2)
    return torch.where(ADDITIVE[:, None, None], k1 + k2, 2 * k1 * k2)


def gp(x: Tensor, y: Tensor, q: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Under every θ, the posterior mean [K, Q] and covariance [K, Q, Q] of f at the points q
    given the data (x, y), and log p(y | x, θ) [K]."""
    n = len(x)
    chol = torch.linalg.cholesky(kernel(x, x) + NOISE**2 * torch.eye(n, dtype=DTYPE))
    v = torch.linalg.solve_triangular(chol, kernel(x, q), upper=False)  # [K, n, Q]
    alpha = torch.linalg.solve_triangular(chol, y.expand(K, n)[..., None], upper=False)
    mean = (v.mT @ alpha)[..., 0]
    cov = kernel(q, q) - v.mT @ v
    log_ml = -0.5 * alpha[..., 0].pow(2).sum(-1) - chol.diagonal(dim1=-2, dim2=-1).log().sum(-1)
    return mean, cov, log_ml - 0.5 * n * math.log(2 * math.pi)


def posterior(x: Tensor, y: Tensor, prior: Tensor) -> Tensor:
    """p(θ | x, y), exact over the K hypotheses, [K]."""
    # Only the log marginal likelihood of gp is used; the query point x[:1] is a placeholder.
    return torch.softmax(prior + gp(x, y, x[:1])[2], 0)


class Predictive(NamedTuple):
    """Under each θ, the bivariate Gaussian of the noisy labels (y, y*_n) of every candidate p
    and target n: means m [K, P, 1] and ms [K, 1, N], variances v [K, P, 1] and vs [K, 1, N],
    and covariances c [K, P, N]."""

    m: Tensor
    v: Tensor
    ms: Tensor
    vs: Tensor
    c: Tensor


def pair_predictive(x: Tensor, y: Tensor, pool: Tensor, target: Tensor) -> Predictive:
    mean, cov, _ = gp(x, y, torch.cat([pool, target]))
    n = len(pool)
    # Part of the GP, which the claim assumes correct: a floor on the latent variance, against
    # rounding below 0, to which the noise variance 0.01 is added.
    var = cov.diagonal(dim1=-2, dim2=-1).clamp_min(1e-12) + NOISE**2  # [K, P + N]
    return Predictive(
        m=mean[:, :n, None],
        v=var[:, :n, None],
        ms=mean[:, None, n:],
        vs=var[:, None, n:],
        c=cov[:, :n, n:],
    )


# The one door into Lean


class LeanHpEpig:
    """Hyperparameter-aware EPIG, `hpEpig` of `algorithm/Methods.lean`, run by
    `lake exe active_learning` (`algorithm/Export.lean`) through the bridge.

    Starting it checks the proof of `Spec` against the current Methods.lean, from which
    `lake exe` builds what runs. If the proof does not check, it prints a warning that the score
    is NOT verified and runs anyway; `proved` says which.

    Args:
        targets: N, the targets that EPIG averages over.
        nodes: The quadrature rule's nodes, for E[g(z)] with z ~ N(0, 1).
        weights: Its weights, positive. Lean scales them to sum to 1, and shifts and scales the
            nodes to mean 0 and variance 1 (`Rule.standardise`).
    """

    def __init__(self, targets: int, nodes: np.ndarray, weights: np.ndarray) -> None:
        self.N = targets
        self.lean = LeanProcess(
            "active_learning",
            [K, targets, len(nodes), *nodes, *weights],
            proof=PROOF,
            unproved="warn",
        )
        self.proved = self.lean.proved
        self.calls, self.seconds = 0, 0.0

    def scores(self, w: Tensor, s: Predictive) -> Tensor:
        """The score of every candidate, [P], given the posterior weights w [K] and the
        predictive s."""
        P = s.m.shape[1]
        # Shapes with the same number of numbers but another meaning (P and N swapped) would
        # pass Lean's size check.
        shapes = [w.shape, s.m.shape, s.v.shape, s.ms.shape, s.vs.shape, s.c.shape]
        expected = [(K,), (K, P, 1), (K, P, 1), (K, 1, self.N), (K, 1, self.N), (K, P, self.N)]
        if shapes != expected:
            raise ValueError(f"the shapes must be {expected}, not {shapes}")
        # Glue, not covered: the tensors go as one list of float64s, each row-major (w[θ],
        # m[θ, p], v[θ, p], ms[θ, n], vs[θ, n], c[θ, p, n]), after P, which is how Export.lean
        # reads them. Nothing is rescaled: Lean normalises the weights itself, and refuses them
        # unless they sum to 1 within 1e-9.
        request = np.concatenate([[P], *(t.numpy().ravel() for t in (w, *s))])
        start = time.perf_counter()
        # VERIFIED(ActiveLearning.Spec): each score is θ-averaged EPIG plus the rule's estimate of
        # I(y; θ) - I(y; θ | y*), over the reals, if the proof checked and the inputs are valid.
        result = self.lean.call(request)
        self.calls += 1
        self.seconds += time.perf_counter() - start
        if len(result) != P:
            raise RuntimeError(f"Lean's result has {len(result)} numbers, not P = {P}")
        # Glue, not covered: the float64 scores become a tensor, unchanged.
        return torch.from_numpy(result)

    def close(self) -> None:
        self.lean.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def gauss_hermite(n: int) -> tuple[np.ndarray, np.ndarray]:
    """The probabilists' Gauss-Hermite rule with n nodes, its weights summing to √(2π)."""
    return np.polynomial.hermite_e.hermegauss(n)


# The acquisition rules


def acquire(
    method: Method,
    w: Tensor,
    s: Predictive,
    e_theta: Tensor,
    lean: LeanHpEpig,
    rand: torch.Generator,
) -> Tensor:
    """The rule's score of every candidate, [P]; the rule queries the highest."""
    if method == "hp_epig":
        # VERIFIED(ActiveLearning.Spec): the guarantee of `LeanHpEpig.scores`.
        return lean.scores(w, s)
    if method == "epig_avg":
        return epig_averaged(w, e_theta)
    if method == "epig_map":
        return epig_map(w, e_theta)
    if method == "random":
        return torch.rand(s.m.shape[1], generator=rand, dtype=DTYPE)
    raise AssertionError(method)


# The loop


def run(method: Method, seed: int, a: Namespace, lean: LeanHpEpig) -> dict[str, Any]:
    """One run of active learning: `a.steps` queries chosen by `method`, from the history and
    the label noise of `seed`. After the history and after each query: the target RMSE of the
    mixture's prediction, the target RMSE if only the additive hypotheses were trusted, and
    P(additive). For each query: the point, the rule's score there, and θ-averaged EPIG there
    (for hp_epig, the part of the score that ignores what y says about θ)."""
    x, y, pool, y_pool = draw(seed, a.truth, a.budget, a.jitter)
    f_eval = truth(EVALUATION, a.truth)
    prior = log_prior(a.prior_add)
    rand = torch.Generator().manual_seed(10_000 + seed)  # random's own draws
    n = len(LENGTHSCALES)
    out: dict[str, Any] = {"seed": seed}
    for record in ("x", "kind", "score", "theta_averaged", "rmse", "rmse_additive", "p_additive"):
        out[record] = []
    for step in range(a.steps + 1):
        w = posterior(x, y, prior)
        means = gp(x, y, EVALUATION)[0]  # [K, Q]
        mean = (w[:, None] * means).sum(0)  # the mixture's prediction, which is reported
        mean_additive = (w[:n, None] * means[:n]).sum(0) / w[:n].sum()
        out["rmse"].append(rmse(mean, f_eval))
        out["rmse_additive"].append(rmse(mean_additive, f_eval))
        out["p_additive"].append(w[:n].sum().item())
        if step == a.steps:
            break
        s = pair_predictive(x, y, pool, ACQUISITION)
        e_theta = epig_per_theta(s.v, s.vs, s.c)  # [K, P]
        score = acquire(method, w, s, e_theta, lean, rand)
        i = int(score.argmax())
        out["x"].append(pool[i].tolist())
        out["kind"] += kind(pool[i : i + 1])
        out["score"].append(score[i].item())
        out["theta_averaged"].append(epig_averaged(w, e_theta)[i].item())
        x, y = torch.cat([x, pool[i : i + 1]]), torch.cat([y, y_pool[i : i + 1]])
        keep = torch.arange(len(pool)) != i
        pool, y_pool = pool[keep], y_pool[keep]
    return out


# Metrics


def rmse(prediction: Tensor, f: Tensor) -> float:
    return (prediction - f).pow(2).mean().sqrt().item()


# Output


def run_file(a: Namespace) -> Path:
    """results/runs/<truth>-seeds<first>-<last>[-<each setting not at its default>].json"""
    name = f"{a.truth}-seeds{a.first_seed}-{a.first_seed + a.seeds - 1}"
    for setting, default in (
        ("prior_add", PRIOR_ADDITIVE),
        ("jitter", 0.0),
        ("budget", BUDGET),
        ("steps", STEPS),
        ("nodes", NODES),
    ):
        if getattr(a, setting) != default:
            name += f"-{setting.replace('_', '')}{getattr(a, setting):g}"
    return RUNS / f"{name}.json"


def git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=DEMO, capture_output=True, text=True, check=True
    ).stdout.strip()


def command() -> str:
    return f"uv run experiment.py {shlex.join(sys.argv[1:])}".strip()


# The command line


def arguments() -> Namespace:
    ap = ArgumentParser(description="Active learning with hyperparameter-aware EPIG in Lean.")
    ap.add_argument("--seeds", type=int, default=SEEDS, help="how many seeds (default 40)")
    ap.add_argument(
        "--first-seed", type=int, default=FIRST_SEED, help="seeds 0-19 chose the settings"
    )
    ap.add_argument("--steps", type=int, default=STEPS, help="queries per run (default 15)")
    ap.add_argument(
        "--prior-add", type=float, default=PRIOR_ADDITIVE, help="prior P(additive) (0.15)"
    )
    ap.add_argument(
        "--jitter", type=float, default=0.0, help="sd of the past runs around x1 = x2 (0)"
    )
    ap.add_argument(
        "--budget",
        type=float,
        default=BUDGET,
        help="affordable runs have x1 + x2 <= budget, and the past runs t <= budget / 2 (1.1)",
    )
    ap.add_argument(
        "--truth",
        default="additive",
        choices=list(TRUTHS),
        help="f: " + "; ".join(f"{k}: {v}" for k, v in TRUTHS.items()),
    )
    ap.add_argument(
        "--nodes",
        type=int,
        default=NODES,
        help="nodes of hp_epig's Gauss-Hermite rule (20); a call's cost grows as nodes²",
    )
    return ap.parse_args()


def experiment(a: Namespace) -> dict[str, Any]:
    """Every rule on every seed, and what the run needs to be reported and repeated."""
    seeds = range(a.first_seed, a.first_seed + a.seeds)
    # The code that runs is the code at the start.
    commit = git("rev-parse", "HEAD")
    dirty = git("status", "--porcelain", "--untracked-files=no") != ""
    start = time.perf_counter()
    methods, seconds = {}, {}
    with LeanHpEpig(len(ACQUISITION), *gauss_hermite(a.nodes)) as lean:
        for method in METHODS:
            t = time.perf_counter()
            methods[method] = [run(method, seed, a, lean) for seed in seeds]
            seconds[method] = time.perf_counter() - t
            print(f"  {method}: {len(seeds)} runs, {seconds[method]:.0f} s", flush=True)
    seconds |= {"total": time.perf_counter() - start, "lean": lean.seconds}
    return {
        "settings": {
            "truth": a.truth,
            "f": TRUTHS[a.truth],
            "first_seed": a.first_seed,
            "seeds": a.seeds,
            "steps": a.steps,
            "prior_add": a.prior_add,
            "jitter": a.jitter,
            "budget": a.budget,
            "noise": NOISE,
            "corner": CORNER,
            "history": HISTORY,
            "levels": LEVELS,
            "acquisition_side": ACQUISITION_SIDE,
            "evaluation_side": EVALUATION_SIDE,
            "lengthscales": list(LENGTHSCALES),
            "nodes": a.nodes,
        },
        "proof": PROOF,
        "proved": bool(lean.proved),
        "command": command(),
        "commit": commit,
        "dirty": dirty,
        "machine": f"{platform.system()} {platform.machine()}, CPU, {os.cpu_count()} cores",
        "torch": torch.__version__,
        "seconds": seconds,
        "lean_calls": lean.calls,
        "methods": methods,
    }


def main() -> None:
    a = arguments()
    # The GP's tensors are small: torch is fastest here on one thread, which also leaves the
    # cores to Lean, which scores the candidates in parallel.
    torch.set_num_threads(1)
    run = experiment(a)
    path = run_file(a)
    write(run, path)  # support/runs.py
    print(summary(run))
    print(f"Wrote {path.relative_to(DEMO)}")


if __name__ == "__main__":
    main()
