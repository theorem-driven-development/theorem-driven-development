"""Tables and figures from the saved runs of experiment.py.

It reads every `results/runs/*.json` (it never runs the model), picks out the runs of README.md
by their settings, and writes into `results/`:

* `main.md`: on the held-out seeds 20-59, the target RMSE of each rule after some of the
  queries, the paired differences from hp-aware EPIG, and hp-aware against θ-averaged EPIG query
  by query;
* `behaviour.md`: what each rule does: P(additive), the kinds of queries, the probes, the error
  if only the additive hypotheses were trusted, and hp-aware EPIG's score at its probes and at
  its other queries, split into θ-averaged EPIG and the extra term; and query by query, the
  kinds of each rule's queries and hp-aware EPIG's extra term;
* `seed24.md`: one run, step by step: hp-aware and θ-averaged EPIG on seed 24;
* `sensitivity.md`: hp-aware against θ-averaged and MAP EPIG on seeds 0-19, with one setting
  changed at a time;
* `control.md`: the control, in which f is not additive, on seeds 20-59;
* `nodes.md`: hp-aware EPIG with quadrature rules of 10, 20 and 40 nodes, on seeds 20-59;
* `queries.png`: the problem, and where each EPIG rule queried, over all held-out seeds;
* `dynamics.png`: the target error, P(additive) and the share of probes, query by query;
* `summary.png` and `summary.svg`: the figure for the blog, with no text beyond its title and
  labels (a caption explains it): where MAP, θ-averaged and hp-aware EPIG queried, and
  P(additive) and the target error, query by query.

Run it from the demo folder: `uv run python -m support.report`.
"""

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from experiment import (
    BUDGET,
    METHODS,
    NODES,
    PRIOR_ADDITIVE,
    STEPS,
    TRUTHS,
    affordable,
    truth,
)
from matplotlib import patheffects, rc_context
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon, Rectangle
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

from support.runs import mean_se, outcome

DEMO = Path(__file__).resolve().parents[1]
RESULTS = DEMO / "results"
RUNS = RESULTS / "runs"
COMMAND = "uv run python -m support.report"
DEFAULTS = {"truth": "additive", "steps": STEPS, "prior_add": PRIOR_ADDITIVE, "jitter": 0.0,
            "budget": BUDGET, "nodes": NODES}  # fmt: skip
WALKTHROUGH = 24  # the seed of seed24.md
MARKS = (0, 3, 6, 9, 15)  # the queries after which main.md gives the error
KINDS = ("line", "edge", "probe")  # of a query, as experiment.kind names them
RULE_SIZES = (10, 20, 40)  # the quadrature rules of nodes.md, by their nodes

# One row of the sensitivity table per change from the default, in this order.
SENSITIVITY: list[tuple[str, dict[str, Any]]] = [
    ("none (default)", {}),
    *((f"history jitter σ = {j}", {"jitter": j}) for j in (0.01, 0.02, 0.05)),
    *((f"prior P(additive) = {p}", {"prior_add": p}) for p in (0.3, 0.5)),
    *((f"budget {b:.1f}", {"budget": b}) for b in (1.0, 1.2, 1.3)),
    ("exact cancellation, f = " + TRUTHS["exact"], {"truth": "exact"}),
    ("phase-shifted, f = " + TRUTHS["phase"], {"truth": "phase"}),
    ("no cancellation, f = " + TRUTHS["no-cancel"], {"truth": "no-cancel"}),
]

LABEL = {"hp_epig": "hp-aware EPIG", "epig_avg": "EPIG (θ-averaged)", "epig_map": "EPIG (MAP θ)",
         "random": "random"}  # fmt: skip
# The light-mode reference palette of the dataviz guidelines: the three EPIG rules in the first
# three categorical slots, random in the reference grey; the same in every figure.
COLOUR = {"hp_epig": "#257de0", "epig_avg": "#f47230", "epig_map": "#00b894",
          "random": "#9c9c9c"}  # fmt: skip
INK, SECONDARY, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"

Run = dict[str, Any]


# The runs


def load_runs() -> list[Run]:
    return [json.loads(p.read_text()) | {"file": p.name} for p in sorted(RUNS.glob("*.json"))]


def find(runs: list[Run], first_seed: int, seeds: int, **changes: Any) -> Run | None:
    """The run of these seeds whose settings are the defaults but for `changes`."""
    wanted = DEFAULTS | changes | {"first_seed": first_seed, "seeds": seeds}
    for run in runs:
        if all(run["settings"][k] == v for k, v in wanted.items()):
            return run
    return None


def records(run: Run, method: str, key: str) -> np.ndarray:
    """One record of every seed's run of `method`: [seeds, ...]."""
    return np.array([r[key] for r in run["methods"][method]])


def probes(run: Run, method: str) -> np.ndarray:
    """[seeds, steps]: whether each query was a probe."""
    return records(run, method, "kind") == "probe"


# The tables


def pm(xs: np.ndarray, digits: int = 3, sign: str = "") -> str:
    mu, se = mean_se(xs)
    return f"{mu:{sign}.{digits}f} ± {se:.{digits}f}"


def paired(run: Run, method: str, key: str = "final") -> np.ndarray:
    """Seed by seed, `method`'s target RMSE minus hp-aware EPIG's: after the last query, or
    the mean over the queries."""
    a, b = records(run, method, "rmse"), records(run, "hp_epig", "rmse")
    return a[:, -1] - b[:, -1] if key == "final" else a[:, 1:].mean(1) - b[:, 1:].mean(1)


def spread(xs: np.ndarray) -> str:
    """The mean, and the 5th and 95th percentiles."""
    low, high = np.percentile(xs, [5, 95])
    return f"{xs.mean():+.3f} ({low:+.3f} to {high:+.3f})"


def provenance(runs: list[Run]) -> list[str]:
    lines = [f"Written by `{COMMAND}` from these runs of `experiment.py`, in `results/runs/`:", ""]
    for run in runs:
        dirty = ", with uncommitted changes" if run["dirty"] else ""
        checked = "checked" if run["proved"] else "did NOT check"
        lines.append(
            f"- `{run['command']}` (`{run['file']}`), at commit {run['commit'][:12]}{dirty}, "
            f"on {run['machine']} with torch {run['torch']}, in "
            f"{run['seconds']['total']:.0f} s ({run['lean_calls']} calls of Lean, "
            f"{run['seconds']['lean']:.0f} s). The proof, `{run['proof']}`, {checked}."
        )
    return lines + [""]


def rmse_table(run: Run) -> list[str]:
    steps = run["settings"]["steps"]
    marks = [k for k in MARKS if k <= steps]
    head = ["start" if k == 0 else f"after {k}" for k in marks]
    lines = [
        "| rule | " + " | ".join(head) + f" | mean over 1–{steps} | final P(additive) |",
        "|---" * (len(marks) + 3) + "|",
    ]
    for m in METHODS:
        e = records(run, m, "rmse")
        cells = [pm(e[:, k]) if k else f"{e[:, 0].mean():.3f}" for k in marks]
        p_end = records(run, m, "p_additive")[:, -1].mean()
        lines.append(
            f"| {LABEL[m]} | " + " | ".join(cells) + f" | {pm(e[:, 1:].mean(1))} | {p_end:.2f} |"
        )
    return lines


def paired_table(run: Run) -> list[str]:
    steps = run["settings"]["steps"]
    lines = [f"| rule | mean RMSE over queries 1–{steps} | final RMSE |", "|---|---|---|"]
    for m in METHODS[1:]:
        mean, final = paired(run, m, "mean"), paired(run, m)
        lines.append(
            f"| {LABEL[m]} | {pm(mean, sign='+')} ({outcome(mean)}) "
            f"| {pm(final, sign='+')} ({outcome(final)}) |"
        )
    return lines


PAIRED = (
    "The other rule's target RMSE minus hp-aware EPIG's, seed by seed (positive: hp-aware EPIG's "
    "error is lower), mean ± s.e., and the numbers of seeds in which hp-aware EPIG's error is "
    "lower / the same / higher."
)


def main_md(run: Run) -> str:
    seeds, steps = run["settings"]["seeds"], run["settings"]["steps"]
    hp, avg = records(run, "hp_epig", "rmse"), records(run, "epig_avg", "rmse")
    lines = [
        "# Results on the held-out seeds",
        "",
        *provenance([run]),
        f"The target RMSE of each rule after k of the {steps} queries, mean ± s.e. over the "
        f"{seeds} seeds (sd / √{seeds} with the sample sd), and the mean P(additive) after the "
        "last query. Every rule predicts with the same posterior mixture; they differ only in "
        "where they query.",
        "",
        *rmse_table(run),
        "",
        "## Paired differences",
        "",
        PAIRED,
        "",
        *paired_table(run),
        "",
        "## Query by query: hp-aware against θ-averaged EPIG",
        "",
        "| k | hp-aware EPIG | θ-averaged EPIG | θ-averaged minus hp-aware | seeds where "
        "hp-aware is lower / the same / higher |",
        "|---|---|---|---|---|",
    ]
    for k in range(1, steps + 1):
        d = avg[:, k] - hp[:, k]
        lines.append(
            f"| {k} | {hp[:, k].mean():.3f} | {avg[:, k].mean():.3f} | {d.mean():+.3f} "
            f"| {outcome(d)} |"
        )
    d = paired(run, "epig_avg")
    p_hp, p_avg = records(run, "hp_epig", "p_additive"), records(run, "epig_avg", "p_additive")
    worse = [
        f"seed {r['seed']}: {hp[i, -1]:.3f} against {avg[i, -1]:.3f}, P(additive) "
        f"{p_hp[i, -1]:.2f} against {p_avg[i, -1]:.2f}"
        for i, r in enumerate(run["methods"]["hp_epig"])
        if d[i] < 0
    ]
    lines += [
        "",
        "Seeds in which hp-aware EPIG ends with a higher error than θ-averaged EPIG (final "
        "target RMSE and P(additive), hp-aware first): " + ("; ".join(worse) or "none") + ".",
    ]
    return "\n".join(lines) + "\n"


def behaviour_md(run: Run) -> str:
    seeds, steps = run["settings"]["seeds"], run["settings"]["steps"]
    k6 = min(6, steps)
    lines = [
        "# What each rule does",
        "",
        *provenance([run]),
        "Kinds of query: a probe is off the line (|x1 − x2| ≥ 0.2) with both inputs at most "
        "0.5; line is within 0.2 of x1 = x2; edge is the rest (off the line, one input high). "
        "Means over the seeds. The first probe is the median query number of the first probe, "
        "over the runs that make one, with its interquartile range. The error if additive is "
        "the target RMSE of the prediction of the additive hypotheses alone, weighted by their "
        "posterior weights.",
        "",
        "| rule | P(additive) start | P(additive) end | seeds ending above 0.9 | line / edge / "
        f"probe queries | runs with a probe | probes per run | first probe | final RMSE "
        f"(if additive) | RMSE after {k6} (if additive) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for m in METHODS:
        p_add = records(run, m, "p_additive")
        kinds = records(run, m, "kind")
        share = "{:.0%} / {:.0%} / {:.0%}".format(*((kinds == k).mean() for k in KINDS))
        probe = probes(run, m)
        first = [int(np.argmax(row)) + 1 for row in probe if row.any()]
        quartiles = np.percentile(first, [25, 50, 75]) if first else None
        first_text = (
            f"{quartiles[1]:.0f} ({quartiles[0]:.0f}–{quartiles[2]:.0f})" if first else "none"
        )
        e, a = records(run, m, "rmse"), records(run, m, "rmse_additive")
        lines.append(
            f"| {LABEL[m]} | {p_add[:, 0].mean():.2f} | {p_add[:, -1].mean():.2f} "
            f"| {int((p_add[:, -1] > 0.9).sum())}/{seeds} | {share} | {len(first)}/{seeds} "
            f"| {probe.sum(1).mean():.1f} | {first_text} | {e[:, -1].mean():.3f} "
            f"({a[:, -1].mean():.3f}) | {e[:, k6].mean():.3f} ({a[:, k6].mean():.3f}) |"
        )
    score, part = records(run, "hp_epig", "score"), records(run, "hp_epig", "theta_averaged")
    extra = score - part  # [seeds, steps]: the rule's estimate of I(y; θ) - I(y; θ | y*)
    probe = probes(run, "hp_epig")
    lines += [
        "",
        "## hp-aware EPIG's score",
        "",
        "At the queries hp-aware EPIG made, the mean of its score (the rule's estimate of the "
        "mixture's mutual information, in nats), of θ-averaged EPIG at the same point and "
        "posterior, and of the rest, the extra term: the rule's estimate of "
        "I(y; θ) − I(y; θ | y*) (claims 2 and 6 of `Spec.lean`), with its 5th and 95th "
        "percentiles.",
        "",
        "| queries | number | score | θ-averaged EPIG | the extra term (5% to 95%) |",
        "|---|---|---|---|---|",
    ]
    for name, chosen in (("probes", probe), ("other queries", ~probe)):
        if chosen.any():
            s, t = score[chosen].mean(), part[chosen].mean()
            lines.append(
                f"| {name} | {chosen.sum()} | {s:.3f} | {t:.3f} | {spread(extra[chosen])} |"
            )
    lines += [
        "",
        "## Query by query",
        "",
        "The kinds of each rule's query k, as numbers of seeds (line / edge / probe), and the "
        "extra term of hp-aware EPIG's query k, mean with 5th and 95th percentiles over the "
        "seeds.",
        "",
        "| k | " + " | ".join(LABEL[m] for m in METHODS) + " | hp-aware EPIG's extra term |",
        "|---" * (len(METHODS) + 2) + "|",
    ]
    kinds = {m: records(run, m, "kind") for m in METHODS}
    for k in range(steps):
        counts = [" / ".join(str(int((kinds[m][:, k] == c).sum())) for c in KINDS) for m in METHODS]
        lines.append(f"| {k + 1} | " + " | ".join(counts) + f" | {spread(extra[:, k])} |")
    return "\n".join(lines) + "\n"


def seed_md(run: Run, seed: int) -> str:
    hp = next(r for r in run["methods"]["hp_epig"] if r["seed"] == seed)
    avg = next(r for r in run["methods"]["epig_avg"] if r["seed"] == seed)
    lines = [
        f"# One run, step by step: seed {seed}",
        "",
        *provenance([run]),
        f"The history alone gives P(additive) = {hp['p_additive'][0]:.2f} and target RMSE "
        f"{hp['rmse'][0]:.3f}. Each row is query k of each rule: the point, its kind, and "
        "P(additive) and the target RMSE after it. For hp-aware EPIG, its score at the point "
        "and the θ-averaged EPIG part of it (nats); for θ-averaged EPIG, the target RMSE of "
        "its additive hypotheses alone.",
        "",
        "| k | hp-aware EPIG | kind | P(add) | RMSE | score | θ-averaged part | θ-averaged "
        "EPIG | kind | P(add) | RMSE | RMSE if additive |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for k in range(len(hp["x"])):
        a, b = hp, avg  # the two rules' columns
        bold = "**" if a["kind"][k] == "probe" else ""
        lines.append(
            f"| {k + 1} | {bold}({a['x'][k][0]:.2f}, {a['x'][k][1]:.2f}){bold} "
            f"| {bold}{a['kind'][k]}{bold} | {a['p_additive'][k + 1]:.2f} "
            f"| {a['rmse'][k + 1]:.3f} | {a['score'][k]:.3f} | {a['theta_averaged'][k]:.3f} "
            f"| ({b['x'][k][0]:.2f}, {b['x'][k][1]:.2f}) | {b['kind'][k]} "
            f"| {b['p_additive'][k + 1]:.2f} | {b['rmse'][k + 1]:.3f} "
            f"| {b['rmse_additive'][k + 1]:.3f} |"
        )
    return "\n".join(lines) + "\n"


def sensitivity_md(rows: list[tuple[str, Run]]) -> str:
    lines = [
        "# When the effect appears",
        "",
        *provenance([run for _, run in rows]),
        "On seeds 0–19, the seeds on which the settings were chosen, with one setting changed "
        "at a time: the mean target RMSE over queries 1–15 of hp-aware and θ-averaged EPIG; "
        "their paired difference (θ-averaged minus hp-aware, mean ± s.e., and the numbers of "
        "seeds in which hp-aware's is lower / the same / higher); the final target RMSE of "
        "both, with the same counts; the paired difference of the mean RMSE from MAP EPIG; "
        "and the mean P(additive) after the history alone, and after the last query of "
        "hp-aware and of θ-averaged EPIG.",
        "",
        "| change from the default | hp-aware | θ-averaged | difference | final hp-aware / "
        "θ-averaged | MAP minus hp-aware | P(additive) start | P(additive) end, hp-aware / "
        "θ-averaged |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for label, run in rows:
        mean_avg, final_avg = paired(run, "epig_avg", "mean"), paired(run, "epig_avg")
        mean_map = paired(run, "epig_map", "mean")
        hp, avg = records(run, "hp_epig", "rmse"), records(run, "epig_avg", "rmse")
        p_hp = records(run, "hp_epig", "p_additive")
        p_avg = records(run, "epig_avg", "p_additive")
        lines.append(
            f"| {label} | {hp[:, 1:].mean():.3f} | {avg[:, 1:].mean():.3f} "
            f"| {pm(mean_avg, sign='+')} ({outcome(mean_avg)}) "
            f"| {hp[:, -1].mean():.3f} / {avg[:, -1].mean():.3f} ({outcome(final_avg)}) "
            f"| {pm(mean_map, sign='+')} ({outcome(mean_map)}) | {p_hp[:, 0].mean():.2f} "
            f"| {p_hp[:, -1].mean():.2f} / {p_avg[:, -1].mean():.2f} |"
        )
    return "\n".join(lines) + "\n"


def control_md(run: Run) -> str:
    lines = [
        "# The control: f is not additive",
        "",
        *provenance([run]),
        f"f = {run['settings']['f']}, on seeds 20–59. The target RMSE after k queries, mean ± "
        "s.e. over the seeds, and the mean P(additive) after the last query:",
        "",
        *rmse_table(run),
        "",
        PAIRED,
        "",
        *paired_table(run),
        "",
        "| rule | probes per run | runs with a probe |",
        "|---|---|---|",
    ]
    for m in METHODS:
        probe = probes(run, m)
        lines.append(
            f"| {LABEL[m]} | {probe.sum(1).mean():.1f} | {int(probe.any(1).sum())}/{len(probe)} |"
        )
    return "\n".join(lines) + "\n"


def nodes_md(rows: list[tuple[int, Run]]) -> str:
    """hp-aware EPIG with Gauss-Hermite rules of several sizes, on the held-out seeds."""
    lines = [
        "# The quadrature rule's size",
        "",
        *provenance([run for _, run in rows]),
        "hp-aware EPIG with the probabilists' Gauss–Hermite rule of n nodes, on seeds 20–59 with "
        "the default settings: its final target RMSE and its mean over queries 1–15 (mean ± "
        "s.e.), the mean P(additive) after the last query, θ-averaged EPIG's target RMSE minus "
        "hp-aware EPIG's (mean ± s.e., and the numbers of seeds in which hp-aware's is lower / "
        "the same / higher), and the seconds per call of Lean in the run. The other rules do "
        "not use the rule.",
        "",
        "| nodes | final RMSE | mean RMSE over queries 1–15 | final P(additive) | θ-averaged "
        "minus hp-aware, final | θ-averaged minus hp-aware, mean | seconds per call of Lean |",
        "|---|---|---|---|---|---|---|",
    ]
    for n, run in rows:
        e = records(run, "hp_epig", "rmse")
        final, mean = paired(run, "epig_avg"), paired(run, "epig_avg", "mean")
        lines.append(
            f"| {n} | {pm(e[:, -1])} | {pm(e[:, 1:].mean(1))} "
            f"| {records(run, 'hp_epig', 'p_additive')[:, -1].mean():.2f} "
            f"| {pm(final, sign='+')} ({outcome(final)}) | {pm(mean, sign='+')} ({outcome(mean)}) "
            f"| {run['seconds']['lean'] / run['lean_calls']:.2f} |"
        )
    return "\n".join(lines) + "\n"


# The figures


def style(ax: Axes) -> None:
    """Recessive axes: hairline baseline and grid, secondary ink for the ticks."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(0.8)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=SECONDARY, labelsize=8, length=0)
    ax.xaxis.label.set_color(SECONDARY)
    ax.yaxis.label.set_color(SECONDARY)


def footnote(fig: Figure, run: Run, text: str) -> None:
    fig.text(0.01, 0.01, f"Made by `{COMMAND}` from results/runs/{run['file']}. {text}",
             color=SECONDARY, fontsize=6.5, ha="left", va="bottom")  # fmt: skip


def problem(ax: Axes, run: Run, annotate: bool) -> None:
    """f as grey contours, the affordable runs, the budget, the history's line and T."""
    s = run["settings"]
    budget, corner = s["budget"], s["corner"]
    g = torch.linspace(0, 1, 201, dtype=torch.float64)
    f = truth(torch.cartesian_prod(g, g), s["truth"]).reshape(201, 201).T.numpy()
    levels = np.arange(-2.5, 2.51, 0.5)
    ax.contour(g, g, f, levels=levels[levels != 0], colors=AXIS, linewidths=0.6,
               negative_linestyles="solid")  # fmt: skip
    ax.contour(g, g, f, levels=[0], colors=AXIS, linewidths=0.6, linestyles="--")
    pool = affordable(budget).numpy()
    ax.plot(pool[:, 0], pool[:, 1], ".", color=SECONDARY, markersize=1.5, zorder=1)
    ax.plot([budget - 1, 1], [1, budget - 1], color=SECONDARY, linewidth=0.8, linestyle=":")
    ax.plot([0, budget / 2], [0, budget / 2], color=INK, linewidth=3, alpha=0.25,
            solid_capstyle="butt")  # fmt: skip
    ax.add_patch(Rectangle((corner, corner), 1 - corner, 1 - corner, fill=False,
                           linestyle="--", linewidth=1.2, edgecolor=INK))  # fmt: skip
    ax.text((1 + corner) / 2, (1 + corner) / 2, "target T", ha="center", va="center",
            fontsize=7.5, color=INK)  # fmt: skip
    if annotate:
        for corners in ([(0, 0.2), (0, 0.5), (0.3, 0.5)], [(0.2, 0), (0.5, 0), (0.5, 0.3)]):
            ax.add_patch(Polygon(corners, facecolor=GRID, edgecolor=AXIS, hatch="////",
                                 linewidth=0.6, zorder=0))  # fmt: skip
        ax.text(0.02, 0.53, "probes", fontsize=7.5, color=INK)
        ax.text(0.55, 0.12, f"affordable runs\n$x_1 + x_2 \\leq {budget}$", fontsize=7.5,
                color=INK)  # fmt: skip
        ax.text(0.33, 0.21, "history, $x_1 = x_2$", fontsize=7.5, color=INK, rotation=45,
                ha="center", va="center", rotation_mode="anchor")  # fmt: skip
    ax.set(xlim=(-0.03, 1.03), ylim=(-0.03, 1.03), aspect="equal")
    ax.set_xlabel("$x_1$", fontsize=8)
    ax.set_ylabel("$x_2$", fontsize=8)


def queries_png(run: Run, path: Path) -> None:
    seeds = run["settings"]["seeds"]
    fig = Figure(figsize=(8.6, 9.0), dpi=200, facecolor=SURFACE)
    grid = fig.add_gridspec(2, 2, left=0.07, right=0.98, top=0.9, bottom=0.07, hspace=0.25,
                            wspace=0.15)  # fmt: skip
    panels = [None, "hp_epig", "epig_avg", "epig_map"]
    for i, m in enumerate(panels):
        ax = fig.add_subplot(grid[i // 2, i % 2])
        style(ax)
        ax.grid(False)
        problem(ax, run, annotate=m is None)
        if m is None:
            ax.set_title(f"The problem: f = {run['settings']['f']}", fontsize=9, color=INK,
                         loc="left")  # fmt: skip
            continue
        x = records(run, m, "x").reshape(-1, 2)  # every query of every seed
        points, counts = np.unique(np.round(x, 3), axis=0, return_counts=True)
        ax.scatter(points[:, 0], points[:, 1], s=8 + 160 * counts / seeds, color=COLOUR[m],
                   alpha=0.85, edgecolors=SURFACE, linewidths=0.6, zorder=3)  # fmt: skip
        share = probes(run, m).mean()
        ax.set_title(f"{LABEL[m]}: {share:.0%} of queries are probes", fontsize=9, color=INK,
                     loc="left")  # fmt: skip
    fig.text(0.07, 0.965, f"Where each EPIG rule queried, over {seeds} seeds", color=INK, fontsize=11,
             ha="left")  # fmt: skip
    fig.text(0.07, 0.94, "A dot's area grows with the number of seeds in which the rule queried "
             "that point. Grey lines: contours of f, 0 dashed.", color=SECONDARY, fontsize=8,
             ha="left")  # fmt: skip
    footnote(fig, run, "main.md and behaviour.md have the numbers.")
    fig.savefig(path, facecolor=SURFACE)


def dynamics_png(run: Run, path: Path) -> None:
    seeds, steps = run["settings"]["seeds"], run["settings"]["steps"]
    queries = np.arange(steps + 1)  # after the history alone (0), then after each query
    fig = Figure(figsize=(12.5, 4.2), dpi=200, facecolor=SURFACE)
    grid = fig.add_gridspec(1, 3, left=0.05, right=0.99, top=0.76, bottom=0.17, wspace=0.22)
    axes = [fig.add_subplot(grid[0, i]) for i in range(3)]
    short = {"hp_epig": "hp-aware", "epig_avg": "θ-averaged", "epig_map": "MAP θ",
             "random": "random"}  # fmt: skip
    for m in METHODS:
        for ax, key in zip(axes[:2], ("rmse", "p_additive"), strict=True):
            ys = records(run, m, key)
            mu, se = ys.mean(0), ys.std(0, ddof=1) / np.sqrt(seeds)
            ax.fill_between(queries, mu - se, mu + se, color=COLOUR[m], alpha=0.15, linewidth=0)
            ax.plot(queries, mu, color=COLOUR[m], linewidth=2, solid_capstyle="round")
            if key == "rmse":  # a direct label at the end of each line
                ax.text(queries[-1] + 0.3, mu[-1], short[m], fontsize=7.5, color=INK,
                        va="center")  # fmt: skip
        if probes(run, m).any():
            axes[2].plot(np.arange(1, steps + 1), probes(run, m).mean(0), "o-",
                         color=COLOUR[m], linewidth=1.5, markersize=4, markeredgecolor=SURFACE,
                         markeredgewidth=0.8)  # fmt: skip
    none = [LABEL[m] for m in METHODS if not probes(run, m).any()]
    if none:
        axes[2].text(0.98, 0.98, "No probes:\n" + "\n".join(none), transform=axes[2].transAxes,
                     fontsize=7.5, color=SECONDARY, ha="right", va="top")  # fmt: skip
    for ax in axes:
        style(ax)
    axes[0].set_xlim(-0.5, queries[-1] + 3.2)
    for ax in axes:
        ax.xaxis.set_major_locator(FixedLocator(range(0, steps + 1, 2)))
        ax.set_xlabel("queries (0: the history alone)", fontsize=8)
    axes[0].set_yscale("log")
    ticks = [0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7]
    axes[0].yaxis.set_major_locator(FixedLocator(ticks))
    axes[0].yaxis.set_minor_locator(NullLocator())
    axes[0].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axes[0].set_ylabel("target RMSE (log scale)", fontsize=8)
    axes[1].set_ylabel("P(additive | data)", fontsize=8)
    axes[1].set_ylim(-0.02, 1.02)
    axes[2].set_xlim(axes[1].get_xlim())
    axes[2].set_xlabel("query", fontsize=8)
    axes[2].set_ylabel("share of seeds whose query is a probe", fontsize=8)
    axes[2].set_ylim(bottom=-0.02)
    titles = ["Error on the target corner T", "Posterior on the structure (f is additive)",
              "Queries that are probes"]  # fmt: skip
    for ax, title in zip(axes, titles, strict=True):
        ax.set_title(title, fontsize=9, color=INK, loc="left")
    fig.text(0.05, 0.93, f"Query by query, mean ± 1 s.e. over {seeds} seeds", color=INK,
             fontsize=11, ha="left")  # fmt: skip
    keys = [Line2D([], [], color=COLOUR[m], linewidth=2, label=LABEL[m]) for m in METHODS]
    fig.legend(handles=keys, loc="upper left", bbox_to_anchor=(0.045, 0.905), ncols=4,
               frameon=False, fontsize=8, labelcolor=INK, handlelength=1.6,
               columnspacing=1.6)  # fmt: skip
    footnote(fig, run, "main.md has the numbers.")
    fig.savefig(path, facecolor=SURFACE)


# The rules of the blog figure, from the usual plug-in to hp-aware EPIG, with their names there.
SUMMARY = [
    ("epig_map", "EPIG"),
    ("epig_avg", "Averaged EPIG"),
    ("hp_epig", "Hyperparameter-aware EPIG"),
]
COSTLY, PROBE = "#f1f1f1", "#dedede"  # fills one and two steps off the surface


def summary_map(ax: Axes, run: Run, method: str, scale: float, labels: bool) -> None:
    """Where `method` queried, over all seeds (dot area grows with the count), on the problem:
    the costly region, T, the probe regions and the history's line."""
    s = run["settings"]
    budget, corner = s["budget"], s["corner"]
    ax.add_patch(Polygon([(budget, 0), (1.05, 0), (1.05, 1.05), (0, 1.05), (0, budget)],
                         facecolor=COSTLY, edgecolor="none", zorder=0))  # fmt: skip
    ax.plot([budget - 1.05, 1.05], [1.05, budget - 1.05], color=AXIS, linewidth=0.8, zorder=1)
    for corners in ([(0, 0.2), (0, 0.5), (0.3, 0.5)], [(0.2, 0), (0.5, 0), (0.5, 0.3)]):
        ax.add_patch(Polygon(corners, facecolor=PROBE, edgecolor="none", zorder=0))
    ax.add_patch(Rectangle((corner, corner), 1 - corner, 1 - corner, fill=False,
                           edgecolor=INK, linewidth=1.0, zorder=3))  # fmt: skip
    ax.plot([0, budget / 2], [0, budget / 2], color=SECONDARY, linewidth=3.2, alpha=0.55,
            solid_capstyle="round", zorder=2)  # fmt: skip
    if labels:
        for x, y, text, ink, halo, extra in [
            ((1 + corner) / 2, (1 + corner) / 2, "target\nregion", INK, COSTLY, {}),
            (0.86, 0.6, "too costly", SECONDARY, COSTLY, {}),
            (0.11, 0.41, "probes", INK, PROBE, {}),
            (0.39, 0.11, "probes", INK, PROBE, {}),
            (0.10, 0.20, "past experiments", SECONDARY, SURFACE,
             {"rotation": 45, "rotation_mode": "anchor"}),
        ]:  # fmt: skip
            ax.text(
                x,
                y,
                text,
                ha="center",
                va="center",
                fontsize=10,
                color=ink,
                zorder=6,
                linespacing=1.15,
                **extra,
                path_effects=[patheffects.withStroke(linewidth=3, foreground=halo)],
            )
    points, counts = np.unique(np.round(records(run, method, "x").reshape(-1, 2), 2), axis=0,
                               return_counts=True)  # fmt: skip
    ax.scatter(points[:, 0], points[:, 1], s=24 + scale * counts, color=COLOUR[method],
               edgecolor=SURFACE, linewidth=0.9, zorder=5, clip_on=False)  # fmt: skip
    ax.set(xlim=(-0.04, 1.04), ylim=(-0.04, 1.04), aspect="equal")
    ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
    ax.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
    ax.set_xlabel("Dose 1", labelpad=6)
    ax.set_ylabel("Dose 2", labelpad=6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def summary_curves(ax: Axes, run: Run, key: str) -> None:
    """`key` after the history alone (0) and after each query: mean ± s.e. over the seeds."""
    for method, _ in SUMMARY:
        values = records(run, method, key)  # [seeds, steps + 1]
        mean = values.mean(0)
        se = values.std(0, ddof=1) / np.sqrt(len(values))
        steps = np.arange(len(mean))
        ax.fill_between(steps, mean - se, mean + se, color=COLOUR[method], alpha=0.12,
                        linewidth=0, zorder=2)  # fmt: skip
        ax.plot(steps, mean, color=COLOUR[method], linewidth=2.2, solid_joinstyle="round",
                solid_capstyle="round", zorder=3)  # fmt: skip
    ax.set_xlim(0, len(mean) - 1)
    ax.set_xticks([0, 5, 10, 15])
    ax.set_xlabel("Number of experiments", labelpad=6)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)


def summary_png(run: Run, path: Path) -> None:
    """The blog's figure, as `path`.png and `path`.svg: no text beyond the title and labels."""
    rc = {"font.family": "sans-serif", "font.sans-serif": ["Noto Sans", "Helvetica", "Arial",
          "DejaVu Sans"], "font.size": 11, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
          "axes.labelcolor": SECONDARY, "xtick.color": SECONDARY, "ytick.color": SECONDARY,
          "xtick.major.size": 0, "ytick.major.size": 0, "xtick.major.pad": 6,
          "ytick.major.pad": 6, "svg.hashsalt": "summary"}  # fmt: skip
    with rc_context(rc):
        fig = Figure(figsize=(12.6, 10.2), dpi=200, facecolor=SURFACE)
        grid = fig.add_gridspec(2, 6, left=0.07, right=0.975, top=0.815, bottom=0.065,
                                hspace=0.45, wspace=0.9, height_ratios=[1.0, 0.92])  # fmt: skip
        for col, (method, name) in enumerate(SUMMARY):
            ax = fig.add_subplot(grid[0, 2 * col : 2 * col + 2])
            summary_map(ax, run, method, scale=8.0, labels=col == 0)
            ax.set_title(name, loc="left", fontsize=11.5, color=INK, pad=8)
        panels = [
            ("p_additive", "Probability that the effects add", 1.0, [0, 0.25, 0.5, 0.75, 1]),
            ("rmse", "Prediction error in the target region", 0.7, [0, 0.2, 0.4, 0.6]),
        ]
        for col, (key, title, top, ticks) in enumerate(panels):
            ax = fig.add_subplot(grid[1, 3 * col : 3 * col + 3])
            summary_curves(ax, run, key)
            ax.set_ylim(0, top)
            ax.set_yticks(ticks, [f"{t:g}" for t in ticks])
            ax.set_title(title, loc="left", fontsize=12, color=INK, pad=10)
        fig.text(0.07, 0.965, "Testing the assumption pays off", fontsize=17, color=INK,
                 ha="left", va="center")  # fmt: skip
        keys = [Line2D([], [], color=COLOUR[m], linewidth=2.2) for m, _ in SUMMARY]
        fig.legend(keys, [name for _, name in SUMMARY], loc="center left",
                   bbox_to_anchor=(0.065, 0.926), ncols=3, frameon=False, fontsize=11,
                   labelcolor=SECONDARY, handlelength=1.6, columnspacing=2.0)  # fmt: skip
        fig.text(0.07, 0.866, "Where each method runs its experiments", fontsize=12, color=INK,
                 ha="left", va="center")  # fmt: skip
        fig.savefig(path.with_suffix(".png"), facecolor=SURFACE)
        fig.savefig(path.with_suffix(".svg"), facecolor=SURFACE, metadata={"Date": None})


def main() -> None:
    runs = load_runs()
    if not runs:
        raise SystemExit(f"no runs in {RUNS}: make some with `uv run experiment.py`")
    written = []
    experiment = find(runs, 20, 40)
    if experiment is not None:
        (RESULTS / "main.md").write_text(main_md(experiment))
        (RESULTS / "behaviour.md").write_text(behaviour_md(experiment))
        (RESULTS / "seed24.md").write_text(seed_md(experiment, WALKTHROUGH))
        queries_png(experiment, RESULTS / "queries.png")
        dynamics_png(experiment, RESULTS / "dynamics.png")
        summary_png(experiment, RESULTS / "summary")
        written += ["main.md", "behaviour.md", "seed24.md", "queries.png", "dynamics.png",
                    "summary.png", "summary.svg"]  # fmt: skip
    control = find(runs, 20, 40, truth="interaction")
    if control is not None:
        (RESULTS / "control.md").write_text(control_md(control))
        written.append("control.md")
    rows = [(label, run) for label, changes in SENSITIVITY if (run := find(runs, 0, 20, **changes))]
    if rows:
        (RESULTS / "sensitivity.md").write_text(sensitivity_md(rows))
        written.append(f"sensitivity.md ({len(rows)} of {len(SENSITIVITY)} rows)")
    sizes = [(n, run) for n in RULE_SIZES if (run := find(runs, 20, 40, nodes=n))]
    if len(sizes) > 1:
        (RESULTS / "nodes.md").write_text(nodes_md(sizes))
        written.append(f"nodes.md ({len(sizes)} of {len(RULE_SIZES)} rules)")
    print(f"Wrote {', '.join(written)} into {RESULTS}")


if __name__ == "__main__":
    main()
