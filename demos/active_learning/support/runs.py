"""Saving a run of experiment.py and summarising it, and the statistics that the summary and
`support/report.py` share."""

import json
import re
from pathlib import Path
from typing import Any

import numpy as np


def mean_se(xs: np.ndarray) -> tuple[float, float]:
    """The mean of the numbers xs and its standard error, sd / √n with the sample sd."""
    return float(xs.mean()), float(xs.std(ddof=1) / np.sqrt(len(xs)))


def outcome(d: np.ndarray) -> str:
    """For paired differences d, another rule's error minus hp-aware EPIG's, seed by seed: the
    number of seeds in which hp-aware EPIG's error is lower, the same, and higher."""
    return f"{int((d > 0).sum())} / {int((d == 0).sum())} / {int((d < 0).sum())}"


def write(run: dict[str, Any], path: Path) -> None:
    """`run` as JSON, with each list of numbers or words, and each list of such lists (the
    queried points), on one line."""
    text = json.dumps(run, indent=1, ensure_ascii=False)
    for inside in (r"[-+\w.,\"\s]", r"[-+\w.,\"\s\[\]]"):
        text = re.sub(rf"\[\s+({inside}+?)\s+\]", lambda m: f"[{' '.join(m[1].split())}]", text)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n")


def summary(run: dict[str, Any]) -> str:
    """The target RMSE of each rule after some of the queries, and how hp_epig compares with each
    other rule, seed by seed."""
    s, r = run["settings"], run["methods"]
    methods = list(r)
    rmse = {m: np.array([x["rmse"] for x in r[m]]) for m in methods}
    seeds = len(r["hp_epig"])
    marks = [k for k in (0, 3, 6, 9, 12, 15, 20, 30) if k <= s["steps"]]
    lines = [
        f"truth {s['truth']}, seeds {s['first_seed']}-{s['first_seed'] + seeds - 1}, "
        f"prior P(additive) {s['prior_add']}, jitter {s['jitter']}, budget {s['budget']}, "
        f"{s['nodes']} nodes; proved: {run['proved']}; {run['seconds']['total']:.0f} s",
        f"target RMSE, mean ± s.e. over {seeds} seeds, after k queries:",
        f"{'k':>9}" + "".join(f"{k:>14}" for k in marks) + f"{'mean 1-' + str(s['steps']):>14}"
        f"{'P(add) end':>12}",
    ]
    for m in methods:
        cells = [mean_se(rmse[m][:, k]) for k in marks] + [mean_se(rmse[m][:, 1:].mean(1))]
        p_end = np.mean([x["p_additive"][-1] for x in r[m]])
        lines.append(
            f"{m:>9}" + "".join(f"{mu:8.3f}±{se:.3f}" for mu, se in cells) + f"{p_end:12.2f}"
        )
    lines.append(
        "other rule minus hp_epig (positive: hp_epig better), seeds where hp_epig is lower / "
        "the same / higher:"
    )
    for m in methods[1:]:
        mean_gap = rmse[m][:, 1:].mean(1) - rmse["hp_epig"][:, 1:].mean(1)
        final_gap = rmse[m][:, -1] - rmse["hp_epig"][:, -1]
        (mu1, se1), (mu2, se2) = mean_se(mean_gap), mean_se(final_gap)
        lines.append(
            f"{m:>9}  mean RMSE {mu1:+.3f}±{se1:.3f} ({outcome(mean_gap)})   "
            f"final RMSE {mu2:+.3f}±{se2:.3f} ({outcome(final_gap)})"
        )
    return "\n".join(lines)
