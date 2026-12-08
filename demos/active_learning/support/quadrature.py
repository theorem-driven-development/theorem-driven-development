"""How close Lean's score is to the mutual information it estimates, which `Spec.lean` does not
cover, along hp-aware EPIG's own runs.

It replays the saved queries of hp-aware EPIG in `results/runs/additive-seeds20-59.json` (the
experiment, with its default rule) on seeds 20-29, and at every step scores the whole pool with
Lean's hp-aware EPIG with the probabilists' Gauss-Hermite rule of 10, 20 and 40 nodes. Taking 40
nodes as the reference, it reports the relative error at the point the run chose, how often the
best candidate differs, and the relative error over the pool; and, at the chosen points with the
largest errors, a Monte Carlo estimate of the mixture's mutual information, to check the
reference. It writes `results/quadrature.md`.

Run it from the demo folder: `uv run python -m support.quadrature`.
"""

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from experiment import (
    ACQUISITION,
    LeanHpEpig,
    Predictive,
    draw,
    gauss_hermite,
    kind,
    log_prior,
    pair_predictive,
    posterior,
)
from torch import Tensor

DEMO = Path(__file__).resolve().parents[1]
RUN = DEMO / "results" / "runs" / "additive-seeds20-59.json"
SCANNED = range(20, 30)  # the seeds replayed
NODES = (10, 20, 40)  # the last is the reference
CHECKED = 6  # Monte Carlo checks, at the chosen points where 10 nodes are furthest from 40
SAMPLES = 100_000


def log_normal(x: Tensor, m: Tensor, v: Tensor) -> Tensor:
    return -0.5 * ((x - m) ** 2 / v + v.log() + math.log(2 * math.pi))


def monte_carlo(
    w: Tensor, s: Predictive, p: int, samples: int, gen: torch.Generator
) -> tuple[float, float]:
    """The Monte Carlo estimate of candidate p's mean over the targets of I(y; y*_n) under the
    mixture, and its standard error: θ drawn with the weights w, y from θ's Gaussian, and each
    y*_n from θ's Gaussian given y, in chunks of 20000 draws."""
    m, v, ms, vs, c = s.m[:, p, 0], s.v[:, p, 0], s.ms[:, 0], s.vs[:, 0], s.c[:, p]
    slope = c / v[:, None]  # [K, N]
    vc = vs - c * slope
    log_w = w.log()[:, None, None]
    per_sample = []  # the mean over the targets of each draw's pointwise mutual information
    for n in (min(20_000, samples - i) for i in range(0, samples, 20_000)):
        theta = torch.multinomial(w, n, replacement=True, generator=gen)  # [S]
        y = m[theta] + v[theta].sqrt() * torch.randn(n, generator=gen, dtype=w.dtype)
        noise = torch.randn(n, ms.shape[1], generator=gen, dtype=w.dtype)
        ys = ms[theta] + slope[theta] * (y - m[theta])[:, None] + vc[theta].sqrt() * noise
        y_ = y[None, :, None]
        lp_y = log_normal(y_, m[:, None, None], v[:, None, None])  # [K, S, 1]: under every θ
        lp_joint = lp_y + log_normal(ys, ms[:, None] + slope[:, None] * (y_ - m[:, None, None]),
                                     vc[:, None])  # fmt: skip
        lp_ys = log_normal(ys, ms[:, None], vs[:, None])  # [K, S, N]
        pmi = ((log_w + lp_joint).logsumexp(0) - (log_w + lp_y).logsumexp(0)
               - (log_w + lp_ys).logsumexp(0))  # fmt: skip
        per_sample.append(pmi.mean(1))
    draws = torch.cat(per_sample)
    return draws.mean().item(), (draws.std() / math.sqrt(samples)).item()


def replay(record: dict[str, Any], settings: dict[str, Any], k: int) -> tuple[Any, ...]:
    """The state of a saved run before its query k + 1: the posterior weights, the predictive
    of the remaining pool, the pool, the index in it of the query made, and whether all the data
    lie on x1 = x2 (so that a point and its mirror image tie exactly over the reals)."""
    x, y, pool, y_pool = draw(record["seed"], settings["truth"], settings["budget"],
                              settings["jitter"])  # fmt: skip
    for q in record["x"][: k + 1]:
        i = int(((pool - torch.tensor(q, dtype=pool.dtype)).abs().sum(1) < 1e-9).nonzero())
        if len(x) == settings["history"] + k:  # the query k + 1 itself: the state is before it
            break
        x, y = torch.cat([x, pool[i : i + 1]]), torch.cat([y, y_pool[i : i + 1]])
        keep = torch.arange(len(pool)) != i
        pool, y_pool = pool[keep], y_pool[keep]
    on_line = bool((x[:, 0] == x[:, 1]).all())
    w = posterior(x, y, log_prior(settings["prior_add"]))
    return w, pair_predictive(x, y, pool, ACQUISITION), pool, i, on_line


def main() -> None:
    start = time.perf_counter()
    torch.set_num_threads(1)  # as experiment.py does: the GP is small, and Lean uses the cores
    run = json.loads(RUN.read_text())
    settings, records = run["settings"], run["methods"]["hp_epig"]
    used = NODES.index(settings["nodes"])  # the rule with which the run chose its queries
    sessions = [LeanHpEpig(len(ACQUISITION), *gauss_hermite(n)) for n in NODES]
    rows = []  # one per step: seed, query, chosen point, P(additive), on_line, and per rule:
    try:  # its score at the chosen point, its best candidate, and the pool's relative errors
        for record in (r for r in records if r["seed"] in SCANNED):
            for k in range(len(record["x"])):
                w, s, pool, i, on_line = replay(record, settings, k)
                scores = [lean.scores(w, s) for lean in sessions]
                if int(scores[used].argmax()) != i:
                    raise RuntimeError(f"seed {record['seed']}, query {k + 1}: not the saved one")
                ref = scores[-1]
                rows.append({
                    "seed": record["seed"], "query": k + 1, "point": pool[i].tolist(),
                    "kind": kind(pool[i : i + 1])[0], "p_additive": w[:3].sum().item(),
                    "on_line": on_line, "chosen": [sc[i].item() for sc in scores],
                    "best": [pool[int(sc.argmax())].tolist() for sc in scores],
                    "pool": ((scores[0] - ref) / ref).abs().max().item(),
                    "contenders": ((scores[0] - ref) / ref).abs()[ref >= ref.max() / 2].max().item(),
                })  # fmt: skip
        proved = sessions[0].proved
    finally:
        for lean in sessions:
            lean.close()
    chosen = np.array([r["chosen"] for r in rows])  # [steps, rules]
    error = (chosen[:, :-1] - chosen[:, -1:]) / chosen[:, -1:]  # relative to 40 nodes
    lines = [
        "# The quadrature along hp-aware EPIG's runs",
        "",
        f"Written by `uv run python -m support.quadrature` in {{seconds}} s, from "
        f"`results/runs/{RUN.name}` (`{run['command']}`, at commit {run['commit'][:12]}). The "
        f"proof {'checked' if proved else 'did NOT check'}.",
        "",
        f"hp-aware EPIG's saved runs on seeds {SCANNED.start}–{SCANNED.stop - 1}, replayed: "
        f"{len(rows)} steps. At each, Lean scores the whole pool with the probabilists' "
        f"Gauss–Hermite rule of {', '.join(map(str, NODES))} nodes; the run chose the best "
        f"candidate with {NODES[used]} nodes. The relative error is (score − score with "
        f"{NODES[-1]} nodes) / score with {NODES[-1]} nodes. A best candidate that is the "
        "mirror image of the chosen point, while all the data lie on x1 = x2, is an exact tie "
        "over the reals, which rounding decides.",
        "",
        "| nodes | size of the relative error at the chosen point: median, 90th percentile, "
        f"largest | mean relative error | steps whose best candidate differs from {NODES[-1]} "
        "nodes' | of which a mirror image at an exact tie |",
        "|---|---|---|---|---|",
    ]
    for j, n in enumerate(NODES[:-1]):
        size = np.abs(error[:, j])
        differ = [r for r in rows if r["best"][j] != r["best"][-1]]
        mirror = [r for r in differ if r["on_line"] and r["best"][j] == r["best"][-1][::-1]]
        lines.append(
            f"| {n} | {np.median(size):.1%}, {np.percentile(size, 90):.1%}, {size.max():.1%} "
            f"| {error[:, j].mean():+.1%} | {len(differ)} of {len(rows)} | {len(mirror)} |"
        )
    pool_max = max(rows, key=lambda r: r["pool"])
    lines += [
        "",
        f"Over the whole pool, {NODES[0]} nodes are at most {pool_max['pool']:.0%} from "
        f"{NODES[-1]} (seed {pool_max['seed']}, query {pool_max['query']}), on candidates of "
        "small score; among the candidates that score at least half the best with "
        f"{NODES[-1]} nodes, at most {max(r['contenders'] for r in rows):.0%}.",
        "",
        f"The {CHECKED} chosen points where {NODES[0]} nodes are furthest from {NODES[-1]}, with "
        f"a Monte Carlo estimate of the mixture's mutual information ({SAMPLES} draws, ± one "
        "standard error), in nats:",
        "",
        "| seed | query | point | kind | P(additive) | "
        + " | ".join(f"{n} nodes" for n in NODES)
        + f" | best with {NODES[-1]} nodes | Monte Carlo |",
        "|---" * (len(NODES) + 7) + "|",
    ]
    gen = torch.Generator().manual_seed(0)
    record_of = {r["seed"]: r for r in records}
    for j in np.argsort(-np.abs(error[:, 0]))[:CHECKED]:
        r = rows[j]
        w, s, _, i, _ = replay(record_of[r["seed"]], settings, r["query"] - 1)
        mc, se = monte_carlo(w, s, i, SAMPLES, gen)
        cells = " | ".join(f"{v:.4f}" for v in r["chosen"])
        x1, x2 = r["point"]
        b1, b2 = r["best"][-1]
        lines.append(
            f"| {r['seed']} | {r['query']} | ({x1:.2f}, {x2:.2f}) | {r['kind']} "
            f"| {r['p_additive']:.2f} | {cells} | ({b1:.2f}, {b2:.2f}) | {mc:.4f} ± {se:.4f} |"
        )
    text = "\n".join(lines).replace("{seconds}", f"{time.perf_counter() - start:.0f}")
    (DEMO / "results" / "quadrature.md").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
