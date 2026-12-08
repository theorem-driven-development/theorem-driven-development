"""A torch twin of `hpEpig` in `algorithm/Methods.lean`, for `tests/test_reference.py` only.

Like Methods.lean, it standardises the rule and gives no weight to hypotheses of weight 0.
Methods.lean is the source of truth: where the two differ, this file is wrong.
"""

import math

import torch
from torch import Tensor


def standardise(nodes: Tensor, weights: Tensor) -> tuple[Tensor, Tensor]:
    """`Rule.standardise`: weights that sum to 1, and nodes of mean 0 and variance 1 under them."""
    weights = weights / weights.sum()
    mean = (weights * nodes).sum()
    sd = (weights * (nodes - mean) ** 2).sum().sqrt()
    return (nodes - mean) / sd, weights


def log_normal(x: Tensor, m: Tensor, v: Tensor) -> Tensor:
    return -0.5 * ((x - m) ** 2 / v + v.log() + math.log(2 * math.pi))


def logmix(log_w: Tensor, lp: Tensor) -> Tensor:
    """log Σ_θ w θ exp(lp[θ]) over the leading axis. A weight of 0 has log_w = -inf: no term."""
    return torch.logsumexp(log_w.reshape(-1, *[1] * (lp.dim() - 1)) + lp, 0)


def reference_hp_epig(
    w: Tensor,
    m: Tensor,
    v: Tensor,
    ms: Tensor,
    vs: Tensor,
    c: Tensor,
    nodes: Tensor,
    weights: Tensor,
) -> Tensor:
    """`hpEpig` of every candidate, [P]. The shapes are those of `experiment.Predictive`: m and v
    [K, P, 1], ms and vs [K, 1, N], c [K, P, N]; nodes and weights [R]."""
    nodes, weights = standardise(nodes, weights)
    w = w / w.sum()
    log_w = w.log()
    slope = c / v  # p(y* | y, θ) = N(ms + slope (y - m), vc)
    vc = vs - c * slope
    z1, z2 = (t.reshape(-1, 1, 1) for t in torch.meshgrid(nodes, nodes, indexing="ij"))
    gw = torch.outer(weights, weights).reshape(-1, 1, 1)  # [R², 1, 1]
    out = c.new_zeros(c.shape[1:])  # [P, N]
    for k in torch.nonzero(w > 0).flatten().tolist():
        yy = m[k] + v[k].sqrt() * z1  # [R², P, 1]: nodes from θ = k
        ys = ms[k] + slope[k] * (yy - m[k]) + vc[k].sqrt() * z2  # [R², P, N]
        lp_y = log_normal(yy, m[:, None], v[:, None])  # [K, R², P, 1]: under every θ
        lp_yys = lp_y + log_normal(
            ys, ms[:, None] + slope[:, None] * (yy - m[:, None]), vc[:, None]
        )
        lp_ys = log_normal(ys, ms[:, None], vs[:, None])  # [K, R², P, N]
        mi = logmix(log_w, lp_yys) - logmix(log_w, lp_y) - logmix(log_w, lp_ys)
        out += w[k] * (gw * mi).sum(0)
    return out.mean(-1)
