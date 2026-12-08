"""EPIG with the hyperparameters θ averaged over or plugged in, in closed form: the baselines that
hyperparameter-aware EPIG (in Lean) is compared with.

Under one θ, the labels (y, y*) of a candidate and a target are bivariate Gaussian with
correlation ρ, so I(y; y* | θ) = -½ log(1 - ρ²), and EPIG under θ is its mean over the targets.
"""

import torch
from torch import Tensor


def epig_per_theta(v: Tensor, vs: Tensor, c: Tensor) -> Tensor:
    """EPIG under each θ of every candidate, [K, P], from the variances v [K, P, 1] and
    vs [K, 1, N] and the covariances c [K, P, N]. ρ² is capped at the largest float below 1, so
    that a pair of labels that are (nearly) the same gives a large finite score."""
    rho2 = c**2 / (v * vs)  # [K, P, N]
    return (-0.5 * torch.log1p(-rho2.clamp_max(1 - torch.finfo(rho2.dtype).eps / 2))).mean(-1)


def epig_averaged(w: Tensor, e_theta: Tensor) -> Tensor:
    """θ-averaged EPIG, Σ_θ w θ · EPIG_θ, [P], from the posterior weights w [K] and EPIG under
    each θ, [K, P]. It ignores what a label says about θ."""
    return (w[:, None] * e_theta).sum(0)


def epig_map(w: Tensor, e_theta: Tensor) -> Tensor:
    """EPIG under the most probable θ, [P]: the usual plug-in."""
    return e_theta[w.argmax()]
