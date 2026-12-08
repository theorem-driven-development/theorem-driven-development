"""Lean's scores (`hpEpig` of Methods.lean, through `experiment.LeanHpEpig`) against a torch twin
(`support/reference_hp_epig.py`), on posteriors of the experiment, some with weights far below
1e-8. The proof cannot see the floating-point run or the layout of the arrays; this test can."""

import pytest
import torch
from torch import Tensor

from demos.active_learning.experiment import (
    ACQUISITION,
    BUDGET,
    NODES,
    PRIOR_ADDITIVE,
    Predictive,
    draw,
    gauss_hermite,
    log_prior,
    pair_predictive,
    posterior,
)
from demos.active_learning.support.reference_hp_epig import reference_hp_epig


def random_posterior(seed: int, extra: int) -> tuple[Tensor, Predictive]:
    """A seed's history plus `extra` random affordable runs: the posterior weights [K], and the
    predictive of every remaining pool point and target."""
    x, y, pool, y_pool = draw(seed, "additive", BUDGET, 0.0)
    order = torch.randperm(len(pool), generator=torch.Generator().manual_seed(seed))
    chosen, rest = order[:extra], order[extra:].sort().values
    x, y = torch.cat([x, pool[chosen]]), torch.cat([y, y_pool[chosen]])
    w = posterior(x, y, log_prior(PRIOR_ADDITIVE))
    return w, pair_predictive(x, y, pool[rest], ACQUISITION)


@pytest.mark.parametrize(("seed", "extra"), [(0, 0), (1, 3), (2, 8), (5, 25)])
def test_same_as_reference(lean, seed: int, extra: int) -> None:
    """Scores from 4e-5 to 0.3 nats agree to 1e-12 of the score, on every fifth candidate."""
    w, s = random_posterior(seed, extra)
    s = Predictive(*(t[:, ::5] if t.shape[1] > 1 else t for t in s))
    nodes, weights = (torch.tensor(x) for x in gauss_hermite(NODES))
    reference = reference_hp_epig(w, *s, nodes, weights)
    torch.testing.assert_close(lean.scores(w, s), reference, rtol=1e-12, atol=1e-15)


def test_refuses_swapped_arrays(lean) -> None:
    """Candidates' and targets' arrays, swapped, have the right size but another meaning."""
    w, s = random_posterior(0, 0)
    s = Predictive(*(t[:, :36] if t.shape[1] > 1 else t for t in s))  # the first 36 candidates
    with pytest.raises(ValueError, match="the shapes must be"):
        lean.scores(w, s._replace(m=s.ms, v=s.vs, ms=s.m, vs=s.v))
    assert len(lean.scores(w, s)) == 36
