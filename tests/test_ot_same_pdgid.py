"""The OT coupling pairs base and data slots within one species only.

The cost itself does not see the species. Unrestricted, the assignment hands a slot's base sample to a slot of
another species, and systematically so, since the leading particle claims the most compatible sample. The
(species, base sample) pairs that training then never shows are the rule at generation, where there is no
assignment, and the field is close to the identity on them: the per-species energy spectra collapse towards the
species-blind base. Cross-species pairs are therefore blocked in the cost, like the pairs of a particle with padding.
"""

from __future__ import annotations

import itertools

import pytest
import torch

from legofmt.base import ot_coupling
from legofmt.data.struct import DataStruct
from legofmt.main.modules import LEGOLtng
from test_helpers import _fake_batch, _tiny_config


def _batch() -> DataStruct:
    """Returns ``_fake_batch`` with 4 outgoing slots of pdgids [22, 22, 211, 211] and a generated E_dep token."""
    ds = _fake_batch(B=3, L=7, edep_generated=True)
    ds.f.full[:, 3:, 7] = torch.tensor([22.0, 22.0, 211.0, 211.0])
    return ds


class _BruteLap:
    """An exact CPU stand-in for torch_linear_assignment's ``batch_linear_assignment`` that records the cost."""

    def __init__(self) -> None:
        self.cost = None

    def __call__(self, cost: torch.Tensor) -> torch.Tensor:
        self.cost = cost.detach().clone()
        B, n, _ = cost.shape
        out = torch.empty(B, n, dtype=torch.long)
        for b in range(B):
            perms = list(itertools.permutations(range(n)))
            totals = [sum(cost[b, i, p[i]].item() for i in range(n)) for p in perms]
            out[b] = torch.tensor(perms[int(torch.tensor(totals).argmin())])
        return out


def _run(monkeypatch) -> tuple[_BruteLap, torch.Tensor]:
    lap = _BruteLap()
    monkeypatch.setattr(ot_coupling, "batch_linear_assignment", lap)
    model = LEGOLtng(_tiny_config({"max_seq_l": 7}, ot_coupling=True))
    model.on_fit_start()
    model.train()
    torch.manual_seed(0)
    model.gen_base_wrapper(_batch())
    return lap, _batch().f.out_p[..., -1]


def test_cost_blocks_cross_species_pairs(monkeypatch) -> None:
    lap, pid = _run(monkeypatch)
    cross = pid.unsqueeze(-1) != pid.unsqueeze(-2)
    assert lap.cost is not None, "OT branch never ran"
    assert (lap.cost[cross] >= 1e5).all(), "cross-species pair not blocked"
    assert (lap.cost[~cross] < 1e5).all(), "within-species pair wrongly blocked"


def test_assignment_stays_within_species(monkeypatch) -> None:
    lap, pid = _run(monkeypatch)
    picked = torch.take_along_dim(pid, lap(lap.cost), dim=1)
    assert torch.equal(picked, pid), f"assignment crossed species:\n{pid}\n{picked}"


def test_ot_coupling_true_means_exact() -> None:
    assert LEGOLtng(_tiny_config({"max_seq_l": 7}, ot_coupling=True)).rc.ot_coupling == "exact"
    assert LEGOLtng(_tiny_config({"max_seq_l": 7}, ot_coupling="sinkhorn")).rc.ot_coupling == "sinkhorn"
    assert not LEGOLtng(_tiny_config({"max_seq_l": 7}, ot_coupling=False)).rc.ot_coupling


def test_ot_coupling_rejects_unknown_methods() -> None:
    with pytest.raises(ValueError, match="ot_coupling"):
        LEGOLtng(_tiny_config({"max_seq_l": 7}, ot_coupling="hungarian"))


def test_exact_ahead_is_not_implemented_yet() -> None:
    with pytest.raises(NotImplementedError, match="exact_ahead"):
        LEGOLtng(_tiny_config({"max_seq_l": 7}, ot_coupling="exact_ahead"))


def _blocked_cost(B: int, groups: tuple[int, ...]) -> torch.Tensor:
    """Costs (B, n, n) as ot_couple builds them: squared distances of random 7-d points, slots of different groups
    (species, or padding as the last group) blocked by the 1e6; the identity pairs every slot within its group."""
    torch.manual_seed(0)
    g = torch.repeat_interleave(torch.arange(len(groups)), torch.tensor(groups))
    data, base = torch.rand(B, len(g), 7), torch.rand(B, len(g), 7)
    return torch.cdist(data, base) ** 2 + ot_coupling._BLOCKED * (g[:, None] != g[None, :])


def test_sinkhorn_below_its_threshold_is_the_exact_solver() -> None:
    cost = _blocked_cost(3, (24, 10, 6))
    assert torch.equal(ot_coupling._solve(cost, "sinkhorn"), ot_coupling._solve(cost, "exact"))


def test_sinkhorn_rounds_to_a_near_optimal_permutation_within_species() -> None:
    cost = _blocked_cost(2, (380, 120, 20))                       # n = 520 >= _SINKHORN_N: the Sinkhorn path
    got, ref = ot_coupling._solve(cost, "sinkhorn"), ot_coupling._assign(cost)
    total = lambda a: torch.take_along_dim(cost, a.unsqueeze(-1), dim=-1).sum((1, 2))
    identity = torch.arange(cost.shape[1]).expand(cost.shape[0], -1)
    assert all(torch.equal(row.sort().values, torch.arange(cost.shape[1])) for row in got), "not a permutation"
    assert total(got).max() < ot_coupling._BLOCKED, "a blocked pair was assigned"
    gap = (total(got) - total(ref)) / (total(identity) - total(ref))
    assert (gap < 0.02).all(), gap


def test_rounding_never_takes_a_blocked_pair() -> None:
    """A plan whose best entry for row 0 and column 2 is a blocked pair (another species) still rounds within species."""
    cost = _blocked_cost(1, (2, 2))
    logp = torch.zeros(1, 4, 4)
    logp[0, 0, 2] = 5.0                                           # rows 0-1 / columns 0-1 one species, 2-3 the other
    cols = ot_coupling._round_plan(logp, cost)
    assert torch.take_along_dim(cost, cols.unsqueeze(-1), dim=-1).max() < ot_coupling._BLOCKED, cols


def test_cpu_threads_solve_each_assignment_exactly() -> None:
    """The CPU path of large assignments (SciPy over threads) returns permutations as cheap as the reference solver's."""
    torch.manual_seed(0)
    cost = torch.rand(5, 40, 40)
    got, ref = ot_coupling._assign_cpu(cost), ot_coupling.batch_linear_assignment(cost).long()
    total = lambda a: torch.take_along_dim(cost, a.unsqueeze(-1), dim=-1).sum((1, 2))
    assert all(torch.equal(row.sort().values, torch.arange(40)) for row in got), "not a permutation"
    assert torch.allclose(total(got), total(ref)), (total(got), total(ref))
