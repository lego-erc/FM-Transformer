"""``odeint_conf.compile_buckets``: every group of a solve is filled up to one of a
few batch sizes, so a compiled field only ever sees that many shapes.

A composition chain hands the flow a different number of events every round.
Without the sizes inductor recompiles every round, until dynamo's cache limit
drops the field to eager (~135 s per leg for ~5 s of generation).
"""

from __future__ import annotations

import pytest
import torch

from legofmt.cfm.bucketing import group_events, merge_groups
from legofmt.cfm.state import State
from legofmt.main.modules import LEGOLtng
from test_helpers import _fake_batch, _tiny_config

L, CPU = 3, torch.device("cpu")


def _solved(n: int, solve, split_size=None, sizes=None) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    """Solves ``n`` events of ``L`` tokens in groups; returns their start, their end and each group's batch size."""
    x      = torch.randn(n, L, 2)
    groups = group_events(torch.full((n,), L), L, CPU, split_size=split_size, batch_sizes=sizes)
    solved = [State(solve(x[g.events]), torch.zeros(len(g.events), 0)) for g in groups]
    return x, merge_groups(solved, groups, L).x, [len(g.events) for g in groups]


@pytest.mark.parametrize("n, split_size, sizes, shapes", [
    (5, None, None, [5]),          # no sizes: the group as it is
    (5, None, [8, 16], [8]),       # a partial group is filled up to the smallest fitting size
    (8, None, [8, 16], [8]),       # an exact size is not filled up
    (20, 16, [8, 16], [16, 8]),    # split, then filled up: exactly the given sizes
    (20, 16, [8], [16, 8]),        # a group larger than every size is left alone
], ids=["no_sizes", "partial_filled", "exact_not_filled", "split_then_filled", "larger_than_sizes"])
def test_groups_run_at_their_size_and_come_back_without_the_copies(n, split_size, sizes, shapes) -> None:
    x, out, seen = _solved(n, lambda x: x * 2, split_size, sizes)
    assert seen == shapes
    assert torch.equal(out, x * 2)


def test_a_group_is_filled_up_with_its_own_events() -> None:
    """The copies are valid events, not zeros."""
    (group,) = group_events(torch.full((3,), L), L, CPU, batch_sizes=[8])
    assert group.events.tolist() == [0, 1, 2, 0, 1, 2, 0, 1] and group.n_real == 3


def test_states_over_time_are_cut_on_the_batch_axis() -> None:
    """With every grid point the solutions are (T, B, L, C): the copies go from the batch axis."""
    n, x   = 5, torch.randn(5, L, 2)
    groups = group_events(torch.full((n,), L), L, CPU, batch_sizes=[8])
    solved = [State(torch.stack([x[g.events], x[g.events] * 2]), torch.zeros(2, len(g.events), 0)) for g in groups]
    out    = merge_groups(solved, groups, L)
    assert out.x.shape == (2, n, L, 2) and out.z.shape == (2, n, 0)
    assert torch.equal(out.x[1], x * 2)


@pytest.mark.parametrize("buckets", [None, "auto", [8]])
def test_the_groups_are_on_the_cpu_under_another_default_device(buckets) -> None:
    """A caller may set a default device (``torch.set_default_device``); the lengths, and what indexes them, stay on
    the CPU."""
    n = torch.tensor([3, 9, 5, 12, 4])
    with torch.device("meta"):
        groups = group_events(n, 16, CPU, buckets, split_size=2, batch_sizes=[4])
    assert torch.cat([g.events[:g.n_real] for g in groups]).sort().values.tolist() == [0, 1, 2, 3, 4]


def test_forward_reads_compile_buckets_from_odeint_conf() -> None:
    model, seen = LEGOLtng(_tiny_config()), set()
    model.rc.odeint_conf.update(method="euler", step_size=0.5, compile_buckets=[8])
    model.model.register_forward_pre_hook(lambda mod, args: seen.add(len(args[0])))
    out = model(_fake_batch(B=5))
    assert seen == {8} and len(out[0]) == 5
