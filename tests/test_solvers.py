"""The hand-unrolled solvers move only the generated tokens (``mask == 1``) and stay on the manifold.

Conditioning tokens must come back bit-identical to ``x_init`` and padding must hold the incoming token's values.
The sphere factors must keep unit norm: through flow_matching's Euclidean ``ODESolver``, ``rk4`` lets them drift off
the sphere.
"""

from __future__ import annotations

import pytest
import torch

from legofmt.data.struct import EDEP_TOKEN
from legofmt.main.modules import LEGOLtng
from test_helpers import _fake_batch, _tiny_config


@pytest.mark.parametrize("method", ["euler", "midpoint", "rk4"])
def test_solver_keeps_conditioning_tokens_and_the_manifold(method: str) -> None:
    torch.manual_seed(0)
    m = LEGOLtng(_tiny_config())
    with torch.no_grad():  # a fast field, so drift off the sphere would be visible
        m.model.vf.cond_w_pdgids[:, 1].mul_(50.0)
    ds = _fake_batch(B=8)
    ds.am.full[1, -1] = False; ds.m.full[1, -1] = 0  # one padding slot, masked like real padding
    x0 = m.gen_base_wrapper(ds)
    out = m.solve(ds, x_init=x0, method=method, step_size=0.25)

    gen = (ds.m.full == 1) & ds.am.full
    assert torch.equal(out[~gen], x0.where(ds.am.full.unsqueeze(-1), x0[:, 2:3])[~gen])
    assert not torch.equal(out[gen], x0[gen]), "nothing was transported"
    for sl in (slice(1, 4), slice(4, 7)):
        norm = out[..., sl].norm(dim=-1)[gen]
        assert (norm - 1).abs().max() < 1e-5, (method, (norm - 1).abs().max())


def test_rk4_intermediates_follow_the_time_grid() -> None:
    m = LEGOLtng(_tiny_config())
    ds = _fake_batch()
    xs = m.solve(ds, method="rk4", step_size=0.25, return_intermediates=True)
    assert xs.shape[0] == 5  # x_0 and one state per step, as for euler / midpoint


@pytest.mark.parametrize("step_size", [None, 0.25])
def test_an_adaptive_method_picks_its_own_steps(step_size: float | None) -> None:
    """flow_matching's ``dopri5`` (legacy) asks for ``step_size=None``, and ignores a number."""
    torch.manual_seed(0)
    m, ds = LEGOLtng(_tiny_config()), _fake_batch()
    x0 = m.gen_base_wrapper(ds)
    out = m.solve(ds, x_init=x0, method="dopri5", step_size=step_size)
    torch.testing.assert_close(out, m.solve(ds, x_init=x0, method="rk4", step_size=0.05), atol=1e-3, rtol=0)


@pytest.mark.parametrize("slope", [0.0, 1.0])
def test_the_likelihood_of_a_field_at_rest_is_the_bases(slope: float) -> None:
    """With zero velocity the data is its own x_0 and the divergence is 0: log p(x_1) = log p_0(x_1). ``slope``: the
    velocity is 0 at the E_dep token's filler too, but not next to it. The filler is not data: this changes nothing."""
    torch.manual_seed(0)
    m, ds = LEGOLtng(_tiny_config()), _fake_batch()
    filler = torch.zeros_like(ds.f.model_in)
    filler[:, EDEP_TOKEN, 1:] = slope
    m.model.forward = lambda x, *_, **__: filler * (x - ds.f.model_in)
    log_p0 = lambda x: x[..., 0].sum(1)
    torch.testing.assert_close(m.log_likelihood(ds, log_p0=log_p0, step_size=0.25), log_p0(ds.f.model_in))
