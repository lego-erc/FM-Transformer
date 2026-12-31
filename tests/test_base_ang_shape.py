"""``base_conf.ang_shape``: a second angular parameter of the base distribution (the legacy moment head).

Without it the tanh-normal theta has one parameter (kappa), so the moment loss can
match the mean opening angle or its spread, never both. With it the head predicts
an exponent as well, and ``moment_loss`` matches the first two moments.
"""

from __future__ import annotations

import math

import pytest
import torch

from legofmt.base.interface import build_base_head
from legofmt.data.struct import DataStruct
from legofmt.legacy.base_nn import moment_loss
from legofmt.legacy.gen_base import sample_dirs
from test_helpers import GEN_BASE, _base_rc


def _theta(kappa, ang_pow, n=200000, seed=0):
    torch.manual_seed(seed)
    t = (torch.randn(n) / kappa).tanh().abs()
    return t if ang_pow is None else t.pow(ang_pow)


def test_ang_pow_defaults_to_the_old_sampler() -> None:
    loc = torch.tensor([[[0.0, 0.0, 1.0]]])
    torch.manual_seed(0)
    a = sample_dirs((1, 8), loc, torch.tensor(8.0), 0.0, True)
    torch.manual_seed(0)
    b = sample_dirs((1, 8), loc, torch.tensor(8.0), 0.0, True, None)
    torch.manual_seed(0)
    c = sample_dirs((1, 8), loc, torch.tensor(8.0), 0.0, True, torch.tensor(1.0))
    assert torch.equal(a, b) and torch.allclose(a, c, atol=1e-6)


def test_ang_pow_changes_the_shape_at_a_fixed_mean() -> None:
    """The point of the parameter: two (kappa, pow) pairs with the same mean
    angle but different spread, which one parameter cannot produce."""
    base = _theta(8.0, None)
    m0, s0 = base.mean(), base.std()
    for pw in (0.5, 2.0):
        lo, hi = 0.05, 400.0
        for _ in range(60):
            mid = (lo * hi) ** 0.5
            if _theta(mid, pw).mean() > m0:
                lo = mid
            else:
                hi = mid
        t = _theta((lo * hi) ** 0.5, pw)
        assert abs(t.mean() - m0) / m0 < 0.02
        assert abs(t.std() - s0) / s0 > 0.10


def test_sampler_is_finite_and_on_the_sphere() -> None:
    loc = torch.nn.functional.normalize(torch.randn(4, 1, 3), dim=-1)
    for pw in (None, torch.full((4, 1), 0.4), torch.full((4, 1), 3.0)):
        d = sample_dirs((4, 6), loc, torch.full((4, 1), 8.0), 0.0, True, pw)
        v = d.view(4, 6, 3)
        assert torch.isfinite(v).all()
        assert torch.allclose(v.norm(dim=-1), torch.ones(4, 6), atol=1e-5)


@pytest.mark.parametrize("ang_shape", [False, True])
def test_head_width_and_defaults(ang_shape) -> None:
    head = build_base_head(_base_rc(ang_shape=ang_shape), GEN_BASE)
    assert head[-1].out_features == (5 if ang_shape else 4)
    if ang_shape:
        assert math.isclose(float(head[-1].bias[4].exp()), 1.0, rel_tol=1e-6)


def test_a_saved_head_with_more_outputs_is_refused() -> None:
    """A head fitted with ``ang_shape`` does not go into a config without it. The other way round the config's head is
    fresh: the saved one has no exponent."""
    with_pow, without = (build_base_head(_base_rc(ang_shape=on), GEN_BASE).state_dict() for on in (True, False))
    with pytest.raises(ValueError, match="has 5 outputs, the config's head 4"):
        build_base_head(_base_rc(base_head=with_pow), GEN_BASE)
    assert not build_base_head(_base_rc(base_head=without), GEN_BASE)[0].weight.requires_grad   # loaded and frozen
    assert build_base_head(_base_rc(ang_shape=True, base_head=without), GEN_BASE)[0].weight.requires_grad


def test_two_moments_are_matchable_only_with_the_extra_parameter() -> None:
    """Fits (kappa) and (kappa, pow) to a target that kappa alone cannot match,
    by the two-moment objective ``moment_loss`` uses."""
    torch.manual_seed(0)
    tgt = _theta(3.0, 0.45, seed=7)
    m1_t, m2_t = tgt.mean(), tgt.square().mean()
    z = 2 ** 0.5 * torch.erfinv(torch.linspace(-0.995, 0.995, 400))

    def fit(with_pow):
        lk = torch.tensor(math.log(8.0), requires_grad=True)
        lp = torch.tensor(0.0, requires_grad=True)
        ps = [lk, lp] if with_pow else [lk]
        opt = torch.optim.Adam(ps, lr=0.05)
        for _ in range(3000):
            tb = (z.abs() / lk.exp()).tanh()
            if with_pow:
                tb = tb.pow(lp.exp())
            loss = (tb.mean() - m1_t) ** 2 + (tb.square().mean() - m2_t) ** 2
            opt.zero_grad()
            loss.backward()
            opt.step()
        return float(loss), float(lk.exp()), float(lp.exp())

    l1, _, _ = fit(False)
    l2, k2, p2 = fit(True)
    assert l2 < l1 / 10
    assert abs(p2 - 0.45) < 0.15 and abs(k2 - 3.0) < 1.0


def test_ang_weight_scales_only_the_angular_term() -> None:
    class M:
        def __init__(self, w):
            self.rc = _base_rc(ang_weight=w)
            self.gen_base = GEN_BASE

    torch.manual_seed(0)
    n, p = 32, 4
    full = torch.randn(n, 2 + 1 + p, 8)
    full[..., 1, 0] = torch.rand(n) * 0.5 + 0.2
    ds = DataStruct(full, torch.ones(n, 3 + p, dtype=torch.long), torch.ones(n, 3 + p, dtype=torch.long))
    fwd = torch.ones(n, dtype=torch.bool)
    s = torch.rand(n, 1) + 0.5
    mu, sig = torch.zeros(n, 1), torch.ones(n, 1)
    kap = torch.full((n, 1), 8.0)
    a = moment_loss(M(1.0), ds, fwd, s, mu, sig, kap)
    b = moment_loss(M(5.0), ds, fwd, s, mu, sig, kap)
    assert b > a


def test_ang_nout_routes_the_angular_columns_through_the_outgoing_pass() -> None:
    for nout in (False, True):
        head = build_base_head(_base_rc(ang_shape=True, base_head_nout=True, ang_nout=nout), GEN_BASE)
        assert head[-1].out_features == 5
        assert head[0].in_features == 4 + 2 + (2 + 2)
