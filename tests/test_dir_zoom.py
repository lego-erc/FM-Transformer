"""``model_conf.dir_zoom``: outgoing momentum directions are learned with their polar angle about the incoming
direction remapped by theta' = pi * log1p(theta / theta_s) / log1p(pi / theta_s).

A chained thin plate needs survivors resolved to ~1 mrad (G4: a 1 GeV proton scatters 7 mrad in 1.4 mm W, 0.5 mrad
in 0.3 mm Si); the flow resolves ~10 mrad on the plain sphere and the error random-walks over the stack. The remap
is a bijection of the sphere that magnifies small deflections. It is applied to the targets in training and undone
on the generated events.
"""

from __future__ import annotations

import math

import pytest
import torch

from legofmt.config import resolve_legoltng_config
from legofmt.data.struct import DataStruct
from legofmt.geometry.zoom import build_zoom, zoom_polar
from legofmt.main.modules import LEGOLtng
from test_helpers import _fake_batch, _tiny_config

THETA_S = 2e-3


def _pairs(n: int = 4096) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(0)
    u = torch.nn.functional.normalize(torch.randn(n, 3, generator=g, dtype=torch.float64), dim=-1)
    w = torch.nn.functional.normalize(torch.linalg.cross(u, torch.randn(n, 3, generator=g, dtype=torch.float64)),
                                      dim=-1)
    theta = torch.cat((torch.logspace(-6, 0, n // 2, dtype=torch.float64),
                       torch.rand(n - n // 2, generator=g, dtype=torch.float64) * math.pi))
    return u, torch.cos(theta)[:, None] * u + torch.sin(theta)[:, None] * w


def test_zoom_round_trips() -> None:
    u, v = _pairs()
    back = zoom_polar(zoom_polar(v, u, build_zoom(THETA_S).fwd), u, build_zoom(THETA_S).inv)
    assert (back - v).abs().max() < 1e-9


def test_zoom_maps_the_polar_angle_and_keeps_the_azimuth() -> None:
    u, v = _pairs()
    z = zoom_polar(v, u, build_zoom(THETA_S).fwd)
    theta = torch.atan2(torch.linalg.cross(u, v).norm(dim=-1), (u * v).sum(-1))
    theta_z = torch.atan2(torch.linalg.cross(u, z).norm(dim=-1), (u * z).sum(-1))
    expect = math.pi * torch.log1p(theta / THETA_S) / math.log1p(math.pi / THETA_S)
    assert torch.allclose(theta_z, expect, atol=1e-9)
    plane = torch.linalg.cross(u, v)
    assert (plane * z).sum(-1).abs().max() < 1e-9                                  # in the (u, v) plane
    assert ((torch.linalg.cross(u, z) * plane).sum(-1) >= -1e-12).all()            # on v's side of u
    assert torch.allclose(zoom_polar(u, u, build_zoom(THETA_S).fwd), u)            # the incoming direction is fixed


MAG = 20.0


def test_local_zoom_round_trips() -> None:
    u, v = _pairs()
    back = zoom_polar(zoom_polar(v, u, build_zoom(THETA_S, mag=MAG).fwd), u, build_zoom(THETA_S, mag=MAG).inv)
    assert (back - v).abs().max() < 1e-9


def test_local_zoom_magnifies_the_core_and_leaves_wide_angles_almost_alone() -> None:
    """theta' = c (theta + (m - 1) theta_s atan(theta / theta_s)): slope c m at 0, c far from the core, pi kept."""
    u, v = _pairs()
    z = zoom_polar(v, u, build_zoom(THETA_S, mag=MAG).fwd)
    theta = torch.atan2(torch.linalg.cross(u, v).norm(dim=-1), (u * v).sum(-1))
    theta_z = torch.atan2(torch.linalg.cross(u, z).norm(dim=-1), (u * z).sum(-1))
    c = math.pi / (math.pi + (MAG - 1) * THETA_S * math.atan(math.pi / THETA_S))
    assert torch.allclose(theta_z, c * (theta + (MAG - 1) * THETA_S * torch.atan(theta / THETA_S)), atol=1e-9)
    small = theta < 1e-5
    assert torch.allclose(theta_z[small] / theta[small], torch.tensor(c * MAG, dtype=theta.dtype), rtol=1e-4)
    wide = theta > 0.3
    assert ((theta_z[wide] - theta[wide]).abs() < (MAG - 1) * THETA_S * math.pi / 2).all()   # at most the core's shift
    pole = torch.tensor([[0.0, 0.0, -1.0]], dtype=torch.float64)
    assert torch.allclose(zoom_polar(pole * -1, pole, build_zoom(THETA_S, mag=MAG).fwd), pole * -1)  # theta = pi stays


@pytest.mark.parametrize("theta_s", [1e-5, 3e-3, 0.1, 0.5])
@pytest.mark.parametrize("kw", [{"mag": 2.0}, {"mag": 10.0}, {"mag": 1000.0}, {"mix": 0.05}, {"mix": 0.9},
                                {"mag": 2.0, "fn": "sinh"}, {"mag": 10.0, "fn": "sinh"}, {"mag": 1000.0, "fn": "sinh"}])
def test_the_zoom_inverse_is_converged(theta_s, kw) -> None:
    """The inverse reaches rounding over the zooms a config can ask for, not only at the recipe's; a zoomed angle past
    0 or pi, which a flow state can have, maps to that end."""
    zoom  = build_zoom(theta_s, **kw)
    theta = torch.cat((torch.logspace(-10, 0, 2001, dtype=torch.float64),
                       torch.linspace(0, math.pi, 20001, dtype=torch.float64)))
    assert ((zoom.inv(zoom.fwd(theta)) - theta).abs() <= 1e-13 + 1e-12 * theta).all()
    past = torch.tensor([-0.2, math.pi + 0.2], dtype=torch.float64)
    assert torch.allclose(zoom.inv(past), torch.tensor([0.0, math.pi], dtype=torch.float64), atol=1e-12)


@pytest.mark.parametrize("mag", [3.0, 10.0])
def test_the_sinh_zoom_is_close_to_the_atan_zoom(mag) -> None:
    """Both zooms magnify alike to 10 % at every angle, by c m at 0, and keep pi; in fp32 too, where the sinh of a wide
    angle would overflow."""
    theta  = torch.logspace(-7, math.log10(math.pi), 2001, dtype=torch.float64).requires_grad_()
    slopes = [torch.autograd.grad(build_zoom(3e-3, mag=mag, fn=fn).fwd(theta).sum(), theta)[0]
              for fn in ("atan", "sinh")]
    assert (slopes[1] / slopes[0] - 1).abs().max() < 0.1
    c = math.pi / (math.pi + (mag - 1) * 3e-3 * math.atan(math.pi / 3e-3))
    assert slopes[1][0].item() == pytest.approx(c * mag, rel=3e-3)
    zoom, x = build_zoom(3e-3, mag=mag, fn="sinh"), theta.detach().float()
    assert zoom.fwd(x).dtype == torch.float32 and zoom.fwd(x)[-1].item() == pytest.approx(math.pi, abs=1e-6)
    assert (zoom.inv(zoom.fwd(x)) - x).abs().max() < 1e-6


def test_config_resolves_the_zoom_fn_key() -> None:
    assert resolve_legoltng_config(_tiny_config(dir_zoom=THETA_S, dir_zoom_mag=MAG)).zoom_fn == "atan"   # older configs
    assert resolve_legoltng_config(_tiny_config(dir_zoom=THETA_S, dir_zoom_mag=MAG, zoom_fn="sinh")).zoom_fn == "sinh"
    for bad in ({"dir_zoom_mag": MAG, "zoom_fn": "sin"}, {"zoom_fn": "sinh"}):   # the log zoom has no such choice
        with pytest.raises(ValueError, match="zoom_fn"):
            resolve_legoltng_config(_tiny_config(dir_zoom=THETA_S, **bad))


def test_config_resolves_the_local_zoom_key() -> None:
    assert resolve_legoltng_config(_tiny_config()).dir_zoom_mag is None
    assert resolve_legoltng_config(_tiny_config(dir_zoom=THETA_S, dir_zoom_mag=MAG)).dir_zoom_mag == MAG
    with pytest.raises(ValueError, match="dir_zoom_mag"):
        resolve_legoltng_config(_tiny_config(dir_zoom=THETA_S, dir_zoom_mag=1.0))
    with pytest.raises(ValueError, match="dir_zoom_mag"):
        resolve_legoltng_config(_tiny_config(dir_zoom=THETA_S, dir_zoom_mag=MAG, dir_zoom_mix=0.5))
    with pytest.raises(ValueError, match="dir_zoom_mag"):   # it would train without a zoom
        resolve_legoltng_config(_tiny_config(dir_zoom_mag=MAG))


def _model(**gate) -> LEGOLtng:
    torch.manual_seed(0)
    return LEGOLtng(_tiny_config(dir_zoom=THETA_S, **gate))


GATED = {"dir_zoom_nucleons_max": 1}


def _nucleon_batch(model: LEGOLtng) -> DataStruct:
    """Returns a batch: event 0 emits two protons (a nuclear interaction), event 1 a proton and a photon (survivor)."""
    ds = _fake_batch()
    f, n = ds.f.full.clone(), model.rc.n_prefix
    f[0, n + 1:, 7] = 2212.0
    f[1, n + 1:, 7] = torch.tensor([2212.0, 22.0])
    return DataStruct(f, ds.m.full, ds.am.full)


def test_config_resolves_the_dir_zoom_keys() -> None:
    off = resolve_legoltng_config(_tiny_config())
    assert off.dir_zoom is None and off.dir_zoom_mix == 0.0 and off.dir_zoom_nucleons_max is None
    assert _model().rc.dir_zoom == THETA_S and _model(**GATED).rc.dir_zoom_nucleons_max == 1
    assert resolve_legoltng_config(_tiny_config(dir_zoom=THETA_S, dir_zoom_mix=0.5)).dir_zoom_mix == 0.5
    with pytest.raises(ValueError, match="dir_zoom_nucleons_max"):
        resolve_legoltng_config(_tiny_config(dir_zoom=THETA_S, dir_zoom_nucleons_max=-1))


def test_only_outgoing_tokens_of_forward_events_are_zoomed() -> None:
    model = _model()
    ds, n = _fake_batch(), model.rc.n_prefix
    ds.m.full[0, n] = 1                                       # event 0 generates its incoming particle
    x = ds.f.full
    z = model.frame.zoomed(ds).f.full
    out_tokens = ds.am.full.clone()
    out_tokens[:, :n + 1] = False
    out_tokens[0] = False
    assert torch.equal(z[~out_tokens], x[~out_tokens])
    assert torch.equal(z[out_tokens][:, [0, 4, 5, 6, 7]], x[out_tokens][:, [0, 4, 5, 6, 7]])
    assert not torch.allclose(z[out_tokens][:, 1:4], x[out_tokens][:, 1:4])


def test_events_with_more_nucleons_than_the_gate_are_not_zoomed() -> None:
    """The outgoing particles of a nuclear interaction are spread over the sphere; the zoom, made for survivors that
    barely deflect, would squeeze them. In G4, >= 2 outgoing nucleons mark a nuclear interaction in 99.4-99.9% of
    such events (1.4 mm W, 0.1-1 GeV n/p); survivors and EM events have <= 1 in 99.9%+."""
    model = _model(**GATED)
    ds = _nucleon_batch(model)
    x, n = ds.f.full, model.rc.n_prefix
    z = model.frame.zoomed(ds).f.full
    assert torch.equal(z[0], x[0])
    assert not torch.allclose(z[1, n + 1:, 1:4], x[1, n + 1:, 1:4])


@pytest.mark.parametrize("gate", [{}, GATED], ids=["plain", "gated"])
def test_training_step_learns_the_zoomed_targets(gate) -> None:
    """The base, the OT coupling and the flow all see the zoomed outgoing directions."""
    model = _model(**gate)
    seen = []
    orig = model.gen_base_wrapper
    model.gen_base_wrapper = lambda ds_t, *a, **k: seen.append(ds_t.f.full.clone()) or orig(ds_t, *a, **k)
    ds = _nucleon_batch(model) if gate else _fake_batch()
    expect = model.frame.zoomed(ds).f.full
    model._step(ds, 0)
    keep = ds.am.full
    assert torch.allclose(seen[0][..., 1:4][keep], expect[..., 1:4][keep])


@pytest.mark.parametrize("gate", [{}, GATED], ids=["plain", "gated"])
def test_forward_undoes_the_zoom_on_the_generated_sample(gate) -> None:
    """The solver works in zoomed coordinates; ``forward`` hands back physical directions."""
    model = _model(**gate).eval()
    ds = _nucleon_batch(model) if gate else _fake_batch()
    target, zoomed = ds.f.model_in.clone(), model.frame.zoomed(ds).f.model_in
    model._solve = lambda *a, **k: zoomed.clone()
    sols, _, _ = model(ds)
    keep = ds.am.full
    assert torch.allclose(sols[..., 1:4][keep], target[..., 1:4][keep], atol=1e-5)


@pytest.mark.parametrize("mix", [0.25, 0.5])
def test_blended_zoom_round_trips_and_keeps_the_backward_hemisphere_wide(mix) -> None:
    """``dir_zoom_mix`` w blends the identity in: theta' = w theta + (1 - w) pi log1p(theta/theta_s)/log1p(pi/theta_s).
    The pure log puts the whole backward hemisphere into the last 9% of theta' (theta_s 2e-3), where the flow's error
    is magnified ~4x in physical angle: backward particles of nuclear interactions were generated 2-4x too often."""
    u, v = _pairs()
    z = zoom_polar(v, u, build_zoom(THETA_S, mix).fwd)
    theta = torch.atan2(torch.linalg.cross(u, v).norm(dim=-1), (u * v).sum(-1))
    theta_z = torch.atan2(torch.linalg.cross(u, z).norm(dim=-1), (u * z).sum(-1))
    expect = mix * theta + (1 - mix) * math.pi * torch.log1p(theta / THETA_S) / math.log1p(math.pi / THETA_S)
    assert torch.allclose(theta_z, expect, atol=1e-9)
    assert (zoom_polar(z, u, build_zoom(THETA_S, mix).inv) - v).abs().max() < 1e-9
    back = mix * math.pi / 2 + (1 - mix) * math.pi * math.log1p(math.pi / 2 / THETA_S) / math.log1p(math.pi / THETA_S)
    assert math.pi - back > 0.09 * math.pi + mix * 0.4


def test_filtering_the_outgoing_species_leaves_the_incoming_particle() -> None:
    """``filter_pdgid`` without the incoming photon's: it stays, and the zoom, about its direction, is undone."""
    model, ds = _model().eval(), _fake_batch()
    zoomed    = model.frame.zoomed(ds).f.model_in
    model._solve = lambda *a, **k: zoomed.clone()
    shown = model(ds)[0]
    model.rc.odeint_conf["filter_pdgid"] = [211]
    only_pions = model(ds)[0]
    n = model.rc.n_prefix
    torch.testing.assert_close(only_pions[:, n:], shown[:, n:], rtol=0, atol=0)
