"""``model_conf.energy_zoom``: the outgoing energy channel u (0 at E_in + margin, 1 at the cutoff) is learned zoomed at
its E_in end, u' = zoom(pi u) / pi with ``dir_zoom_mag``'s local zoom (u_s, m).

A survivor keeps nearly all of E_in: an 800 MeV proton that deposits 13 MeV sits at u ~ 0.002, and the field resolves
u to ~7e-4, i.e. 4-5 MeV. The zoom magnifies that end ~c m. It is applied to the targets in training and undone on the
generated events; the field's ``energy_feats`` read the unzoomed energy, and a ``base_head_lik`` head is fitted on the
zoomed energies.
"""

from __future__ import annotations

import pytest
import torch

from legofmt.config import resolve_legoltng_config
from legofmt.main.modules import LEGOLtng

from test_helpers import _fake_batch, _tiny_config

ZOOM = {"energy_zoom": 3e-3, "energy_zoom_mag": 10.0}
ENERGY = {"energy_feats": {"n_freq": 4, "f_max": 64.0}}


def _model(**conf) -> LEGOLtng:
    torch.manual_seed(0)
    return LEGOLtng(_tiny_config(ENERGY, **ZOOM, **conf))


def _batch():
    """A batch with outgoing energies near the E_in end and across [0, 1]; event 0 inverse, event 1 forward."""
    ds = _fake_batch(B=2, L=5, edep_generated=True)
    ds.f.full[:, 3:, 0] = torch.tensor([2e-3, 0.3])
    fwd = torch.tensor([False, True])
    return ds, fwd


def test_config_takes_both_keys_together() -> None:
    rc = resolve_legoltng_config(_tiny_config(**ZOOM))
    assert (rc.energy_zoom, rc.energy_zoom_mag) == (3e-3, 10.0)
    assert resolve_legoltng_config(_tiny_config()).energy_zoom is None
    for bad in ({"energy_zoom": 3e-3}, {"energy_zoom_mag": 10.0}, {**ZOOM, "energy_zoom_mag": 1.0}):
        with pytest.raises(ValueError, match="energy_zoom"):
            resolve_legoltng_config(_tiny_config(**bad))


def test_only_outgoing_energies_of_forward_events_change_and_round_trip() -> None:
    m = _model()
    ds, fwd = _batch()
    x, am, n = ds.f.full, ds.am.full, m.rc.n_prefix
    z = m._zoom_energy(x, am, fwd)
    out = am.clone()
    out[:, :n + 1] = False
    out[~fwd] = False
    assert torch.equal(z[~out], x[~out]) and torch.equal(z[..., 1:], x[..., 1:])
    assert (z[out][:, 0] > x[out][:, 0]).all()                                       # magnified at the E_in end
    torch.testing.assert_close(m._zoom_energy(z, am, fwd, inverse=True), x, rtol=0, atol=1e-6)


@pytest.mark.parametrize("zoom_fn", ["atan", "sinh"])
def test_the_field_reads_the_unzoomed_energy(zoom_fn) -> None:
    """The field's energy branch sees the same ln E for a zoomed generated token as the plain branch for the token."""
    m = _model(zoom_fn=zoom_fn)
    vf = m.model.vf
    torch.nn.init.normal_(vf.energy.weight)
    ds, fwd = _batch()
    gen, pid = ds.m.full == 1, m.convert_pdgids(ds.f.pdgids)
    zoomed = m._zoom_energy(ds.f.full, ds.am.full, torch.ones_like(fwd))[..., :7]
    ref = vf._energy_embed(ds.f.model_in, pid, gen & False)                          # no generated token: no unzoom
    torch.testing.assert_close(vf._energy_embed(zoomed, pid, gen), ref, rtol=0, atol=1e-4)


def test_zoom_fn_sets_the_energy_and_the_direction_zoom() -> None:
    atan, sinh = (_model(dir_zoom=3e-3, dir_zoom_mag=10.0, zoom_fn=fn) for fn in ("atan", "sinh"))
    ds, fwd = _batch()
    x, am = ds.f.full, ds.am.full
    for zoom in ("_zoom_energy", "_zoom_dirs"):
        z = getattr(sinh, zoom)(x, am, fwd)
        assert not torch.allclose(z, getattr(atan, zoom)(x, am, fwd), rtol=0, atol=1e-5)
        torch.testing.assert_close(getattr(sinh, zoom)(z, am, fwd, inverse=True), x, rtol=0, atol=1e-5)


def test_training_step_learns_the_zoomed_targets() -> None:
    model = _model()
    seen = []
    orig = model.gen_base_wrapper
    model.gen_base_wrapper = lambda ds_t, *a, **k: seen.append(ds_t.f.full.clone()) or orig(ds_t, *a, **k)
    ds = _fake_batch(B=2, L=5, edep_generated=True)
    n = model.rc.n_prefix
    expect = model._zoom_energy(ds.f.full, ds.am.full, ds.m.full[:, n] == 0)
    model._step(ds, 0)
    keep = ds.am.full[:, n + 1:]
    assert torch.allclose(seen[0][:, n + 1:, 0][keep], expect[:, n + 1:, 0][keep])
    assert not torch.allclose(expect[:, n + 1:, 0][keep], ds.f.full[:, n + 1:, 0][keep])


def test_forward_undoes_the_zoom_on_the_generated_sample() -> None:
    model = _model().eval()
    ds = _fake_batch(B=2, L=5, edep_generated=True)
    target = ds.f.model_in.clone()
    n = model.rc.n_prefix
    zoomed = model._zoom_energy(target, ds.am.full, ds.m.full[:, n] == 0)
    model._solve_by_length = lambda *a, **k: zoomed.clone()
    sols, _, _ = model(ds)
    keep = ds.am.full[:, n + 1:]
    assert torch.allclose(sols[:, n + 1:, 0][keep], target[:, n + 1:, 0][keep], atol=1e-5)
