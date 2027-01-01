"""Tests for ``model_args.geom_encoder``: K learned tokens in the field's ``h_dim`` that summarise a layered stack.

A small bidirectional transformer reads one token per layer (``[thickness mm, density g/cm3, Z, A]``, beam side
first, plus its thickness in radiation and interaction lengths and Fourier features of its cumulative depth) and
prepends K summary tokens to the field's sequence. They are conditioning tokens (``t = 1, d = 0``): never
transported, and dropped before the read-out. With ``hide_scalars`` (the default) the composite ``Density`` / ``Z``
/ ``A`` / ``Size`` tokens stay in the data, where the base head and the multiplicity model read them, but are masked
out of the field's attention: the stack reaches the field only through the K tokens.
"""

from __future__ import annotations

import copy

import pytest
import torch

from legofmt.cfm.geom_encoder import GeomEncoder
from legofmt.config import resolve_legoltng_config
from legofmt.geometry.material import interaction_length_mm, radiation_length_mm
from legofmt.main.modules import LEGOLtng, flow_checkpoint   # temporary: until main/checkpoint.py is there
from test_helpers import GEOM, _fake_batch, _tiny_config, _vf_kwargs, _wake_time_gains

W, SI = GEOM["layers"]


def _config(geom=GEOM) -> dict:
    return _tiny_config(None if geom is None else {"geom_encoder": copy.deepcopy(geom)})


def _model(geom=GEOM, seed=0) -> LEGOLtng:
    torch.manual_seed(seed)
    m = LEGOLtng(_config(geom))
    m.on_fit_start()
    m.eval()
    return m


def _wake(m: LEGOLtng) -> None:
    """Gives the encoder's read-out ``out`` random weights.

    ``out`` starts at zero, so a fresh model's tokens are zero and a test could not see what they carry.
    """
    torch.manual_seed(1)
    torch.nn.init.normal_(m.model.vf.geom.out.weight, std=0.5)


def _velocity(m: LEGOLtng, ds, t=0.3):
    return m.model(ds.f.model_in, torch.tensor(t), **_vf_kwargs(m, ds))


def test_config_expands_the_repeated_period() -> None:
    rc = resolve_legoltng_config(_config())
    g = rc.model_args["geom_encoder"]
    assert torch.tensor(g["layers"]).shape == (6, 4) and "repeat" not in g


def test_bad_layers_raise() -> None:
    with pytest.raises(ValueError, match="geom_encoder"):
        resolve_legoltng_config(_config({**GEOM, "layers": [[1.4, 19.3, 74.0]]}))


def test_tokens_have_the_flow_width_and_see_the_layer_order() -> None:
    enc = GeomEncoder([W, SI] * 3, h_dim=16, tokens=4, dim=16, depth=1, heads=2)
    assert enc().shape == (1, 4, 16)
    assert enc().abs().max() == 0                       # ``out`` starts at zero, and so do the tokens
    torch.nn.init.normal_(enc.out.weight)
    rev = GeomEncoder([SI, W] * 3, h_dim=16, tokens=4, dim=16, depth=1, heads=2)
    rev.load_state_dict(enc.state_dict())
    assert not torch.allclose(enc(), rev())


def test_output_shape_and_conditioning_tokens_unchanged() -> None:
    m = _model()
    _wake(m)
    ds = _fake_batch()
    v = _velocity(m, ds)
    assert v.shape == ds.f.full.shape[:2] + (7,)
    cond_tokens = ds.m.full == 0
    assert v[cond_tokens].abs().max() == 0


@pytest.mark.parametrize("hide", [True, False])
def test_hidden_scalar_tokens_do_not_reach_the_generated_tokens(hide: bool) -> None:
    m = _model({**GEOM, "hide_scalars": hide})
    _wake(m)
    ds = _fake_batch()
    f2 = ds.f.full.clone()
    f2[:, 0, 0] = 7.0                                  # the Density token
    ds2 = type(ds)(f2, ds.m.full, ds.am.full)
    gen = ds.m.full == 1
    same = torch.allclose(_velocity(m, ds)[gen], _velocity(m, ds2)[gen], atol=1e-6)
    assert same is hide


def test_tokens_change_the_field() -> None:
    m = _model()
    ds = _fake_batch()
    v0 = _velocity(m, ds)                               # the tokens are still zero
    _wake(m)
    assert not torch.allclose(v0, _velocity(m, ds))


def test_per_event_and_per_token_conditions_agree() -> None:
    """A per-event ``t`` takes the per-event ``(B, 3, D)`` adaptive-norm condition, whose selector of the generated
    tokens must skip the K geometry tokens. The velocity must equal that of the same ``t`` given per token
    (conditioning tokens at ``t = 1``), which takes the per-token (legacy) path."""
    m = _model()
    _wake(m)
    _wake_time_gains(m.model.vf)
    ds = _fake_batch()
    vf, ex = m.model.vf, _vf_kwargs(m, ds)
    x = ds.f.model_in
    t_ev = torch.full((2, 1), 0.3)
    t_tok = torch.where(ds.m.full == 1, 0.3, 1.0)
    torch.testing.assert_close(vf(x, t=t_ev, **ex), vf(x, t=t_tok, **ex), rtol=1e-5, atol=1e-6)


def test_training_step_reaches_the_encoder() -> None:
    torch.manual_seed(0)
    m = LEGOLtng(_config())
    m.on_fit_start()
    m.train()
    loss = m._step(_fake_batch(), 0)
    assert torch.isfinite(loss)
    loss.backward()
    assert m.model.vf.geom.out.weight.grad.abs().sum() > 0


def test_checkpoint_round_trips() -> None:
    m = _model()
    _wake(m)
    m2 = LEGOLtng(flow_checkpoint(m.state_dict(), m.rc.config))
    m2.on_fit_start()
    m2.eval()
    ds = _fake_batch()
    torch.testing.assert_close(_velocity(m, ds), _velocity(m2, ds))


def test_without_the_encoder_nothing_changes() -> None:
    m = _model(geom=None)
    assert getattr(m.model.vf, "geom", None) is None
    assert not any("geom" in k for k in m.model.vf.state_dict())


def test_the_material_lengths_are_the_particle_data_groups() -> None:
    """X0 (Dahl's fit) and lambda_I of W and Si, against the PDG tables, [mm]."""
    rho, Z, A = torch.tensor([19.3, 2.329]), torch.tensor([74.0, 14.0]), torch.tensor([183.84, 28.085])
    torch.testing.assert_close(radiation_length_mm(rho, Z, A), torch.tensor([3.504, 93.70]), rtol=0.02, atol=0)
    torch.testing.assert_close(interaction_length_mm(rho, A), torch.tensor([99.46, 465.2]), rtol=0.05, atol=0)
