"""``LEGOLtngDirect`` (legacy): a flow without a time, trained and solved as ``LEGOLtng`` is."""

from __future__ import annotations

from dataclasses import replace

import torch

from legofmt.cfm.bucketing import group_events
from legofmt.legacy.direct import LEGOLtngDirect
from test_helpers import _fake_batch, _fit, _head_batch, _head_config, _tiny_config, _vf_kwargs


def test_forward_shapes_and_sphere_projection() -> None:
    model = _fit(LEGOLtngDirect(_tiny_config()), train=False)
    ds = _fake_batch()
    out = model.model(model.gen_base_wrapper(ds), **_vf_kwargs(model, ds))
    assert out.shape == ds.f.full.shape[:2] + (7,)
    dir_norms = out[:, 3:, 1:4].norm(dim=-1)
    pos_norms = out[:, 3:, 4:7].norm(dim=-1)
    assert torch.allclose(dir_norms, torch.ones_like(dir_norms), atol=1e-5), dir_norms
    assert torch.allclose(pos_norms, torch.ones_like(pos_norms), atol=1e-5), pos_norms


def test_solve_chunked_matches_full() -> None:
    """``split_size`` must not change the solve's output, also when the last chunk is a partial one."""
    model = _fit(LEGOLtngDirect(_tiny_config()), train=False)
    ds = _fake_batch(B=12)
    base = model.gen_base_wrapper(ds)
    full = model.solve(ds, x_init=base)
    for split in (12, 6, 5):
        groups  = group_events(ds.lengths, base.shape[1], base.device, split_size=split)
        chunked = model.solve(ds, x_init=base, groups=groups)
        assert torch.allclose(full, chunked, equal_nan=True), f"split_size={split} diverges"


def test_forward_honors_return_base() -> None:
    """With ``odeint_conf.return_base``, ``forward`` returns the base itself instead of a solve from it."""
    model = _fit(LEGOLtngDirect(_tiny_config()), train=False)
    ds = _fake_batch(B=4)
    object.__setattr__(model.rc, "odeint_conf", {"return_base": True})
    sols_base, _, _ = model(ds)
    object.__setattr__(model.rc, "odeint_conf", {})
    sols_real, _, _ = model(ds)
    assert not torch.allclose(sols_base, sols_real, equal_nan=True)


def test_it_trains_with_learned_loss_weights() -> None:
    """The loss weights are per loss cell, so a flow without a time has them too."""
    model = _fit(LEGOLtngDirect(_tiny_config(learned_loss_weights=True)))
    model._step(_fake_batch(), 0).backward()
    assert model.lv.grad is not None and model.lv.grad.abs().sum() > 0


def test_it_trains_on_batches_that_name_species_by_their_index() -> None:
    """As the batches of a dataset with exact PDG ids do (``rc.pdgid_is_idx``)."""
    torch.manual_seed(0)
    model   = _fit(LEGOLtngDirect(_tiny_config()))
    by_id   = _fake_batch()
    f       = torch.cat((by_id.f.model_in, model.convert_pdgids(by_id.f.pdgids)), dim=-1)
    by_idx  = by_id.replace(f=f)
    losses  = []
    for ds, is_idx in ((by_id, False), (by_idx, True)):
        model.rc = replace(model.rc, pdgid_is_idx=is_idx)
        torch.manual_seed(1)
        losses.append(model._step(ds, 0))
    assert torch.equal(*losses)


def test_the_solve_returns_the_deposit_the_network_predicts() -> None:
    """With ``edep_whiten`` the network reads E_dep in units of its prior but predicts the deposit itself."""
    torch.manual_seed(0)
    model = LEGOLtngDirect(_head_config(True, {"ntypes": 7}, edep_whiten=True)).eval()
    ds    = _head_batch(torch.full((4,), 0.5), torch.tensor([1, 2, 1, 2]))
    base  = model.gen_base_wrapper(ds)
    with torch.no_grad():
        predicted = model.model(base, **_vf_kwargs(model, ds))
    torch.testing.assert_close(model.solve(ds, x_init=base)[:, 1], predicted[:, 1], rtol=0, atol=1e-6)
