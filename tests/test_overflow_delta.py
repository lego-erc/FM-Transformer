"""``overflow_delta`` (legacy): the exact zeros of a target, the energy peak, moved to ``-overflow_delta``."""

from __future__ import annotations

import torch

from legofmt.data.struct import DataStruct, _F
from legofmt.geometry.energy_proj import EnergyProjections
from legofmt.legacy.train_step import shift_overflow_targets
from legofmt.main.modules import LEGOLtng
from test_helpers import _fake_batch, _tiny_config, _twins


def _overflow_batch(B: int = 64) -> DataStruct:
    """Returns a batch in which the first half of the events has every outgoing energy at exactly 0."""
    ds = _fake_batch(B=B)
    ds.f.full[: B // 2, 3:, 0] = 0.0
    ds.f.full[B // 2:, 3:, 0] = 0.5
    return ds


def test_overflow_delta_zero_is_a_noop() -> None:
    plain, off = _twins(_tiny_config(overflow_delta=0.0), train=True)
    ds = _overflow_batch()
    torch.manual_seed(0); a = plain._step(ds, 0)
    torch.manual_seed(0); b = off._step(ds, 0)
    assert torch.equal(a, b), f"{a.item()} != {b.item()}"


def test_overflow_target_shift_is_value_scoped() -> None:
    model = LEGOLtng(_tiny_config(overflow_delta=0.08))
    ds = _overflow_batch()
    out = shift_overflow_targets(model, ds)
    e_new, e_old = _F(out.f.full).out_p[..., 0], _F(ds.f.full).out_p[..., 0]
    on_peak = e_old == 0
    assert torch.all(e_new[on_peak] == -0.08), "peak targets not shifted"
    assert torch.all(e_new[~on_peak] == e_old[~on_peak]), "off-peak targets moved"
    edep_new, edep_old = _F(out.f.full).edep, _F(ds.f.full).edep
    assert torch.all(edep_new[edep_old == 0] == -0.08), "zero edep not shifted"
    assert torch.all(edep_new[edep_old != 0] == edep_old[edep_old != 0]), "non-zero edep moved"
    npf = model.rc.n_prefix
    cond_tokens = [0, *range(2, npf + 1)]
    assert torch.equal(out.f.full[:, cond_tokens], ds.f.full[:, cond_tokens]), "prefix/incoming touched"
    assert ds.f.full[0, 3, 0] == 0.0, "input batch was mutated in place"


def test_overflow_leaves_the_base_untouched() -> None:
    """``overflow_delta`` must not change the base: ``gen_base_wrapper`` returns the same ``x_0`` with the shift on
    and off."""
    plain, ov = _twins(_tiny_config(overflow_delta=0.08), train=False)
    ds = _overflow_batch(B=128)
    torch.manual_seed(0); b_plain = plain.gen_base_wrapper(ds)
    torch.manual_seed(0); b_ov = ov.gen_base_wrapper(shift_overflow_targets(ov, ds))
    assert torch.equal(b_plain, b_ov), "the base moved"
    assert torch.all(_F(b_ov).out_p[..., 0] > 0), "negative base energies appeared"


def test_overflow_negative_energy_decodes_to_the_peak() -> None:
    """``to_mev`` clamps: a generated energy below 0 decodes exactly like an energy of 0."""
    pen = EnergyProjections(cutoff_mev=10.0, max_energy=300.0)
    e_in = torch.tensor([[0.9]])
    at_zero = pen.to_mev(torch.tensor([[0.0]]), e_in)
    for over in (-0.01, -0.08, -0.5):
        assert torch.equal(pen.to_mev(torch.tensor([[over]]), e_in), at_zero)
