"""Reflow (legacy): the frozen teacher, and its targets in ``LEGOLtng`` and in ``LEGOLtngDirect``."""

from __future__ import annotations

import warnings
from dataclasses import replace

import pytest
import torch

from legofmt.legacy.direct import LEGOLtngDirect
from legofmt.legacy.reflow import teacher_from_state
from legofmt.legacy.train_step import generate_with_teacher, refresh_teacher
from legofmt.main.modules import LEGOLtng
from test_helpers import _fake_batch, _fit, _head_batch, _head_config, _save_flow_ckpt, _tiny_config


def _has_nonzero_grad(params) -> bool:
    return any(p.grad is not None and p.grad.abs().sum() > 0 for p in params)


def _save_velocity_teacher(tmp_path) -> str:
    """Saves a randomly initialised teacher flow and returns its path; reflow only needs its ``solve`` to run."""
    return str(_save_flow_ckpt(tmp_path, _tiny_config()["config"]))


def test_reflow_uses_teacher_target(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(torch, "compile", lambda m, **k: m)  # inductor would cost ~10 s
    model = LEGOLtngDirect(_tiny_config(reflow_path=_save_velocity_teacher(tmp_path),
                                  reflow_kwargs={"method": "midpoint", "step_size": 0.5}))
    assert model.reflow_teacher is not None
    _fit(model)
    loss = model._step(_fake_batch(), 0)
    assert torch.isfinite(loss), f"bad reflow loss: {loss}"
    loss.backward()
    assert _has_nonzero_grad(model.model.parameters()), "no student gradients"
    assert not _has_nonzero_grad(model.reflow_teacher.parameters()), "frozen teacher got grads"


def test_reflow_missing_path_warns_and_disables(tmp_path) -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = LEGOLtngDirect(_tiny_config(reflow_path=str(tmp_path / "does_not_exist.pt")))
    assert model.reflow_teacher is None
    assert any("reflow_path" in str(w.message) for w in caught)


def test_reflow_teacher_isolated_from_submodule_registry(tmp_path) -> None:
    """The teacher must not be a registered submodule: Lightning's ``parent.train()`` would flip
    ``teacher.model.training`` and invalidate the teacher's ``torch.compile`` training-mode guard on every train/eval
    transition, and DDP would broadcast its frozen weights."""
    model = LEGOLtngDirect(_tiny_config(reflow_path=_save_velocity_teacher(tmp_path)))
    teacher = model.reflow_teacher
    assert teacher is not None

    assert not any(mod is teacher for mod in model.modules())

    teacher_first_param = next(teacher.parameters())
    assert id(teacher_first_param) not in {id(p) for p in model.parameters()}

    assert teacher.model.training is False
    model.train()
    assert teacher.model.training is False


# ---- a target keeps the prefix tokens' direction filler --------------------------------------------------------------

# The E_dep token is generated (``mask == 1``), but its direction channels hold the ``(1, 1, 1)`` filler. A teacher that
# transports them gives that token an off-manifold target, which shows as spikes of the flow-map term.

def _with_teacher(cls, monkeypatch):
    monkeypatch.setattr(torch, "compile", lambda m, **k: m)  # inductor would cost ~10 s
    cfg = _tiny_config(reflow_kwargs={"method": "midpoint", "step_size": 0.5})
    m = cls(cfg)
    teacher = teacher_from_state(cfg["config"], LEGOLtng(_tiny_config()).model.vf.state_dict())
    object.__setattr__(m, "reflow_teacher", teacher)
    return m, _fake_batch(B=4, edep_generated=True)


def test_velocity_reflow_target_keeps_prefix_filler(monkeypatch) -> None:
    m, ds = _with_teacher(LEGOLtng, monkeypatch)
    seen, sample = {}, m.ps.sample

    def spy(base, data, t):
        seen["data"] = data
        return sample(base, data, t)

    m.ps.sample = spy
    m.train()
    m._step(ds, 0)
    tgt = seen["data"]
    assert torch.equal(tgt[:, :m.rc.n_prefix, 1:], ds.f.non_cc[..., 1:])
    assert not torch.equal(tgt[:, m.rc.n_prefix + 1:], ds.f.out_cc), "teacher target not used"


def test_direct_reflow_target_keeps_prefix_filler(monkeypatch) -> None:
    m, ds = _with_teacher(LEGOLtngDirect, monkeypatch)
    tgt = m._reflow_target(ds, m.gen_base_wrapper(ds))
    assert torch.equal(tgt[:, :m.rc.n_prefix, 1:], ds.f.non_cc[..., 1:])


# ---- the teacher reads and decodes a batch as the student does -------------------------------------------------------

def test_the_teacher_reads_species_indices_when_the_student_does(monkeypatch) -> None:
    """The batches of a dataset with exact PDG ids hold species indices (``rc.pdgid_is_idx``): the same targets."""
    m, ds = _with_teacher(LEGOLtng, monkeypatch)
    base  = m.gen_base_wrapper(ds)
    by_id = generate_with_teacher(m, ds, base, method="euler", step_size=0.5)
    f     = torch.cat((ds.f.model_in, m.convert_pdgids(ds.f.pdgids)), dim=-1)
    m.rc  = replace(m.rc, pdgid_is_idx=True)
    assert torch.equal(generate_with_teacher(m, ds.replace(f=f), base, method="euler", step_size=0.5), by_id)


def test_self_reflow_takes_the_students_prior_too(monkeypatch) -> None:
    """The snapshot has the student's fitted base head: a teacher with a fresh one would decode another E_dep."""
    monkeypatch.setattr(torch, "compile", lambda m, **k: m)  # inductor would cost ~10 s
    m = LEGOLtng(_head_config(nout=False, reflow_start_epoch=1, edep_whiten=True))
    torch.nn.init.normal_(m.base_head[-1].bias, std=0.3, generator=torch.Generator().manual_seed(0))
    ds = _head_batch(torch.tensor([0.3, 0.7]), torch.tensor([1, 2]))
    refresh_teacher(m)
    assert torch.equal(m.reflow_teacher.run_base_head(ds)[1], m.run_base_head(ds)[1])


def test_a_teacher_without_a_base_head_is_refreshed(tmp_path, monkeypatch) -> None:
    """One that ``reflow_path`` names may have none. Without ``edep_whiten`` no teacher needs it to decode E_dep."""
    monkeypatch.setattr(torch, "compile", lambda m, **k: m)  # inductor would cost ~10 s
    path = _save_flow_ckpt(tmp_path, _head_config(False, base_pretrain_batches=0)["config"])
    m = LEGOLtng(_head_config(False, reflow_path=str(path), reflow_start_epoch=1))
    refresh_teacher(m)
    assert hasattr(m, "base_head") and not hasattr(m.reflow_teacher, "base_head")
    assert torch.equal(m.reflow_teacher.model.vf.cond_w_pdgids, m.model.vf.cond_w_pdgids)


def test_a_one_step_model_has_no_self_reflow() -> None:
    """Its snapshot would be a velocity flow with the weights of a model without time."""
    with pytest.raises(ValueError, match="reflow_path"):
        LEGOLtngDirect(_tiny_config(reflow_start_epoch=1))
