"""Tests for ``MultModel``: the schedule-free optimizer's train mode across validation, checkpoints that do not fit the
model, the per-species count range, the sampling tail cut and the count heads' optimizer group."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from legofmt.multiplicity.count_flow import build_mult_model
from legofmt.multiplicity.model import MultModel
from legofmt.multiplicity.training import MultModelLtng
from test_helpers import _mult_config, _pt_mult_config, _pt_mult_model


def _in(B: int = 4):
    in_tok = torch.zeros(B, 8)
    in_tok[:, 1] = 0.5
    in_tok[:, 4] = 1.0
    in_tok[:, 7] = -1.0
    return in_tok, torch.zeros(B, dtype=torch.long)


def test_schedule_free_is_back_in_train_mode_after_validation() -> None:
    """``forward`` switches the schedule-free optimizer to eval mode, and the validation hooks must switch it back:
    otherwise the next optimizer step raises 'Optimizer was not in train mode'."""
    cfg = _mult_config()  # opt: schedulefree
    m = MultModelLtng({"state_dict": {}, "config": cfg})
    m._trainer = SimpleNamespace(model=m)
    m.on_fit_start()
    m.on_validation_model_eval()
    m(*_in())
    m.on_validation_model_train()
    assert all(g["train_mode"] for g in m.opt.param_groups)


def test_generating_switches_the_schedule_free_optimizer_whatever_the_models_mode() -> None:
    """A model put in eval mode by hand samples with the averaged weights too, not with the training ones."""
    m = MultModelLtng({"state_dict": {}, "config": _mult_config()})
    m.on_fit_start()
    m.eval()
    m(*_in())
    assert not any(g["train_mode"] for g in m.opt.param_groups)


def test_a_checkpoint_with_other_parameters_warns() -> None:
    """Of one that it lacks, and of one that only it has: either way the model is not the one that was trained."""
    sd = MultModel({"state_dict": {}, "config": _mult_config()}).state_dict()
    sd["embd_mat_.weight"] = sd.pop("proj_out_b")
    with pytest.warns(UserWarning) as caught:
        MultModel({"state_dict": sd, "config": _mult_config()})
    said = " ".join(str(w.message) for w in caught)
    assert "lacks ['proj_out_b']" in said and "has no ['embd_mat_.weight']" in said


def test_a_checkpoint_of_an_unknown_kind_is_refused() -> None:
    """Else its weights would be left out, and an untrained autoregressive model would sample the counts."""
    with pytest.raises(ValueError, match="label_flow"):
        build_mult_model({"state_dict": {}, "config": _pt_mult_config(kind="label_flow")})


def test_counts_above_count_max_are_never_drawn() -> None:
    """``count_max`` masks each species' counts above its training maximum: in the loss's logits and in sampling."""
    m = _pt_mult_model(count_max=[1, 0, 2])
    in_tok, idx = _in(64)
    counts = m(in_tok, idx)
    assert (counts <= torch.tensor([1, 0, 2])).all()
    logits = m._teacher_logits(in_tok, counts, idx)[0]
    assert torch.isinf(logits[:, 0, 2:]).all() and torch.isfinite(logits[:, 0, :2]).all()


def test_sample_tail_drops_the_least_likely_counts() -> None:
    """With ``sample_tail`` just below 1 only each slot's most probable count is left: the sample is the argmax."""
    m = _pt_mult_model(sample_tail=1 - 1e-6)
    in_tok, idx = _in(64)
    counts = m(in_tok, idx)
    assert torch.equal(counts, m._teacher_logits(in_tok, counts, idx)[0].argmax(-1))


def test_muon_trains_the_count_heads_on_adamw_without_decay() -> None:
    """Under ``opt: muon`` the count heads sit in the AdamW group without weight decay, alone."""
    cfg = _pt_mult_config()
    cfg["opt_conf"] = {"opt": "muon", "lr": 1e-3, "weight_decay": 0.01}
    m = MultModelLtng({"state_dict": {}, "config": cfg})
    nd = m.opt.param_groups[-1]
    assert not nd["use_muon"] and nd["weight_decay"] == 0.0
    assert {id(p) for p in nd["params"]} == {id(m.proj_out_w), id(m.proj_out_b)}
