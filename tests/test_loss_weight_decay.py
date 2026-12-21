"""``opt: muon`` leaves the learned loss weights (``lv``, ``lv_flow``) and the step gain out of weight decay, which
pulled them toward 0."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from legofmt.optimizers import SCHEDULERS, BatchedMuon
from test_len_buckets import _config, _model, _muon_cosine


def test_no_decay_on_loss_weights() -> None:
    """``lv``, ``lv_flow`` and ``step_gain`` sit in a group without weight decay; every other parameter keeps the
    group (and decay) it had."""
    cfg = _config(step_cond=True, learned_loss_weights=True, psd_fac=0.5, psd_short_n_steps=8)
    cfg["config"]["opt_conf"] = {**_muon_cosine(), "weight_decay": 0.1, "adamw_wd": 0.01}
    model = _model(cfg)
    model._trainer = SimpleNamespace(estimated_stepping_batches=37)
    for opt in (model.opt, model.configure_optimizers()["optimizer"]):
        by_id = {id(p): g for g in opt.param_groups for p in g["params"]}
        loss_weights = {id(p) for p in (model.lv, model.lv_flow, model.model.vf.step_gain)}
        assert loss_weights <= by_id.keys()
        assert all(by_id[i]["weight_decay"] == 0 for i in loss_weights)
        for p in model._opt_params:
            if id(p) not in loss_weights:   # the r2 rule: Muon on >= 2-D weights, AdamW with adamw_wd on the rest
                assert by_id[id(p)]["use_muon"] == (p.dim() >= 2)
                assert by_id[id(p)]["weight_decay"] == (0.1 if p.dim() >= 2 else 0.01)
        assert sum(len(g["params"]) for g in opt.param_groups) == len(model._opt_params)


@pytest.mark.parametrize("schedule", [{"cls": "warmup_constant", "warmup_steps": 20},   # LambdaLR, in warmup
                                      {"cls": "warmup_cosine", "total_steps": 100, "warmup_frac": 0.1}])   # nested
def test_a_checkpoint_from_before_resumes(schedule) -> None:
    """An optimizer and schedule state from before the no-decay group (the loss weights in the AdamW group) load after
    ``on_load_checkpoint``: every moment is kept, the loss weights resume without weight decay, and every group's
    learning rate goes on as the old run's."""
    cfg = _config(step_cond=True, learned_loss_weights=True, psd_fac=0.5, psd_short_n_steps=8)
    cfg["config"]["opt_conf"] = conf = {"opt": "muon", "lr": 1e-3, "scheduler": schedule, "weight_decay": 0.1,
                                        "adamw_wd": 0.01}
    model = _model(cfg)
    ps = model._opt_params
    old = BatchedMuon([{"params": [p for p in ps if p.dim() >= 2], "use_muon": True},     # muon_factory before
                       {"params": [p for p in ps if p.dim() < 2], "use_muon": False}],    # no_decay
                      **{k: v for k, v in conf.items() if k not in ("opt", "scheduler")})
    old_sched = SCHEDULERS[schedule["cls"]](old, **{k: v for k, v in schedule.items() if k != "cls"})
    for p in ps:
        p.grad = torch.randn_like(p)
    for _ in range(5):
        old.step()
        old_sched.step()
    checkpoint = {"optimizer_states": [old.state_dict()], "lr_schedulers": [old_sched.state_dict()]}
    model.on_load_checkpoint(checkpoint)
    sched = model._lr_sched["scheduler"]
    model.opt.load_state_dict(checkpoint["optimizer_states"][0])
    sched.load_state_dict(checkpoint["lr_schedulers"][0])
    moment = lambda p: "momentum_buffer" if p.dim() >= 2 else "exp_avg"   # noqa: E731
    assert all(torch.equal(model.opt.state[p][moment(p)], old.state[p][moment(p)]) for p in ps)
    assert [g["weight_decay"] for g in model.opt.param_groups] == [0.1, 0.01, 0.0]
    for opt, sc in ((old, old_sched), (model.opt, sched)):
        for _ in range(10):   # past warmup_cosine's switch to the cosine at step 10
            opt.step()
            sc.step()
    lr = [g["lr"] for g in old.param_groups]
    assert [g["lr"] for g in model.opt.param_groups] == [lr[0], lr[1], lr[1]]
