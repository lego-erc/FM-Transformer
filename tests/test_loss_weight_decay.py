"""``opt: muon`` leaves the learned loss weights (``lv``, ``lv_flow``) and the step gain out of weight decay, which
pulled them toward 0."""

from __future__ import annotations

from types import SimpleNamespace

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
