"""The learned loss weights: one log-variance per loss cell (``lv``) and one for the flow-map term (``lv_flow``). They
start neutral, settle at the loss's scale, stop at their floor, and the optimizer leaves them out of weight decay."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from legofmt.cfm.state import State, no_latent
from legofmt.compat import migrate_loss_weight_keys
from legofmt.main.modules import LEGOLtng
from legofmt.optimizers import SCHEDULERS, BatchedMuon, muon_factory
from test_helpers import _fake_batch, _fit, _tiny_config, _twins
from test_len_buckets import _config, _model, _muon_cosine


def test_at_the_start_the_weights_change_nothing() -> None:
    """At ``lv = 0`` every weight is exp(0) = 1 and the ``+ lv`` term is 0, so ``learned_loss_weights`` cannot change
    where training starts. Not bit-exact: the weighted branch multiplies before it reduces, which reorders the
    float32 sum."""
    plain, unc = _twins(_tiny_config(learned_loss_weights=True), train=True)
    ds = _fake_batch()
    torch.manual_seed(0); l_plain = plain._step(ds, 0)
    torch.manual_seed(0); l_unc = unc._step(ds, 0)
    assert torch.allclose(l_plain, l_unc, rtol=1e-6, atol=0), \
        f"{l_plain.item()} != {l_unc.item()}"


def test_the_variances_settle_at_each_cells_loss() -> None:
    """The ``+ lv`` term drives ``exp(lv)`` to E[L], so a loss cell with a larger loss ends at a larger variance."""
    model = _fit(LEGOLtng(_tiny_config(learned_loss_weights=True)))
    ds = _fake_batch(B=8)
    opt = torch.optim.Adam([model.lv], lr=0.2)
    scales = None
    for _ in range(150):
        opt.zero_grad()
        sq = torch.zeros(8, 5, 7)
        sq[..., 0:1] = 4.0      # energy cell:    large loss
        sq[..., 1:4] = 1.0      # direction cell: medium
        sq[..., 4:7] = 0.25     # position cell:  small
        loss, _ = model.reduce_loss(State(sq, no_latent(sq)), ds)
        loss.backward()
        opt.step()
        scales = model.lv.detach().exp()
    assert model.lv.grad is not None and model.lv.grad.abs().sum() > 0
    assert scales[0] > scales[1] > scales[2], f"variances not ordered: {scales}"
    # exp(lv) lands on each cell's mean squared error
    assert torch.allclose(scales, torch.tensor([4.0, 1.0, 0.25]), rtol=0.1), scales


def test_the_floor_caps_a_weight() -> None:
    """A near-zero loss would send the weight ``exp(-lv)`` to infinity; ``max_loss_weight`` is the floor of ``lv``
    that bounds it. The floor is applied to the parameter in place, so a cell below it keeps its gradient instead of
    staying stuck there (a ``clamp`` in the graph has zero gradient below the floor)."""
    model = _fit(LEGOLtng(_tiny_config(learned_loss_weights=True, max_loss_weight=-2.0)))
    with torch.no_grad():
        model.lv.fill_(-20.0)
    sq = torch.full((8, 5, 7), 1e-8)
    loss, _ = model.reduce_loss(State(sq, no_latent(sq)), _fake_batch(B=8))
    loss.backward()
    assert torch.equal(model.lv.detach(), torch.full_like(model.lv, -2.0))
    assert (model.lv.grad != 0).all(), "a cell on the floor must keep its gradient"


# ---- in the optimizer ------------------------------------------------------------------------------------------------

def test_lv_is_1d_so_muon_skips_it() -> None:
    """``muon_factory`` routes ``ndim >= 2`` to Muon, whose Newton-Schulz step discards the magnitude: fatal for a
    log-variance, so ``lv`` stays 1-D."""
    model = LEGOLtng(_tiny_config(learned_loss_weights=True))
    assert model.lv.ndim == 1 and model.lv.numel() == 3
    # the tiny config uses schedulefree, so build a Muon the way opt: muon would
    opt = muon_factory([*model.model.parameters(), model.lv], lr=1e-3)
    muon = [gr for gr in opt.param_groups if gr.get("use_muon")]
    adamw = [gr for gr in opt.param_groups if not gr.get("use_muon")]
    assert muon and adamw, "expected both a Muon and an AdamW group"
    assert not any(p is model.lv for gr in muon for p in gr["params"]), "lv went to Muon"
    assert any(p is model.lv for gr in adamw for p in gr["params"]), "lv reached no group"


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
            if id(p) not in loss_weights:   # Muon on >= 2-D weights, AdamW with adamw_wd on the rest
                assert by_id[id(p)]["use_muon"] == (p.dim() >= 2)
                assert by_id[id(p)]["weight_decay"] == (0.1 if p.dim() >= 2 else 0.01)
        assert sum(len(g["params"]) for g in opt.param_groups) == len(model._opt_params)


@pytest.mark.parametrize("schedule", [{"cls": "warmup_constant", "warmup_steps": 20},   # LambdaLR, in warmup
                                      {"cls": "warmup_cosine", "total_steps": 100, "warmup_frac": 0.1}])   # nested
def test_an_older_checkpoint_resumes(schedule) -> None:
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


# ---- older configs ---------------------------------------------------------------------------------------------------

def test_legacy_loss_weight_keys_migrate() -> None:
    """A legacy checkpoint carries ``uncert_*`` keys and an ``lv`` table of (t bins, 3 cells). The keys are renamed,
    and the table is reduced to the three loss cells through the mean of its variances, because a converged cell
    sits at ``lv = log(L)``."""
    mc = {"uncert_weighting": True, "uncert_min": -4.0, "uncert_min_flow": -9.0,
          "uncert_bins": 2,
          "uncert_lv": {"lv": torch.tensor([1.0, 2.0, 4.0, 3.0, 2.0, 8.0]).log()}}
    out = migrate_loss_weight_keys(mc)
    assert out["learned_loss_weights"] is True
    assert out["max_loss_weight"] == -4.0 and out["max_loss_weight_flow"] == -9.0
    assert not {"uncert_bins", "uncert_lv", "uncert_weighting"} & set(out)
    assert torch.allclose(out["loss_weights"]["lv"].exp(), torch.tensor([2.0, 2.0, 6.0]))


def test_legacy_config_resolves_and_builds() -> None:
    """End to end: the legacy key ``uncert_weighting`` alone still switches the learned loss weights on, with a
    3-cell ``lv``."""
    model = LEGOLtng(_tiny_config(uncert_weighting=True, uncert_bins=16))
    assert model.rc.learned_loss_weights and model.lv.numel() == 3
