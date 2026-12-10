"""A flow run's checkpoints: ``flow_checkpoint`` (scripts/train.py's .pt, scripts/ckpt_to_pt.py), a base head shared
from a file (``base_conf.base_head``), and the Lightning checkpoints of a run with a weight EMA (``run.ema_decay``)."""

import json

import lightning as ltng
import pytest
import torch
from lightning.pytorch.callbacks import EMAWeightAveraging, LambdaCallback, ModelCheckpoint

from test_base_head_lik import _config as _lik_config, _shaken
from test_helpers import _tiny_config, write_two_dirs
from legofmt.main.modules import LEGOLtng, flow_checkpoint


def _same(a: dict, b: dict) -> bool:
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def test_flow_checkpoint_is_the_field_with_its_head_and_loss_weights_in_the_config():
    cfg = _lik_config()
    cfg["config"]["model_conf"]["learned_loss_weights"] = True
    m = _shaken(LEGOLtng(cfg))
    pt = flow_checkpoint(m.state_dict(), m.rc.config)
    vf = m.model.vf.state_dict()
    assert _same(pt["state_dict"], vf)
    assert _same(pt["config"]["base_conf"]["base_head"], m.base_head.state_dict())
    assert torch.equal(pt["config"]["model_conf"]["loss_weights"]["lv"], m.lv.detach())
    compiled = {"model._orig_mod." + k[6:] if k.startswith("model.") else k: v for k, v in m.state_dict().items()}
    assert _same(flow_checkpoint(compiled, m.rc.config)["state_dict"], vf)   # through torch.compile's wrapper
    assert _same(LEGOLtng(pt).model.vf.state_dict(), vf)


@pytest.mark.parametrize("as_flow", [False, True], ids=["head", "flow_checkpoint"])
def test_a_base_head_loads_frozen_from_a_file(tmp_path, as_flow):
    """``base_conf.base_head`` names a file: a head's state dict, or a flow checkpoint whose config carries one."""
    m = _shaken(LEGOLtng(_lik_config()))
    f = tmp_path / "head.pt"
    torch.save(flow_checkpoint(m.state_dict(), m.rc.config) if as_flow else m.base_head.state_dict(), f)
    shared = LEGOLtng(_lik_config(base_head=str(f)))
    assert not any(p.requires_grad for p in shared.base_head.parameters())
    assert _same(shared.base_head.state_dict(), m.base_head.state_dict())


def _model(pk) -> LEGOLtng:
    cfg = _tiny_config(model_args={"max_seq_l": 10})   # write_two_dirs' L with 4 conditioning scalars
    cfg["config"]["dl_conf"]["lds_args"]["data"] = str(pk)
    cfg["config"]["additional"] = {"data_meta": json.loads((pk / "meta.json").read_text())}
    cfg["config"]["opt_conf"] = {"opt": "muon", "lr": 1e-2, "adamw_lr": 1e-3,
                                 "scheduler": {"cls": "warmup_constant", "warmup_steps": 2}}
    torch.manual_seed(0)
    return LEGOLtng(cfg)


def _trainer(steps, *callbacks) -> ltng.Trainer:
    return ltng.Trainer(max_steps=steps, accelerator="cpu", logger=False, limit_val_batches=0,
                        callbacks=list(callbacks), enable_progress_bar=False, enable_model_summary=False)


@pytest.fixture(scope="module")
def ema_run(tmp_path_factory):
    """Trains 4 steps with a weight EMA and a checkpoint every 2, as scripts/train.py sets them up for
    ``run.ema_decay`` and ``run.ckpt_every_n_steps``; returns the data, the module, its trained weights, the step-4
    checkpoint."""
    tmp = tmp_path_factory.mktemp("ema")
    _, pk, _ = write_two_dirs(tmp)
    m, trained = _model(pk), {}
    _trainer(4, ModelCheckpoint(dirpath=tmp / "ck", save_top_k=-1, every_n_train_steps=2, filename="{epoch}-{step}"),
             LambdaCallback(on_train_end=lambda _, mod: trained.update(
                 {k: v.detach().clone() for k, v in mod.state_dict().items()})),
             EMAWeightAveraging(decay=0.5)).fit(m)
    return pk, m, trained, next((tmp / "ck").glob("*step=4.ckpt"))


def test_ema_checkpoints_hold_the_average_and_the_trained_weights(ema_run):
    """A checkpoint holds the average as ``state_dict`` and the trained weights as ``current_model_state``, and the
    config: either turns into the flow's checkpoint by itself. Fit leaves the average in the module; the trained
    weights are taken before (the callback ahead of the EMA's)."""
    _, m, trained, path = ema_run
    ck = torch.load(path, map_location="cpu", weights_only=False)
    avg = flow_checkpoint(ck["state_dict"], ck["legofmt_config"])["state_dict"]
    raw = flow_checkpoint(ck["current_model_state"], ck["legofmt_config"])["state_dict"]
    assert _same(avg, m.model.vf.state_dict())
    assert _same(raw, flow_checkpoint(trained, m.rc.config)["state_dict"])
    assert not _same(raw, avg)


def test_a_run_without_ema_resumes_the_trained_weights(ema_run):
    """Resumed without an EMA (a cooldown branch without one), the run continues from the trained weights, not from
    the average that Lightning would load; the checkpoint loads as Lightning loads it (``weights_only``)."""
    pk, _, trained, path = ema_run
    m = _model(pk)
    _trainer(4).fit(m, ckpt_path=path)   # nothing left to train: the restored weights
    assert _same(flow_checkpoint(m.state_dict(), m.rc.config)["state_dict"],
                 flow_checkpoint(trained, m.rc.config)["state_dict"])
