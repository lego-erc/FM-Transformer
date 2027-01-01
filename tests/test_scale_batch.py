"""``scale_batch``: a one-GPU flow config turned into the run on several GPUs, ``run.batch_scale``."""

import copy
from types import SimpleNamespace

import pytest
import torch

from legofmt.config import scale_batch
from legofmt.main.modules import LEGOLtng
from test_helpers import _tiny_config


def _cfg(**run):
    """The 280x10 scaling study's 25 EPP run, its cooldown over half the run."""
    return {"run": {"train_model": "fm", "devices": [0], "epochs": 5, "max_steps": 100270,
                    "ckpt_every_n_steps": 3200, "ema_decay": 0.9998, **run},
            "config": {"dl_conf": {"bs": 96, "len_max_tokens": 52224}, "additional": {},
                       "opt_conf": {"lr": 1e-3, "adamw_lr": 3e-3, "weight_decay": 7e-3,
                                    "scheduler": {"cls": "warmup_constant", "warmup_steps": 2000,
                                                  "cooldown_start": 50135, "cooldown_steps": 50135}}}}


@pytest.mark.parametrize("run", [{}, {"accumulate_grad_batches": 2}, {"devices": [0, 1], "batch_scale": False},
                                 {"devices": [0, 1], "train_model": "mult"}, {"devices": 1}])
def test_one_gpu_batch_scale_false_and_count_models_stay_as_they_are(run):
    cfg = _cfg(**run)
    old = copy.deepcopy(cfg)
    scale_batch(cfg)
    assert cfg == old


@pytest.mark.parametrize("devices", [[0, 1, 2, 3], 4])
def test_four_gpus_give_the_tested_recipe(devices):
    cfg = _cfg(devices=devices)
    scale_batch(cfg)
    run, dl, opt = cfg["run"], cfg["config"]["dl_conf"], cfg["config"]["opt_conf"]
    assert (dl["bs"], dl["len_max_tokens"]) == (96, 52224)
    assert opt["lr"] == pytest.approx(2e-3) and opt["adamw_lr"] == pytest.approx(6e-3) and opt["weight_decay"] == 7e-3
    assert run["max_steps"] == 31334 and run["epochs"] == 7   # 5 * 4 / 3.2 = 6.25
    assert run["ckpt_every_n_steps"] == 1000 and run["ema_decay"] == pytest.approx(0.9998 ** 3.2)
    assert opt["scheduler"] == {"cls": "warmup_constant", "warmup_steps": 625, "cooldown_start": 15667,
                                "cooldown_steps": 15667}


def test_the_number_of_gpus_changes_only_the_batch_per_gpu():
    a, b = _cfg(devices=[0], nodes=4), _cfg(devices=list(range(8)), batch_scale=4)
    scale_batch(a), scale_batch(b)
    assert b["config"]["dl_conf"]["bs"] == a["config"]["dl_conf"]["bs"] // 2
    assert a["config"]["opt_conf"] == b["config"]["opt_conf"] and a["run"]["max_steps"] == b["run"]["max_steps"]


def test_one_times_the_batch_only_splits_it():
    cfg, old = _cfg(devices=[0, 1], batch_scale=1), _cfg()
    scale_batch(cfg)
    assert cfg["config"]["dl_conf"] == {"bs": 48, "len_max_tokens": 26112}
    assert cfg["config"]["opt_conf"] == old["config"]["opt_conf"]
    assert cfg["run"]["max_steps"] == 100270 and cfg["run"]["epochs"] == 5


def test_a_default_warmup_is_scaled_too():
    cfg = _cfg(batch_scale=4)
    del cfg["config"]["opt_conf"]["scheduler"]["warmup_steps"]
    scale_batch(cfg)
    assert cfg["config"]["opt_conf"]["scheduler"]["warmup_steps"] == 625


@pytest.mark.parametrize("devices", [[0], [0, 1]])
def test_a_config_without_additional_gets_one(devices):
    """scripts/train.py reads it after ``scale_batch``, also on one GPU."""
    cfg = _cfg(devices=devices)
    del cfg["config"]["additional"]
    scale_batch(cfg)
    assert cfg["config"]["additional"] == ({} if devices == [0] else {"batch_scale": 2, "batch_split": [2, 1]})


def test_a_cooldown_needs_max_steps():
    """The epochs are rounded up: without ``max_steps`` the run would go on at LR 0 after the cooldown."""
    with pytest.raises(ValueError, match="max_steps"):
        scale_batch(_cfg(batch_scale=4, max_steps=None))


def test_every_rank_draws_its_own_noise():
    """Lightning seeds all DDP ranks alike; rank 0 keeps that seed, so a one-GPU run is unchanged."""
    model = LEGOLtng(_tiny_config())

    def draw(seed, rank):
        torch.manual_seed(seed)
        model.trainer = SimpleNamespace(global_rank=rank)
        model.on_fit_start()
        return torch.rand(1).item()

    torch.manual_seed(1)
    alone = torch.rand(1).item()
    assert draw(1, 0) == alone
    assert len({draw(seed, rank) for seed in (1, 2) for rank in range(4)}) == 8
