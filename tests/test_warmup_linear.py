"""``opt_conf.scheduler.cls: warmup_linear``: a linear warmup, then a linear decay to zero at the run's last step
(decay-to-zero)."""

import pytest
import torch

from legofmt.optimizers import build_optimizer, warmup_linear


def _opt():
    return torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0)


def _lrs(opt, sched, steps):
    out = []
    for _ in range(steps):
        out.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    return torch.tensor(out)


def test_warmup_then_linear_to_zero_at_the_last_step():
    opt = _opt()
    lr = _lrs(opt, warmup_linear(opt, total_steps=120, warmup_steps=20), 121)
    assert lr[0] == pytest.approx(1e-3) and lr[10] == pytest.approx(1e-3 + (1 - 1e-3) / 2)
    assert lr[20] == 1.0 and lr[70] == pytest.approx(0.5)
    assert (lr[20:121].diff() < 0).all() and lr[120] == 0.0


def test_the_config_keyword_selects_it():
    conf = {"opt": lambda ps: torch.optim.SGD(ps, lr=1.0),
            "scheduler": {"cls": "warmup_linear", "total_steps": 10, "warmup_steps": 2}}
    _, sc = build_optimizer([torch.nn.Parameter(torch.zeros(1))], conf)
    assert sc["interval"] == "step" and sc["scheduler"].lr_lambdas[0](6) == pytest.approx(0.5)
