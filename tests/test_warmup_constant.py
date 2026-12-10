"""``opt_conf.scheduler.cls: warmup_constant``: a linear warmup, the peak LR held, and from ``cooldown_start`` on a
``1 - sqrt`` cooldown to zero (warmup-stable-decay)."""

import pytest
import torch

from legofmt.optimizers import warmup_constant


def _opt():
    return torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0)


def _lrs(opt, sched, steps):
    out = []
    for _ in range(steps):
        out.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    return torch.tensor(out)


def test_warmup_then_constant_then_one_minus_sqrt_to_zero():
    opt = _opt()
    lr = _lrs(opt, warmup_constant(opt, warmup_steps=20, cooldown_start=100, cooldown_steps=40), 151)
    assert lr[0] == pytest.approx(1e-3) and lr[10] == pytest.approx(1e-3 + (1 - 1e-3) / 2)
    assert lr[20:101].eq(1.0).all()
    assert lr[110] == pytest.approx(1 - 0.25 ** 0.5)
    assert (lr[100:141].diff() < 0).all() and lr[140:].eq(0.0).all()


def test_without_a_cooldown_the_peak_holds():
    opt = _opt()
    assert _lrs(opt, warmup_constant(opt, warmup_steps=5), 1000)[5:].eq(1.0).all()


def test_a_branch_resumes_the_constant_schedule_with_its_own_cooldown():
    """A cooldown branch loads the schedule state of a run without one (as ``run.resume_ckpt`` does): the step count
    comes from the checkpoint, the cooldown from the branch's own arguments."""
    opt = _opt()
    run = warmup_constant(opt, warmup_steps=2)
    _lrs(opt, run, 50)
    opt_b = _opt()
    branch = warmup_constant(opt_b, warmup_steps=2, cooldown_start=50, cooldown_steps=10)
    branch.load_state_dict(run.state_dict())
    lr = _lrs(opt_b, branch, 11)
    assert lr[5] == pytest.approx(1 - 0.5 ** 0.5) and lr[10] == 0.0   # step 55, 60 of the run
