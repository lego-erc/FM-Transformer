"""The learning-rate schedules of ``opt_conf.scheduler``, as factors of a peak of 1: ``warmup_linear``, a linear warmup
then a linear decay to zero at the run's last step, and ``warmup_constant``, the warmup, the peak held, and from
``cooldown_start`` on a ``1 - sqrt`` cooldown to zero."""

import pytest
import torch

from legofmt.optimizers import build_optimizer, warmup_constant, warmup_cosine, warmup_linear


def _run(schedule, steps: int, state: dict | None = None, **args):
    """Returns the learning rate of each of the next ``steps`` steps and the schedule's state after them."""
    opt   = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
    sched = schedule(opt, **args)
    if state is not None:
        sched.load_state_dict(state)
    lr = []
    for _ in range(steps):
        lr.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    return torch.tensor(lr), sched.state_dict()


def test_linear_decays_to_zero_at_the_last_step():
    lr, _ = _run(warmup_linear, 121, total_steps=120, warmup_steps=20)
    assert lr[0] == pytest.approx(1e-3) and lr[10] == pytest.approx(1e-3 + (1 - 1e-3) / 2)
    assert lr[20] == 1.0 and lr[70] == pytest.approx(0.5)
    assert (lr[20:121].diff() < 0).all() and lr[120] == 0.0


@pytest.mark.parametrize("schedule", [warmup_cosine, warmup_constant, warmup_linear])
def test_a_run_of_one_step_has_a_schedule(schedule):
    lr, _ = _run(schedule, 1, total_steps=1)
    assert lr[0] == pytest.approx(1e-3)


def test_the_config_keyword_selects_the_schedule():
    conf = {"opt": "muon", "lr": 1.0,
            "scheduler": {"cls": "warmup_linear", "total_steps": 10, "warmup_steps": 2}}
    _, sc = build_optimizer([torch.nn.Parameter(torch.zeros(1))], conf)
    assert sc["interval"] == "step" and sc["scheduler"].lr_lambdas[0](6) == pytest.approx(0.5)


def test_constant_holds_the_peak_then_cools_down_to_zero():
    lr, _ = _run(warmup_constant, 151, warmup_steps=20, cooldown_start=100, cooldown_steps=40)
    assert lr[0] == pytest.approx(1e-3) and lr[10] == pytest.approx(1e-3 + (1 - 1e-3) / 2)
    assert lr[20:101].eq(1.0).all()
    assert lr[110] == pytest.approx(1 - 0.25 ** 0.5)
    assert (lr[100:141].diff() < 0).all() and lr[140:].eq(0.0).all()


def test_constant_without_a_cooldown_holds_the_peak():
    lr, _ = _run(warmup_constant, 1000, warmup_steps=5)
    assert lr[5:].eq(1.0).all()


def test_a_branch_resumes_the_constant_schedule_with_its_own_cooldown():
    """A cooldown branch loads the schedule state of a run without one (as ``run.resume_ckpt`` does): the step count
    comes from the checkpoint, the cooldown from the branch's own arguments."""
    _, at_50 = _run(warmup_constant, 50, warmup_steps=2)
    lr, _    = _run(warmup_constant, 11, state=at_50, warmup_steps=2, cooldown_start=50, cooldown_steps=10)
    assert lr[5] == pytest.approx(1 - 0.5 ** 0.5) and lr[10] == 0.0   # step 55, 60 of the run
