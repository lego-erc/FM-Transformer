"""The step size ``d`` that the midpoint solver tells a flow-map field.

The half step ``v1`` advances ``dt / 2`` and is told ``d = dt / 2``, as an Euler step is told ``d = dt``. The midpoint
velocity ``v2`` keeps ``d = 0``: it is evaluated at the midpoint but applied as a full step from ``x``, which is where
the scheme's second order comes from; ``d = dt`` would ask for the average velocity over a window shifted by half a
step. No flag is needed: a checkpoint that never trained the flow map has ``step_gain`` at its zero initialisation, so
``d`` cannot change its output.
"""

from __future__ import annotations

import torch

from legofmt.main.modules import LEGOLtng
from test_helpers import _fake_batch, _tiny_config


def _model() -> LEGOLtng:
    return LEGOLtng(_tiny_config({"step_cond": True}))


def _stage_d(method: str) -> list:
    """Returns the ``d`` that each field evaluation of a solve with step size 0.5 receives."""
    m = _model()
    seen: list = []
    m.model.register_forward_pre_hook(lambda _mod, _a, kw: seen.append(kw.get("d", None)), with_kwargs=True)
    m.eval()
    m.rc.odeint_conf.update({"method": method, "step_size": 0.5})
    m(_fake_batch())
    return seen


def test_v1_gets_half_the_step_and_v2_stays_instantaneous() -> None:
    seen = _stage_d("midpoint")
    assert len(seen) >= 2, seen
    v1_d, v2_d = seen[0], seen[1]
    assert isinstance(v1_d, torch.Tensor), f"v1 got d={v1_d!r}, want a tensor"
    assert torch.allclose(v1_d.float(), torch.tensor(0.25)), f"v1 d={v1_d}"
    assert float(v2_d) == 0.0, f"v2 must stay instantaneous, got d={v2_d!r}"


def test_euler_still_passes_the_whole_step() -> None:
    seen = _stage_d("euler")
    assert seen and isinstance(seen[0], torch.Tensor), seen
    assert torch.allclose(seen[0].float(), torch.tensor(0.5)), seen[0]
