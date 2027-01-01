"""One training step: its loss is a finite scalar, and the backward reaches every parameter."""

from __future__ import annotations

from unittest.mock import patch

import pytest
import torch

from legofmt.legacy.direct import LEGOLtngDirect
from legofmt.main.modules import LEGOLtng
from test_helpers import _fake_batch, _fit, _step_cond_config, _tiny_config

STEPS = {   # class, config, model_conf keys, global_step
    "direct":           (LEGOLtngDirect, _tiny_config, {}, 0),
    "velocity":         (LEGOLtng, _tiny_config, {}, 0),
    "flow_map":         (LEGOLtng, _step_cond_config, {}, 0),
    "flow_map_joint":   (LEGOLtng, _step_cond_config, {"psd_frac": 0.25}, 0),
    "flow_map_skipped": (LEGOLtng, _step_cond_config, {"psd_every": 2}, 1),
}


@pytest.mark.parametrize("learned_loss_weights", [False, True], ids=["plain", "lv"])
@pytest.mark.parametrize("cls, config, model_conf, global_step", STEPS.values(), ids=STEPS)
def test_a_training_step_reaches_every_parameter(cls, config, model_conf, global_step, learned_loss_weights) -> None:
    """DDP with ``find_unused_parameters=False`` raises on a parameter without a gradient. Two are easily left out on
    a step without the flow-map term (``psd_every``): ``step_gain``, which is in the graph only when the field is given
    a ``d``, and the term's log-variance ``lv_flow``."""
    model = _fit(cls(config(learned_loss_weights=learned_loss_weights, **model_conf)))
    with patch.object(cls, "global_step", global_step):
        loss = model._step(_fake_batch(B=16), 0)
    assert loss.dim() == 0 and torch.isfinite(loss)
    loss.backward()
    grads = {n: p.grad for n, p in model.named_parameters()}
    assert not [n for n, g in grads.items() if g is None]
    assert any(g.abs().sum() > 0 for g in grads.values())
