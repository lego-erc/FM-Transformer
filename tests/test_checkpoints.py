"""A flow run's checkpoints: ``flow_checkpoint`` (scripts/train.py's .pt, scripts/ckpt_to_pt.py)."""

import torch

from test_base_head_lik import _config as _lik_config, _shaken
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
