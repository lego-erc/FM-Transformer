"""What only a GPU shows: tensors that stay behind on the CPU. Skipped without a GPU."""

from __future__ import annotations

import json

import lightning as ltng
import pytest
import torch

from legofmt.main.generate import GenerateOut
from legofmt.main.modules import LEGOLtng
from test_helpers import (
    _gun_cond, _head_config, _pt_mult_config, _save_flow_ckpt, _save_mult_ckpt, write_two_dirs,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
FRAME = dict(canon_sym=True, dir_zoom=3e-3, dir_zoom_mag=10.0, dir_zoom_nucleons_max=1,
             energy_zoom=3e-3, energy_zoom_mag=10.0)


@pytest.mark.parametrize("default", ["cpu", "cuda"])
@pytest.mark.parametrize("kind", ["ar", "count_flow"])
@torch.no_grad()
def test_both_models_generate_on_the_device_their_checkpoints_were_loaded_to(tmp_path, kind: str, default: str) -> None:
    """``GenerateOut`` loads a checkpoint onto its device before it builds the model from it, so a table that the
    model makes of the checkpoint's tensors has to be there too; whatever torch's default device is."""
    flow = _save_flow_ckpt(tmp_path, **FRAME)
    mult = _save_mult_ckpt(tmp_path, _pt_mult_config(kind=kind, canon_sym=True, passthrough_head=True))
    with torch.device(default):
        sols, _, attn_mask = GenerateOut(str(flow), str(mult), device="cuda")(_gun_cond(22).cuda())
    assert sols.is_cuda and sols[attn_mask].isfinite().all()


@pytest.mark.parametrize("form", ["packed", "padded"])
def test_a_run_trains(tmp_path, form: str) -> None:
    """Lightning calls ``setup``, which fits the base head on the GPU, before it moves the model there: the frame that
    the head's batches enter is still on the CPU. Then every batch is cut to its bucket, pinned and moved."""
    padded, packed, _ = write_two_dirs(tmp_path)
    data = packed if form == "packed" else padded   # padded: a legacy file
    cfg  = _head_config(True, {"max_seq_l": 10, "ntypes": 7}, **FRAME, base_pretrain_batches=2, base_pretrain_bs=4)
    cfg["config"]["dl_conf"].update(len_buckets=[8, 10], len_mode="group")
    cfg["config"]["dl_conf"]["lds_args"]["data"] = str(data)
    cfg["config"]["additional"] = {"data_meta": json.loads((data / "meta.json").read_text())}
    model = LEGOLtng(cfg)
    ltng.Trainer(max_steps=2, accelerator="gpu", devices=1, logger=False, limit_val_batches=1, val_check_interval=1,
                 enable_checkpointing=False, enable_progress_bar=False, enable_model_summary=False).fit(model)
    assert model.global_step == 2 and all(p.isfinite().all() for p in model.parameters())
