"""Reflow's teacher, superseded by the flow-map term (``cfm/flow_map.py``).

Reflow trains the flow on pairs of a base sample and what a frozen teacher generates from it, in place of the data. A
``reflow_path`` teacher is used from step 0; ``reflow_start_epoch > 0`` makes the student's end-of-epoch snapshot the
teacher from that epoch on (self-reflow without a path, a refresh with one). Neither set: no reflow. The training-step
side is ``legacy/train_step.py``.
"""

import copy
import warnings
from pathlib import Path

import torch
from torch import nn

from legofmt.cfm.flow import Flow


def teacher_from_state(config: dict, state_dict: dict) -> nn.Module:
    """Constructs the frozen, compiled teacher (a ``Flow``) from a config and the field's state dict.

    Used for training a flow on what a trained one generates (``build_reflow_teacher``, ``refresh_teacher``).
    """
    teacher = Flow({"config": copy.deepcopy(config), "state_dict": state_dict})
    teacher.eval().requires_grad_(False)
    teacher.model = torch.compile(teacher.model, dynamic=False)
    return teacher


def build_reflow_teacher(reflow_path: str | None) -> nn.Module | None:
    """Loads the teacher from the checkpoint ``reflow_path``.

    Returns None without a path, and with a warning when the file is missing.

    Used for training a flow on what the flow of an earlier run generates (``init_reflow``).
    """
    if reflow_path is None:
        return None
    if not Path(reflow_path).is_file():
        warnings.warn(f"reflow_path={reflow_path!r} not found; reflow disabled.", stacklevel=2)
        return None
    ckpt = torch.load(reflow_path, map_location="cpu", weights_only=False)
    return teacher_from_state(ckpt["config"], ckpt["state_dict"])
