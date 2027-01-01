"""The flow's checkpoint, ``{"state_dict", "config"}``, at the two ends of a training run.

```
flow_checkpoint   what a run saves, from its module's weights or a Lightning checkpoint's (scripts/ckpt_to_pt.py)
continue_from     loads an earlier run's weights into a new run's model (run.resume_from)
```

``Flow``, ``LEGOLtng`` and ``GenerateOut`` load such a checkpoint as it is.
"""

import copy

import torch

from legofmt.cfm.flow import Flow
from legofmt.compat import migrate_loss_weight_keys


def flow_checkpoint(state: dict, config: dict) -> dict:
    """Returns the flow's checkpoint, from a ``LEGOLtng`` state dict: the module's own, or a Lightning checkpoint's.

    ```
    state_dict                       the field's weights: state's model.vf.* (through the compile wrapper)
    config.base_conf.base_head       state's base_head.*: the frozen head lives on the module, not on the field
    config.model_conf.loss_weights   state's lv, lv_flow: the learned loss weights
    ```

    The tensors are moved to the CPU; ``config`` is copied.

    Used for saving a flow with everything needed to generate with it (``scripts/train.py``, ``scripts/ckpt_to_pt.py``).
    """
    state        = {k: v.detach().cpu() for k, v in uncompiled_state(state).items()}
    field        = _submodule_state(state, "model.vf.")
    head         = _submodule_state(state, "base_head.")
    loss_weights = {k: state[k] for k in ("lv", "lv_flow") if k in state}

    config = copy.deepcopy(config)
    if head:
        config["base_conf"]["base_head"] = head
    if loss_weights:
        config["model_conf"]["loss_weights"] = loss_weights
    return {"state_dict": field, "config": config}


def continue_from(model, path: str) -> None:
    """Loads the weights of the checkpoint ``path`` into a freshly built ``model``, which trains on from them.

    ```
    a flow's                                  the field, the base head, the loss weights that ``model`` learns too
    a multiplicity model's, or Lightning's    the whole module; of a run.ema_decay run the trained weights
    ```

    A base head that comes along is frozen: it is the one the field was trained with, and ``setup`` fits no frozen
    head. A head that the config names (``base_conf.base_head``) stays, unless a Lightning checkpoint brings its own.

    Used for building on an earlier run instead of training from scratch (``scripts/train.py``).

    Raises:
        AssertionError: the checkpoint holds weights that ``model`` has no place for.
    """
    ckpt   = torch.load(path, map_location="cpu", weights_only=False)
    config = ckpt.get("config", {})

    # the weights: a flow's checkpoint holds the field alone
    is_whole_module = "pytorch-lightning_version" in ckpt or not isinstance(model, Flow)
    target          = model if is_whole_module else model.model.vf
    weights         = ckpt.get("current_model_state", ckpt["state_dict"])   # run.ema_decay: state_dict is the average
    keys            = target.load_state_dict(uncompiled_state(weights), strict=False)
    assert not keys.unexpected_keys, f"resume_from arch mismatch: {keys}"

    # the base head, unless the config names one: Lightning's came with the module, a flow's is in its config
    if hasattr(model, "base_head") and not model.rc.base_conf.get("base_head"):
        saved_head = config.get("base_conf", {}).get("base_head")
        if saved_head:
            model.base_head.load_state_dict(saved_head)
        came_along = saved_head or any(name.startswith("base_head.") for name in weights)
        if came_along:
            model.base_head.requires_grad_(False)

    load_loss_weights(model, config)


def load_loss_weights(model, config: dict) -> None:
    """Copies the learned loss weights in a checkpoint's ``config`` into ``model``, those that it learns too.

    Used for training on with the balance of the loss terms already learned (``LEGOLtng``, ``continue_from``).
    """
    loss_weights = migrate_loss_weight_keys(config.get("model_conf", {})).get("loss_weights", {})
    for name, value in loss_weights.items():
        own = getattr(model, name, None)
        if own is not None:
            own.data.copy_(value)


def uncompiled_state(state: dict) -> dict:
    """Returns the state dict ``state`` without the ``_orig_mod.`` that ``torch.compile`` puts into its names.

    Used for checkpoints that load whether or not the run was compiled (e.g. ``flow_checkpoint``).
    """
    return {k.replace("_orig_mod.", ""): v for k, v in state.items()}


# ---- plumbing --------------------------------------------------------------------------------------------------------

def _submodule_state(state: dict, prefix: str) -> dict:
    """Returns a submodule's state dict: the entries of ``state`` whose names begin with ``prefix``, without it.

    Part of ``flow_checkpoint``.
    """
    return {k.removeprefix(prefix): v for k, v in state.items() if k.startswith(prefix)}
