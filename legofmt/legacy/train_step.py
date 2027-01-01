"""Training-step paths that are not the recipe's, kept so that older configs and checkpoints still run unchanged:

```
inverse events   ``mask_conf.p_forward < 1``: per event a coin flip generates the incoming particle from the
                 outgoing set instead (``sample_mask``)
t distribution   ``t_dist: sm_norm`` (logit-normal, ``sample_t_options``)
reflow           what a frozen teacher generates from the base sample is the target, not the data (``reflow.py``)
overflow_delta   an outgoing energy of exactly 0 (the particle keeps the full incoming energy) and an E_dep of
                 exactly 0 (no deposit) move to ``-overflow_delta``, outside [0, 1] (``shift_overflow_targets``)
```

Every function takes the ``LEGOLtng``; it and ``TrainStep`` (``_paths``, ``_sample_t``) reach each in one line.
``LEGOLtngDirect`` (``legacy/direct.py``) reuses ``sample_mask`` and ``generate_with_teacher``.
"""

from dataclasses import replace

import torch
from torch import Tensor

from legofmt.cfm.project_model import uncompiled
from legofmt.data.struct import DataStruct, _F
from legofmt.legacy.reflow import build_reflow_teacher, teacher_from_state


def shift_overflow_targets(lego, ds_t: DataStruct) -> DataStruct:
    """Returns a copy of the batch with its exact zeros at ``-overflow_delta``, outside [0, 1].

    The zeros are an outgoing energy 0 on a real outgoing token, and an E_dep 0.

    Used for generating energy losses and deposits of exactly zero, not just close to it (``TrainStep._paths``).
    """
    f = ds_t.f.full.clone()
    out_e, edep = _F(f).out_energy, _F(f).edep
    out_e.masked_fill_((out_e == 0) & ds_t.am.out_p.bool(), -lego.rc.overflow_delta)
    edep.masked_fill_(edep == 0, -lego.rc.overflow_delta)
    return ds_t.replace(f=f)


@torch.no_grad()
def sample_mask(lego, ds_t: DataStruct) -> Tensor:
    """Samples each event's mask (B, L): the data's with probability ``mask_conf.p_forward``, else its inverse.

    The inverse mask generates the incoming particle from the outgoing set and E_dep; the conditioning scalar
    tokens stay conditioning tokens. Without ``mask_conf`` every event keeps the data's mask.

    Used for training a flow that can also infer the incoming particle from the outgoing ones (``TrainStep._paths``).
    """
    if not lego.rc.mask_conf:
        return ds_t.m.full
    fwd = ds_t.m.full
    inv = (fwd == 0) & (ds_t.am.full == 1)
    inv[:, :lego.rc.n_prefix] = 0  # the conditioning scalar tokens stay conditioning tokens
    pick = torch.rand(fwd.shape[0], device=fwd.device) < lego.rc.mask_conf.get("p_forward", 0.5)
    return torch.where(pick.unsqueeze(-1), fwd, inv)


def sample_t_options(lego, ds_t: DataStruct) -> Tensor:
    """Samples each event's time ``t`` (B,) for a ``t_dist`` other than ``sd3``; ``_sample_t`` then shifts it.

    ```
    sm_norm   t = sigmoid(t_dist_scale z),   z ~ N(0, 1)      (logit-normal)
    ```

    Part of ``TrainStep._sample_t``.

    Raises:
        ValueError: an unknown ``t_dist``.
    """
    if lego.rc.t_dist == "sm_norm":
        return torch.sigmoid(lego.rc.t_dist_scale * torch.randn_like(ds_t.f.d))
    raise ValueError(f"unknown t_dist: {lego.rc.t_dist!r}")


# ---- reflow ----------------------------------------------------------------------------------------------------------

def init_reflow(lego) -> None:
    """Sets ``reflow_teacher`` to the ``reflow_path`` teacher, or to None without a path.

    It is set past ``nn.Module``'s registration: the teacher is no submodule, so it is in no state dict and DDP
    does not see it.

    Part of ``LEGOLtng.__init__``.
    """
    object.__setattr__(lego, "reflow_teacher", build_reflow_teacher(lego.rc.reflow_path))


@torch.no_grad()
def refresh_teacher(lego) -> None:
    """Makes the student's snapshot the teacher from ``reflow_start_epoch`` on (self-reflow, or a refresh).

    Used for letting a flow learn from its own earlier state (``LEGOLtng.on_train_epoch_end``).
    """
    start = lego.rc.reflow_start_epoch
    if start <= 0 or lego.current_epoch + 1 < start:
        return
    vf = uncompiled(lego.model).vf
    if lego.reflow_teacher is None:  # self-reflow: teacher = snapshot of the student
        teacher = teacher_from_state(lego.rc.config, vf.state_dict())
        object.__setattr__(lego, "reflow_teacher", teacher.to(lego.device))
    else:  # refresh: teacher = last epoch's student
        uncompiled(lego.reflow_teacher.model).vf.load_state_dict(vf.state_dict())
    if lego.rc.edep_whiten:   # the student's prior too: the field carries the E_dep in its units
        lego.reflow_teacher.base_head.load_state_dict(lego.base_head.state_dict())


@torch.no_grad()
def reflow_coupling(lego, ds_t: DataStruct, base: Tensor) -> DataStruct:
    """Replaces the batch's target by what the teacher generates from ``base``, on the steps reflow fires.

    Reflow fires on every ``reflow_every``-th training step of a model that has a teacher.

    Used for training a flow that needs fewer solver steps, with a trained one as its teacher (``TrainStep._paths``).
    """
    if lego.reflow_teacher is None or not lego.training or lego.global_step % lego.rc.reflow_every != 0:
        return ds_t
    tgt = generate_with_teacher(lego, ds_t, base, **lego.rc.reflow_kwargs)
    return ds_t.replace(f=torch.cat((tgt, ds_t.f.pdgids), dim=-1))


@torch.no_grad()
def generate_with_teacher(lego, ds_t: DataStruct, base: Tensor, **solve_kwargs) -> Tensor:
    """Returns what the reflow teacher generates from the sample ``base``, with the data on the conditioning tokens.

    The prefix tokens keep the data in every channel but the energy: the E_dep token is generated, but its
    direction channels hold the (1, 1, 1) filler, and what the teacher makes of them would be an off-manifold target.

    Used for training on what a trained flow generates instead of the data (``reflow_coupling``, ``LEGOLtngDirect``).
    """
    teacher    = lego.reflow_teacher
    teacher.rc = replace(teacher.rc, pdgid_is_idx=lego.rc.pdgid_is_idx)   # reads the species as the student does
    tgt = teacher.solve(ds_t, x_init=base, **solve_kwargs)
    tgt = torch.where((ds_t.m.full == 1).unsqueeze(-1), tgt, ds_t.f.model_in)
    tgt[:, :lego.rc.n_prefix, 1:] = ds_t.f.non_cc[..., 1:]
    return tgt
