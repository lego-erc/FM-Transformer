"""The flow-map loss ``L_fm``: self-distillation of the field into few-step sampling.

A flow-map field (``step_cond``) is told a step size ``d``: ``v(s, t; d)`` is the mean velocity over [t, t + d], so one
Euler step of ``d`` lands where the ODE does, and ``v(s, t; 0)`` is the instantaneous velocity. The loss teaches it the
steps ``d = 2**-k`` from its own shorter steps:

```
step      one rung k per event, uniform between the longest step 1 / psd_long_n_steps and the shortest one
          1 / psd_short_n_steps;   t_start ~ the grid of d in [0, 1). With psd_unlock the rungs are unlocked from
          the shortest step up (``longest_rung``)
teacher   s_end: the state at t_start + d, solved without gradient (ode.py) from s_start, the path's state at t_start.
          The solver depends on the step:
            the shortest (the anchor)   psd_steps steps of psd_method (default 2 of rk4) with v(.; 0), which the
                                        velocity loss trains
            a longer one                2 Euler steps of the map, with v(.; d/2)
target    log_{s_start}(s_end) / d     the mean velocity over the step; through the logmap, as the manifold has
                                       sphere factors
L_fm      the mean of |v(s_start, t_start; d) - target|**2 over the channels of the generated tokens and the latent;
          psd_cell_weights: sum_c exp(-lv_c) L_c / sum_c exp(-lv_c) over the loss cells (loss.py),
          the velocity loss's weights without gradient
```

The anchor's error must stay well below the map's own: for a step of 1/8 two rk4 steps are accurate enough, one is not.
The cell weights give the outgoing energy, 1 of the 7 channels in the plain mean, the weight the velocity loss gives it.

``lego`` is the ``LEGOLtng`` (``main/modules.py``). Besides the flow, the functions read its path sampler ``ps``, its
loss weights (``lv``, ``lv_floor``), and for ``psd_unlock`` its ``global_step`` and ``trainer``.
"""

import torch
from torch import Tensor

from legofmt.cfm.loss import generated_mask, loss_cells
from legofmt.cfm.ode import integrate
from legofmt.cfm.path_sampler import Paths
from legofmt.cfm.state import BatchField, State, StateManifold, upload
from legofmt.data.struct import DataStruct
from legofmt.numerics import hold_above_


def flow_map_loss(lego, paths: Paths) -> Tensor:
    """Computes ``L_fm`` of the ``LEGOLtng`` ``lego`` on a batch's paths, in fp32.

    Compares the field's prediction for the steps that ``map_targets`` samples with their targets (``map_loss``). The
    loss is ~5e-5 and bf16 autocast inflates it ~390x, so it is computed outside autocast.

    Used for training the flow to generate events in few solver steps (``TrainStep._step``).
    """
    with torch.autocast(paths.s0.x.device.type, enabled=False):
        s_start, t_start, d, target = map_targets(lego, paths)
        return map_loss(lego, paths.field(s_start, t_start, d=d), target, paths.ds_t)


@torch.no_grad()
def map_targets(lego, paths: Paths) -> tuple[State, Tensor, Tensor, State]:
    """Samples one step per event and computes its target, the mean velocity over the step, in fp32.

    In training with ``psd_frac`` the prediction shares the velocity loss's forward: ``TrainStep._joint_step`` then
    calls this and ``map_loss`` itself.

    Used for teaching the flow where a large step has to land (``flow_map_loss``, ``TrainStep._joint_step``).

    Returns:
        ``(s_start, t_start, d, target)``: the start state, its time and step (B, 1), and the target of
        ``v(s_start, t_start; d)``.
    """
    device  = paths.s0.x.device
    k_short = rung(lego.rc.psd_short_n_steps)
    with torch.autocast(device.type, enabled=False):
        k          = torch.randint(longest_rung(lego), k_short + 1, (len(paths.ds_t), 1))   # uniform, on the CPU
        is_anchor  = k.squeeze(-1) == k_short
        n_steps    = upload(2 ** k, device).float()                                # of size d over [0, 1]
        d          = 1.0 / n_steps
        t_start    = torch.floor(torch.rand_like(d) * n_steps) * d                 # one of the times 0, d, .. 1 - d
        s_start, _ = lego.ps.point(paths.s0.float(), paths.s1.float(), t_start)    # on the paths
        s_end      = _solve_with_teacher(lego, paths.field, s_start, t_start, d, is_anchor)
        target     = StateManifold(lego.model.manifold).logmap(s_start, s_end) / d
        return s_start, t_start, d, target


def _solve_with_teacher(lego, field: BatchField, s_start: State, t_start: Tensor, d: Tensor,
                        is_anchor: Tensor) -> State:
    """Returns the state that the teacher reaches from ``s_start`` after each event's step, at ``t_start + d``.

    The shortest steps (``is_anchor``) are solved with the instantaneous velocity, the longer ones with two Euler steps
    of the map, each on their own events alone. ``is_anchor`` (B,) is on the CPU, which saves a host-device sync.

    Part of ``map_targets``.
    """
    rc      = lego.rc
    man     = StateManifold(lego.model.manifold)
    anchors = is_anchor.nonzero().squeeze(-1)
    others  = (~is_anchor).nonzero().squeeze(-1)
    s_end   = s_start
    if len(anchors):   # the ODE
        rows      = upload(anchors, t_start.device)
        sub_field = field.subset(anchors)
        times     = _step_times(t_start[rows], d[rows], rc.psd_steps)
        solved    = integrate(sub_field.instantaneous, man, s_start.at(rows), times, rc.psd_method, sub_field.gen)
        s_end     = s_end.put(rows, solved)
    if len(others):    # two steps of the map
        rows      = upload(others, t_start.device)
        sub_field = field.subset(others)
        times     = _step_times(t_start[rows], d[rows], 2)
        solved    = integrate(sub_field, man, s_start.at(rows), times, "euler", sub_field.gen)
        s_end     = s_end.put(rows, solved)
    return s_end


def _step_times(t_start: Tensor, d: Tensor, n: int) -> list[Tensor]:
    """Returns the ``n + 1`` times of ``n`` equal steps over the step ``d`` from ``t_start`` on.

    Part of ``_solve_with_teacher``.
    """
    return [t_start + d * i / n for i in range(n + 1)]


def map_loss(lego, pred: State, target: State, ds_t: DataStruct) -> Tensor:
    """Returns ``L_fm`` of a prediction against its target (``map_targets``), over the batch ``ds_t``.

    ```
    the mean over the generated tokens and the latent, or with psd_cell_weights
    sum_c w_c L_c / sum_c w_c     over the loss cells c;  w_c = exp(-lv_c), or 1 without learned_loss_weights
    ```

    Used for making a large step land where smaller ones do (``flow_map_loss``, ``TrainStep._joint_step``).
    """
    sq = (pred - target) ** 2
    if not lego.rc.psd_cell_weights:
        return _mean_over_generated(sq, ds_t)

    cells = loss_cells(sq, ds_t, lego.rc.edep_cell)
    if lego.rc.learned_loss_weights:
        lv      = hold_above_(lego.lv, lego.lv_floor)   # clamps the parameter itself at its floor, in place
        weights = torch.exp(-lv).detach()
    else:
        weights = torch.ones_like(cells)
    return (weights * cells).sum() / weights.sum()


def _mean_over_generated(sq: State, ds_t: DataStruct) -> Tensor:
    """Returns the mean of ``sq`` over the channels of the generated tokens and the latent. Part of ``map_loss``."""
    gen   = generated_mask(ds_t)
    total = (sq.x * gen).sum() + sq.z.sum()
    count = gen.sum() * sq.x.shape[-1] + sq.z.numel()
    return total / count.clamp(min=1)


# ---- the rungs k, steps 2**-k ----------------------------------------------------------------------------------------

def rung(n_steps: int) -> int:
    """Returns the rung ``k = log2 n`` of the step ``1 / n``; ``n`` is a power of 2.

    Shared by ``map_targets`` and ``longest_rung``.
    """
    return n_steps.bit_length() - 1


def longest_rung(lego) -> int:
    """Returns the rung of the longest step sampled now; training samples the rungs from it to the shortest step's.

    ```
    k_long, k_short = the rungs of psd_long_n_steps and psd_short_n_steps
    progress = global_step / the run's optimizer steps              (the count the LR schedule runs on)
    unlocked = floor((k_short - k_long) min(1, progress / psd_unlock))
    k_now    = k_short - unlocked                                   the shortest steps first
    ```

    In validation and without the curriculum (``psd_unlock`` 0) it is ``k_long``: every rung.

    Used for teaching the short steps first, as the longer ones are learned from them (e.g. ``map_targets``).
    """
    k_long, k_short = rung(lego.rc.psd_long_n_steps), rung(lego.rc.psd_short_n_steps)
    if lego.rc.psd_unlock <= 0 or not lego.training:
        return k_long
    progress = lego.global_step / lego.trainer.estimated_stepping_batches
    unlocked = int((k_short - k_long) * min(1.0, progress / lego.rc.psd_unlock))
    return k_short - unlocked
