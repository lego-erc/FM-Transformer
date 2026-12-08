"""The flow-map term ``L_fm``: self-distillation of the field into few-step sampling.

```
step      d = 1/n, one rung per event, uniform over n = psd_long_n_steps, 2 psd_long_n_steps, ..., psd_short_n_steps
          (powers of 2; the rung k = log2 n);   t0 ~ the grid of d in [0, 1). With psd_unlock the rungs are unlocked
          from the shortest step up (``top_rung``)
teacher   s_end from s0 = s_{t0}, without gradient:
            shortest d (the anchor)   the instantaneous velocity v(.; 0), which the velocity loss trains, solved over
                                      [t0, t0 + d] in psd_steps steps of the solvers.py method psd_method
                                      (default rk4 in 2; euler in 2 is the half steps at d = 0)
            every larger d            two half steps of the map
                                        s_mid = exp_{s0}(d/2 v(s0, t0; d/2))
                                        s_end = exp_{s_mid}(d/2 v(s_mid, t0 + d/2; d/2))
target    log_{s0}(s_end) / d          the mean velocity over the step; through the logmap, as the manifold has
                                       sphere factors
L_fm      the mean of |v(s0, t0; d) - target|**2 over the channels of the generated tokens;
          psd_cell_weights: sum_c exp(-lv_c) L_c / sum_c exp(-lv_c) over the loss cells (``loss_cells``),
          the velocity loss's weights without gradient
```

The anchor's error must stay well below the map's own. On problem 3 (2026-12) the 1/8 rung's rk4 in 2 steps is 2.5x
below it, one rk4 step only 1.3x, and the map trained on one step was 0.04 worse in Wasserstein at 4 and 8 steps. The
cell weights give the outgoing energy, 1 of the 7 channels in the plain mean, the weight the velocity loss gives it.

``s = (x, z)`` is the state of ``cfm/state.py``: the tokens and the ``edep_ae`` latent. The latent takes the same
steps (Euclidean, from ``z_{t0} = z_0 + t0 (z_1 - z_0)`` on its straight path), and its error joins the mean as K
more entries (with the cell weights: its own cell). Only the generated tokens move. The step sizes ``d = 2**-k`` are
the rungs ``k`` of a ladder.
``psd_loss`` takes the ``LEGOLtng`` as its first argument. A step that predicts in a forward of its own
(``psd_frac``) takes the teacher's part from ``ladder_targets`` and the loss from ``ladder_error``.
"""

import torch
from torch import Tensor

from legofmt.cfm.packing import Packer, upload
from legofmt.cfm.solvers import _STEPPED
from legofmt.cfm.state import LatentManifold, State, moved, no_latent, state_field
from legofmt.numerics import held


def psd_loss(lego, base: Tensor, ds_t, pdgid_idx: Tensor, model=None, z=None) -> Tensor:
    """Computes ``L_fm`` in fp32.

    The loss is ~5e-5 and bf16 autocast inflates it ~390x, so it is computed outside autocast.

    Args:
        lego:      the ``LEGOLtng``.
        base:      (B, L, 7), the batch's ``x_0``.
        ds_t:      the batch, in the frame and units of the velocity loss.
        pdgid_idx: (B, L, 1), the tokens' species indices.
        model:     the field to call; None: ``lego.model``.
        z:         ``(z_0, z_1)`` of the ``edep_ae`` latent, each (B, K), or None.

    Returns:
        The loss (a scalar).
    """
    with torch.autocast(base.device.type, enabled=False):
        z = None if z is None else tuple(a.float() for a in z)
        model = lego.model if model is None else model
        return _psd_loss_fp32(lego, base.float(), ds_t, pdgid_idx, model, z)


def ladder_targets(lego, base: Tensor, ds_t, pdgid_idx: Tensor, model, z=None) -> tuple[State, Tensor, Tensor, State]:
    """Returns each event's rung as ``(s0, t0, d, target)``: the start state, its time and step (B, 1), the target.

    In fp32 and without gradient; arguments as in ``psd_loss``. The prediction ``v(s0, t0; d)`` is the
    caller's, ``ladder_error`` its loss.
    """
    with torch.autocast(base.device.type, enabled=False):
        z = None if z is None else tuple(a.float() for a in z)
        return _rung_targets(lego, model, ds_t, pdgid_idx, base.float(), z)


def ladder_error(lego, pred: State, tgt: State, ds_t, latent: bool) -> Tensor:
    """Returns ``L_fm`` of a prediction ``pred`` against ``ladder_targets``' target, over the batch ``ds_t``'s
    generated tokens (and the latent with ``latent``): their mean, or per loss cell with ``psd_cell_weights``
    (module docstring)."""
    gen = (ds_t.m.full == 1).unsqueeze(-1) & ds_t.am.full.unsqueeze(-1)
    if not lego.rc.psd_cell_weights:
        return _mean_squared_error(pred, tgt, gen, latent=latent)
    from legofmt.main.train_step import _edep_token, loss_cells   # train_step imports this module
    cells = loss_cells((pred.x - tgt.x) ** 2, gen, _edep_token(gen) if lego.rc.edep_cell else None,
                       (pred.z - tgt.z) ** 2 if latent else None)
    w = torch.exp(-held(lego.lv, lego.lv_floor)).detach() if lego.rc.learned_loss_weights else torch.ones_like(cells)
    return (w * cells).sum() / w.sum()


def _psd_loss_fp32(lego, base: Tensor, ds_t, pdgid_idx: Tensor, model, z=None) -> Tensor:
    """Computes ``L_fm`` as the module docstring has it, on fp32 inputs; arguments as in ``psd_loss``."""
    s0, t0, d, tgt = _rung_targets(lego, model, ds_t, pdgid_idx, base, z)
    field = _ladder_inputs(lego, ds_t, pdgid_idx, model)[0]
    return ladder_error(lego, field(s0, t0, d=d), tgt, ds_t, latent=z is not None)


def _rung_targets(lego, model, ds_t, pdgid_idx: Tensor, base: Tensor, z) -> tuple[State, Tensor, Tensor, State]:
    """Draws one rung per event and returns ``(s0, t0, d, target)`` as the module docstring has them.

    The anchor's events and the others take their teachers in passes of their own, split on the CPU (no host-device
    sync). ``model`` is the batch's field: a ``Packer`` places each pass's events anew, any other field gives way to
    the plain ``lego.model`` (split mode's pieces are cut from the whole batch).
    """
    short = _rungs(lego)[1]
    with torch.no_grad():
        k_cpu  = _uniform_rung(short, len(base), top_rung(lego))
        d      = 2.0 ** -upload(k_cpu, base.device).to(base.dtype)
        t0     = (torch.rand_like(d) * (1.0 / d).round()).floor() * d              # on the grid of d
        s0     = _on_path(lego, base, ds_t, z, t0)                                 # s_{t0}
        s_end  = s0
        anchor = k_cpu.squeeze(-1) == short
        for rows, teacher in ((anchor, _anchor_end), (~anchor, _half_steps_end)):
            r_cpu = rows.nonzero().squeeze(-1)
            if r_cpu.numel():
                r = upload(r_cpu, base.device)
                sub = model.on(r_cpu) if isinstance(model, Packer) else lego.model
                field, man, gen = _ladder_inputs(lego, ds_t[r], pdgid_idx[r], sub, clone=True)
                e = teacher(lego, field, man, gen, State(s0.x[r], s0.z[r]), t0[r], d[r])
                s_end = State(s_end.x.index_copy(0, r, e.x), s_end.z.index_copy(0, r, e.z))
        tgt    = LatentManifold(lego.model.manifold).logmap(s0, s_end) / _per_event(d)
    return s0, t0, d, tgt


def _anchor_end(lego, field, man, gen: Tensor, s0: State, t0: Tensor, d: Tensor) -> State:
    """Returns the anchor's ``s_end``: the instantaneous velocity solved over [t0, t0 + d] (module docstring).

    The anchor is one rung, one ``d``: the solver's steps run on a clock ``tau`` from 0 to ``d`` that all its events
    share, and each event's ``t0`` is added inside the field.
    """
    n, step = lego.rc.psd_steps, _STEPPED[lego.rc.psd_method]
    h, zero = d[0, 0] / n, torch.zeros_like(t0)
    velocity = lambda s, tau, **_: field(s, t0 + tau, d=zero)
    s = s0
    for i in range(n):
        s = moved(gen, s, step(velocity, man, s, h * i, h * (i + 1)))
    return s


def _half_steps_end(lego, field, man, gen: Tensor, s0: State, t0: Tensor, d: Tensor) -> State:
    """Returns a larger rung's ``s_end``: two half steps of the map at d/2 (module docstring)."""
    half  = d / 2
    s_mid = moved(gen, s0, man.expmap(s0, _per_event(half) * field(s0, t0, d=half)))
    return moved(gen, s_mid, man.expmap(s_mid, _per_event(half) * field(s_mid, t0 + half, d=half)))


# ---- plumbing ------------------------------------------------------------------------------------------------------

def _ladder_inputs(lego, ds_t, pdgid_idx: Tensor, model, clone: bool = False):
    """Returns ``(field, man, gen)``: the field and the manifold's maps on a ``State``, the generated tokens (B, L, 1).

    The field is ``model`` with the batch's keyword inputs (``state_field``; ``clone`` as there).
    """
    mask = ds_t.m.full
    ckw  = dict(mask=mask, attn_mask=ds_t.am.full, types=lego.types_embd[:, :mask.shape[1]], pdgids=pdgid_idx)
    return state_field(model, ckw, clone=clone), LatentManifold(lego.model.manifold), (mask == 1).unsqueeze(-1)


def top_rung(lego) -> int:
    """Returns the rung of the longest step drawn now, ``top``: training draws the rungs top, ..., short.

    ```
    long, short = the rungs of psd_long_n_steps and psd_short_n_steps (``_rungs``)
    f     = global_step / the run's optimizer steps          (the count the LR schedule runs on)
    top   = short - floor((short - long) min(1, f / u))       u = psd_unlock: the shortest steps first
    ```
    ``long`` (every rung) in validation and without the curriculum (u = 0).
    """
    (long, short), u = _rungs(lego), lego.rc.psd_unlock
    if u <= 0 or not lego.training:
        return long
    f = lego.global_step / lego.trainer.estimated_stepping_batches
    return short - int((short - long) * min(1.0, f / u))


def _rungs(lego) -> tuple[int, int]:
    """Returns the rungs ``k = log2 n`` of the longest and the shortest step, ``n`` = psd_long_n_steps and
    psd_short_n_steps (powers of 2)."""
    return lego.rc.psd_long_n_steps.bit_length() - 1, lego.rc.psd_short_n_steps.bit_length() - 1


def _uniform_rung(short: int, n: int, top: int) -> Tensor:
    """Samples one rung ``k`` for each of ``n`` events, uniform on {top, ..., short}: (n, 1) int64, on the CPU.

    One draw of the same shape for every ``top``, so the curriculum leaves the random stream as it is.
    """
    return torch.randint(top + 1, short + 2, (n, 1)) - 1


def _on_path(lego, base: Tensor, ds_t, z, t0: Tensor) -> State:
    """Returns the state at ``t0``: the tokens on the training path, the latent on its straight path.

    The tokens' path runs from ``base`` to the data. The latent's is ``z_0 + t0 (z_1 - z_0)`` for ``z = (z_0, z_1)``;
    without a latent (``z`` None) it is the empty one (B, 0).
    """
    x_t = lego.ps.sample(base, ds_t.f.model_in.float(), t0.squeeze(-1)).x_t
    z_t = no_latent(t0) if z is None else z[0] + t0 * (z[1] - z[0])
    return State(x_t, z_t)


def _per_event(c: Tensor) -> State:
    """Returns one scalar per event ``c`` (B, 1) as a ``State``: (B, 1, 1) for the tokens, (B, 1) for the latent."""
    return State(c.unsqueeze(-1), c)


def _mean_squared_error(pred: State, tgt: State, cells: Tensor, latent: bool) -> Tensor:
    """Returns the mean of ``|pred - tgt|**2`` over the channels of the tokens ``cells`` (B, L, 1) and the latent.

    The latent's entries count only with ``latent``.
    """
    err, n = ((pred.x - tgt.x) ** 2 * cells).sum(), cells.sum() * pred.x.shape[-1]
    if latent:
        err, n = err + ((pred.z - tgt.z) ** 2).sum(), n + pred.z.numel()
    return err / n.clamp(min=1)
