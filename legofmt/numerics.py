"""Pointwise operations with their singular points handled, so that the formulas using them read as formulas.

Masking a result with ``torch.where`` is not enough where an operation is singular: autograd still differentiates
the masked-out branch, and an infinite slope there turns the whole gradient into NaN. The guard has to sit on the
operation's input. ``masked_mean`` guards the empty mask; ``hold_above_`` holds a learned log-variance at or above its
floor. ``ceil_div`` is the integer division that rounds up.
"""

import torch
from torch import Tensor


def safe_pow(base: Tensor, exponent) -> Tensor:
    """Computes ``base ** exponent`` autograd-safely: a ``base <= 0`` gets no gradient.

    At ``base = 0`` the slope ``exponent * base ** (exponent - 1)`` is infinite for ``exponent < 1``.

    Used for finite gradients when a direction is sampled exactly along the incoming one (``Angles.sample``).
    """
    return torch.where(base > 0, base, base.detach()) ** exponent


def safe_div(num: Tensor, den: Tensor, ok: Tensor, otherwise: float) -> Tensor:
    """Computes ``num / den`` where ``ok``, the constant ``otherwise`` elsewhere.

    Never divides by a ``den`` outside ``ok``.

    Used for finite path lengths and gradients when a particle flies parallel to a face (``exit_time``).
    """
    den = torch.where(ok, den, 1.0)
    return torch.where(ok, num / den, otherwise)


def safe_acos(x: Tensor) -> Tensor:
    """Computes acos autograd-safely: holds ``x`` inside [-1, 1] and avoids the infinite grad at +-1.

    Used for finite angles and gradients when two directions are parallel (``rotated``, ``angle_over_pi``).
    """
    x       = x.clamp(-1.0, 1.0)
    at_pole = torch.abs(x) >= 1
    return torch.acos(torch.where(at_pole, x.detach(), x))


def detach_at_pole_if_grad(x: Tensor, y: Tensor) -> tuple[Tensor, Tensor]:
    """Detaches ``(x, y)`` at the pole ``x = y = 0`` if one of them needs a gradient; else returns them as they are.

    A wrapper around ``_detach_where_pole``, which returns copies: CPU's atan2 gives a strided input other bits than its
    copy, so without grad, where nothing needs the guard, the input itself is passed on. At the pole hypot's backward is
    NaN, and within ~1e-19 of it (fp32: ``x**2 + y**2`` is subnormal) atan2's overflows.

    Used for finite gradients when a direction points along the z axis (``spherical``).
    """
    if not (x.requires_grad or y.requires_grad):
        return x, y
    return _detach_where_pole(x, y)


def safe_atan2(y: Tensor, x: Tensor) -> Tensor:
    """Computes atan2 autograd-safely: avoids a NaN grad near and at the pole ``x = y = 0``.

    Unlike ``detach_at_pole_if_grad`` it masks the pole without grad too, and so gives the same bits with and without.

    Used for finite gradients when a sampled direction points along the z axis (``rotated``).
    """
    return torch.atan2(*_detach_where_pole(y, x))


def masked_mean(x: Tensor, w: Tensor, dim=None) -> Tensor:
    """Computes the ``w``-weighted mean ``sum(w x) / sum(w)`` of ``x`` over ``dim`` (every element by default).

    ``x`` and ``w`` are broadcast against each other, and ``w`` counts once per element: a (B, L, 1) mask counts every
    channel of a token. The weight sum is held at 1 or above, so an empty mask gives 0, not NaN.

    Used for keeping padding and given tokens out of losses and metrics (e.g. ``loss_cells``).
    """
    x, w = torch.broadcast_tensors(x, w)
    return (x * w).sum(dim) / w.sum(dim).clamp(min=1)


def ceil_div(n: int, k: int) -> int:
    """Returns ``n / k``, rounded up.

    Used for having enough rows, groups or batches to hold all events (e.g. ``first_fit_decreasing``).
    """
    return -(-n // k)


def hold_above_(lv: Tensor, floor) -> Tensor:
    """Holds the log-variances ``lv`` of the loss terms at ``floor`` or above, in place, and returns them.

    A term's weight is ``exp(-lv)``, so the floor caps it. The clamp is in place and outside the graph, so ``lv`` keeps
    its gradient at the floor. A ``clamp`` in the graph has zero gradient below the floor, and a learned parameter would
    stay stuck there.

    Used for keeping any part of the loss from getting too much weight (e.g. ``TrainStep.reduce_loss``).
    """
    with torch.no_grad():
        lv.clamp_(min=floor)
    return lv


detach_at_pole = detach_at_pole_if_grad   # temporary: geometry/geom_trafos.py still uses the old name
held           = hold_above_              # temporary: cfm/flow_map.py and main/train_step.py still do


# ---- plumbing --------------------------------------------------------------------------------------------------------

def _detach_where_pole(x: Tensor, y: Tensor) -> tuple[Tensor, Tensor]:
    """Detaches ``(x, y)`` where ``x**2 + y**2`` is subnormal, with or without grad.

    Shared by ``detach_at_pole_if_grad`` and ``safe_atan2``.
    """
    pole = x**2 + y**2 < torch.finfo(x.dtype).tiny
    return torch.where(pole, x.detach(), x), torch.where(pole, y.detach(), y)
