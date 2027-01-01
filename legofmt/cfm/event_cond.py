"""The network's time condition, handed to the encoder's adaptive norms once per event instead of once per token.

Within an event the condition takes two values: ``c_con`` on conditioning tokens, ``c_gen`` on generated ones. The
adaptive RMSNorm / layer scale of every block projects a token's condition to a gain (``to_gamma``). Here the projection
runs on the few different conditions alone, and each token picks its gain. This saves ~10 % of a training step and of a
solve.

x-transformers hands its norms one tensor, ``condition``. So that tensor carries the few different conditions and, in
further rows, which of them each token takes. It has two forms, which the norms of an ``Encoder``, patched by
``patch_adaptive_norms``, tell by their shapes:

```
per-event form   (B, 3, D) = [c_con, c_gen, is_generated]
    is_generated     (B, D), 1 at each generated token of the event's n <= D tokens
    gain of token i  to_gamma(c_gen) if is_generated[i] else to_gamma(c_con)

slot form        (1, N + S, D) = [table, pick]             for packed rows, with several events per row (``packing.py``)
    table            (N, D), the batch's conditions
    pick             each of the n slots' row of the table, as floats on S = ceil(n / D) rows
    gain of slot i   to_gamma(table)[pick[i]]
```
"""

from functools import partial

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from x_transformers.x_transformers import AdaptiveLayerScale, AdaptiveRMSNorm

from legofmt.numerics import ceil_div


# ---- the per-event form ----------------------------------------------------------------------------------------------

_PER_EVENT_ROWS = 3   # c_con, c_gen, is_generated


def per_event_condition(cond: Tensor, c_con: Tensor, c_gen: Tensor, gen: Tensor) -> Tensor:
    """Builds the condition per event instead of per token: ``[c_con, c_gen, is_generated]``, (B, 3, D).

    Used for saving time in the encoder, as an event has only two conditions (``CFMTrafo_x.forward``).

    Args:
        cond:  (B, n, D), the condition per token: returned as it is when the per-event form cannot hold the sequence.
        c_con: (B, 1, D), the conditioning tokens' condition.
        c_gen: (B, 1, D), the generated tokens' condition.
        gen:   (B, n) bool, the generated tokens.

    Returns:
        (B, 3, D); ``cond`` when ``n > D`` (``is_generated`` does not fit a row) or ``n == 3`` (a condition per token
        has the per-event form's shape there).
    """
    n, D         = gen.shape[1], c_gen.shape[-1]
    is_ambiguous = n == _PER_EVENT_ROWS
    if is_ambiguous or n > D:
        return cond
    is_generated = F.pad(gen.to(c_gen.dtype), (0, D - n)).unsqueeze(1)
    return torch.cat((c_con, c_gen, is_generated), dim=1)


def _is_per_event_form(condition: Tensor, x: Tensor) -> bool:
    """Returns whether ``condition`` is in the per-event form, not one condition per token of ``x`` (B, n, D).

    Part of ``_patched_forward``.
    """
    return condition.shape[1] == _PER_EVENT_ROWS and x.shape[1] != _PER_EVENT_ROWS


def _per_event_gain(to_gain, condition: Tensor, x: Tensor) -> Tensor:
    """Returns the gain of each token of ``x`` (B, n, D) under the per-event form. Part of ``_patched_forward``."""
    c_con_gen, is_generated = condition[:, :2], condition[:, 2, :x.shape[1]]
    gain_con, gain_gen      = to_gain(c_con_gen).split(1, dim=1)
    return torch.where(is_generated.unsqueeze(-1) > 0.5, gain_gen, gain_con)


# ---- the slot form ---------------------------------------------------------------------------------------------------

def slot_condition(table: Tensor, pick: Tensor) -> Tensor:
    """Builds the condition of packed rows: the table of the batch's conditions, then each slot's row in it.

    Used for saving time in the encoder also where events share a row (``CFMTrafo_x._packed``).

    Args:
        table: (N, D), the batch's conditions.
        pick:  (n,) int, each slot's row of ``table``; exact as floats while the table is fp32.

    Returns:
        (1, N + S, D), ``S = ceil(n / D)``.
    """
    D         = table.shape[-1]
    to_fill   = -len(pick) % D   # up to a whole number of rows
    pick_rows = F.pad(pick.to(table.dtype), (0, to_fill)).unflatten(0, (-1, D))
    return torch.cat((table, pick_rows)).unsqueeze(0)


def _is_slot_form(condition: Tensor, x: Tensor) -> bool:
    """Returns whether ``condition`` is in the slot form: its batch size is 1, that of the packed rows ``x`` at least 2.

    Part of ``_patched_forward``.
    """
    return len(condition) == 1 and len(x) > 1


def _slot_gain(to_gain, condition: Tensor, x: Tensor) -> Tensor:
    """Returns the gain of each slot of ``x`` (R, L, D) under the slot form. Part of ``_patched_forward``."""
    n_slots = x.shape[0] * x.shape[1]
    S       = ceil_div(n_slots, condition.shape[-1])
    table   = condition[0, :-S]
    pick    = condition[0, -S:].flatten()[:n_slots].long()
    return to_gain(table).index_select(0, pick).unflatten(0, x.shape[:2])


# ---- the patched norms -----------------------------------------------------------------------------------------------

def patch_adaptive_norms(attn_layers: nn.Module) -> bool:
    """Patches the adaptive norms / layer scales of ``attn_layers`` to take a condition in either form.

    Any other condition goes through the module's own forward.

    Used for saving about 10 % of the time of training and of generation (``CFMTrafo_x.__init__``).

    Returns:
        Whether it patched. False, with nothing patched, when ``attn_layers`` has no such module, or when something
        else would read the condition too (another ``Adaptive*`` module, an ``adaptive_mlp``).
    """
    adaptive    = [m for m in attn_layers.modules() if type(m).__name__.startswith("Adaptive")]
    known       = [m for m in adaptive if isinstance(m, (AdaptiveRMSNorm, AdaptiveLayerScale))]
    mlp         = getattr(attn_layers, "adaptive_mlp", nn.Identity())   # an older x-transformers has none
    has_unknown = len(known) < len(adaptive)
    has_mlp     = type(mlp).__name__ != "Identity"                      # its own Identity, or torch's
    if not known or has_unknown or has_mlp:
        return False
    for m in known:
        m.forward = partial(_patched_forward, m, m.forward)
    return True


def _patched_forward(mod, orig, x, *, condition, **kwargs):
    """Applies the norm / layer scale ``mod`` to ``x`` with a condition in either form.

    It is the forward that ``patch_adaptive_norms`` gives ``mod``. Any other condition goes to ``orig``, the module's
    own.
    """
    if _is_slot_form(condition, x):
        gain_of = _slot_gain
    elif _is_per_event_form(condition, x):
        gain_of = _per_event_gain
    else:
        return orig(x, condition=condition, **kwargs)

    if isinstance(mod, AdaptiveRMSNorm):   # as x-transformers' AdaptiveRMSNorm.forward
        gain = gain_of(mod.to_gamma, condition, x)
        return F.normalize(x, dim=-1) * mod.scale * (gain + 1.0)
    gain = gain_of(lambda c: torch.sigmoid(mod.to_gamma(c)), condition, x)   # as its AdaptiveLayerScale.forward
    out  = mod.fn(x, **kwargs)
    if isinstance(out, Tensor):
        return out * gain
    first, *rest = out
    return (first * gain, *rest)
