"""The field's time condition, handed to the encoder's adaptive norms once per event instead of once per token.

Within an event the condition takes two values: ``c_gen`` on generated tokens, ``c_con`` on conditioning ones. The
adaptive RMSNorm / layer scale of every block maps a token's condition to a gain (``to_gamma``). In the per-event
form that map runs on the two values instead of on every token, and each token picks its gain:

```
per-event (B, 3, D) = [c_con, c_gen, sel]     sel: (B, D), sel[i] = 1 where token i of the n <= D tokens is generated
gamma_i             = to_gamma(c_gen) if sel[i] else to_gamma(c_con)
```

This saves ~10% of a training step and of a solve (plate-Si config, H100). ``per_event_gammas`` patches the norms of
an x-transformers ``Encoder`` to read the per-event form; ``per_event_condition`` builds it.

Packed rows (``packing.py``) hold several events per row, so a row has more than two conditions. Their slot form keeps
the batch's conditions in a table, and each slot picks one entry:

```
slot (1, N + S, D)  = [table, pick]     table: (N, D), the batch's conditions; pick: each of the n slots' entry, as
                                        floats on S = ceil(n / D) rows
gamma_slot          = to_gamma(table)[pick[slot]]
```
``slot_condition`` builds it; the patched norms tell it from the other forms by its single row (x has more rows).
"""

from functools import partial

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from x_transformers.x_transformers import AdaptiveLayerScale, AdaptiveRMSNorm


def per_event_gammas(attn_layers: nn.Module) -> bool:
    """Patches the adaptive norms / layer scales of ``attn_layers`` to take a per-event ``(B, 3, D)`` condition.

    Any other condition goes through the module's own forward.

    Returns:
        Whether it patched. False, with nothing patched, when ``attn_layers`` has no such module, or when something
        else would read the condition too (another ``Adaptive*`` module, an ``adaptive_mlp``).
    """
    mods = [m for m in attn_layers.modules() if isinstance(m, (AdaptiveRMSNorm, AdaptiveLayerScale))]
    other = any(type(m).__name__.startswith("Adaptive") for m in attn_layers.modules() if m not in mods)
    if not mods or other or type(getattr(attn_layers, "adaptive_mlp", nn.Identity())).__name__ != "Identity":
        return False
    for m in mods:
        m.forward = partial(_per_event_forward, m, m.forward)
    return True


def _per_event_forward(mod, orig, x, *, condition, **kwargs):
    """Applies the norm / layer scale ``mod`` with a per-event condition: each token picks one of its event's two gains.
    With the slot form on packed rows, each slot picks its entry of the table.

    A condition that is not (B, 3, D), and any condition on a sequence of 3 tokens (a per-token condition has that
    shape too), goes to ``orig``, the module's own forward.
    """
    if len(condition) == 1 < len(x):                     # the slot form
        n = x.shape[0] * x.shape[1]
        N = condition.shape[1] - -(-n // condition.shape[2])
        idx = condition[0, N:].flatten()[:n].long()
        g = mod.to_gamma(condition[0, :N])
        pick = lambda g: g.index_select(0, idx).view(*x.shape[:2], -1)
    elif condition.shape[1] != 3 or x.shape[1] == 3:
        return orig(x, condition=condition, **kwargs)
    else:
        sel = condition[:, 2, :x.shape[1]].unsqueeze(-1) > 0.5
        g = mod.to_gamma(condition[:, :2])
        pick = lambda g: torch.where(sel, g[:, 1:2], g[:, :1])
    if isinstance(mod, AdaptiveRMSNorm):  # as x-transformers' AdaptiveRMSNorm.forward
        return F.normalize(x, dim=-1) * mod.scale * (pick(g) + 1.)
    g, out = pick(torch.sigmoid(g)), mod.fn(x, **kwargs)  # as x-transformers' AdaptiveLayerScale.forward
    return out * g if isinstance(out, Tensor) else (out[0] * g, *out[1:])


def per_event_condition(cond: Tensor, c_con: Tensor, c_gen: Tensor, gen: Tensor) -> Tensor:
    """Builds the per-event condition of a sequence for the patched norms.

    Args:
        cond:  (B, n, D), the condition per token: returned as it is when the per-event form cannot hold the sequence.
        c_con: (B, 1, D), the conditioning tokens' condition.
        c_gen: (B, 1, D), the generated tokens' condition.
        gen:   (B, n) bool, the generated tokens.

    Returns:
        ``(B, 3, D) = [c_con, c_gen, sel]``; ``cond`` when ``n > D`` (the selector does not fit a row) or ``n == 3``
        (a sequence the norms could not tell from the per-event form).
    """
    n, D = gen.shape[1], c_gen.shape[-1]
    if n == 3 or n > D:
        return cond
    sel = F.pad(gen.to(c_gen.dtype), (0, D - n))
    return torch.cat((c_con, c_gen, sel.unsqueeze(1)), dim=1)


def slot_condition(table: Tensor, pick: Tensor) -> Tensor:
    """Builds the slot form of the condition of packed rows (module docstring).

    Args:
        table: (N, D), the batch's conditions.
        pick:  (n,) int, each slot's entry of ``table``; exact as floats while the table is fp32.

    Returns:
        (1, N + ceil(n / D), D).
    """
    D = table.shape[-1]
    return torch.cat((table, F.pad(pick.to(table.dtype), (0, -len(pick) % D)).view(-1, D))).unsqueeze(0)
