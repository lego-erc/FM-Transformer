"""The flow carries the E_dep token in units of the event's own prior.

```
whiten   y = (logit(E / e_dep_max) - mu) / sig      an event without deposit (E <= 0): y = _Y_NO_DEPOSIT
back     E = e_dep_max sigmoid(mu + sig y)          y <= _Y_SPLIT: E = 0
```

``E`` is the deposit as the token holds it, on the [0, 1] scale of ``data/scales.py``. ``(mu, sig)`` is the event's
E_dep prior from the frozen base head (``base_dists.py``). In this unit the prior is N(0, 1), which is what the base
samples (``GenerateBase``). So the base needs no map: only the data is whitened on its way into the flow, and the
flow's samples are mapped back on their way out.

An event without deposit has no logit, so its token gets a ``y`` of its own. A real deposit is held on the other side
of the split, at ``_Y_MIN`` or above, so it never maps back to E = 0.

A token that is not whitened, and the options on the unit, are in ``legacy/edep_token.py``.
"""

import torch
from torch import Tensor

from legofmt.data.struct import _F

_Y_NO_DEPOSIT = -6.0   # y of an event without deposit
_Y_SPLIT      = -4.5   # a y at or below it maps back to E = 0
_Y_MIN        = -4.4   # a real deposit's y is held at or above it
_FRAC_EPS     = 1e-6   # E / e_dep_max is held in [eps, 1 - eps], inside the logit's open domain


def whiten(E: Tensor, mu: Tensor, sig: Tensor, e_dep_max: float) -> Tensor:
    """Whitens a deposit ``E``: ``y = (logit(E / e_dep_max) - mu) / sig``; ``_Y_NO_DEPOSIT`` where ``E <= 0``.

    Used for making narrow peaks in the deposit wide enough for the flow to learn (``whiten_edep``).
    """
    y = (torch.logit(E / e_dep_max, eps=_FRAC_EPS) - mu) / sig
    return torch.where(E > 0, y.clamp(min=_Y_MIN), _Y_NO_DEPOSIT)


def unwhiten(y: Tensor, mu: Tensor, sig: Tensor, e_dep_max: float) -> Tensor:
    """Maps ``y`` back to a deposit: ``E = e_dep_max sigmoid(mu + sig y)``, 0 for ``y <= _Y_SPLIT``.

    Used for getting the deposit of a generated event, which the flow gives in units of the prior (``whiten_edep``).
    """
    E = e_dep_max * torch.sigmoid(mu + sig*y)
    return torch.where(y <= _Y_SPLIT, 0.0, E)   # a NaN, of a failed solve, stays NaN


def whiten_edep(f: Tensor, generated: Tensor, mu: Tensor, sig: Tensor, e_dep_max: float,
                inverse: bool = False) -> Tensor:
    """Whitens the generated E_dep tokens of ``f`` with the given prior (``inverse``: maps them back to deposits).

    A wrapper around ``whiten`` and ``unwhiten``, which hold the formulas and take the deposits alone: reads them from
    the tokens and writes the result into a copy.

    Used for changing the deposit's unit on its way into the flow and out of it (``BaseDist._whiten_edep_with_prior``).

    Args:
        f:         (B, L, D), the tokens; may carry a leading time axis.
        generated: (B,) bool, the events whose E_dep the flow generates.
        mu, sig:   (B,), each event's E_dep prior.
        e_dep_max: the deposit's cap (``base_conf.e_dep_max``), on the scale of the token before whitening.
    """
    e   = _F(f).edep
    new = unwhiten(e, mu, sig, e_dep_max) if inverse else whiten(e, mu, sig, e_dep_max)
    out = f.clone()
    _F(out).edep.copy_(torch.where(generated, new, e))
    return out
