"""E_dep tokens superseded by the plain ``model_conf.edep_whiten`` (``base/edep_whiten.py``), kept so older
configs and checkpoints still run unchanged:

```
not whitened   the flow carries the deposit itself, and the base samples it as ``e_dep_max sigmoid(mu + sig z)``
options        ``edep_whiten_global: [c, s]`` uses one ``(mu, sig) = (c, s)`` for every event,
               ``edep_whiten_max_sig`` caps the unit, ``edep_whiten_feed`` writes ``(mu, log unit)`` onto the
               token's two direction channels for the network to read
```

``BaseDist`` reaches ``edep_as_deposit`` and ``whiten_legacy`` in one line each (``rc.edep_is_legacy``). Either way
``gen_base_wrapper`` returns the token in the unit the flow carries it in.
"""

import torch
from torch import Tensor, nn

from legofmt.data.struct import EDEP_TOKEN, DataStruct, _F


def edep_as_deposit(flow, x0: Tensor) -> Tensor:
    """Returns ``x0`` with the prior's E_dep sample ``z`` as a deposit ``e_dep_max sigmoid(mu + sig z)``.

    Used for starting old flows from a deposit on the scale that they were trained on (``BaseDist._sample_prior``).
    """
    mu, sig = flow.gen_base.edep_mu, flow.gen_base.edep_sig
    z  = _F(x0).edep
    x0 = x0.clone()   # z still reads the sample
    _F(x0).edep.copy_(flow.gen_base.e_dep_max * torch.sigmoid(mu + sig * z))
    return x0


def whiten_legacy(flow, f: Tensor, ds_t: DataStruct, inverse: bool = False) -> Tensor:
    """Gets each event's E_dep prior from the base head and whitens the E_dep token of ``f`` with the legacy options.

    A wrapper around ``whiten_edep_options``, which needs the prior's ``mu`` and ``sig``. Without ``edep_whiten`` it
    returns ``f`` as it is. Arguments as in ``BaseDist._whiten_edep_with_prior``.

    Used for running old flows, which carry the deposit on another scale than today's
    (``BaseDist._whiten_edep_with_prior``).
    """
    if not flow.rc.edep_whiten:
        return f
    _, mu, sig, _, _, _ = flow.run_base_head(ds_t)   # by position: a legacy head returns a plain tuple
    return whiten_edep_options(f, ds_t.m.edep == 1, mu, sig, flow.gen_base.e_dep_max, flow.rc, inverse)


def whiten_edep_options(f: Tensor, generated: Tensor, mu: Tensor, sig: Tensor, e_dep_max: float, rc,
                        inverse: bool = False) -> Tensor:
    """Whitens the E_dep token of ``f`` as ``edep_whiten.whiten_edep`` does, with the options of ``rc``.

    ``unit = min(sig, edep_whiten_max_sig)`` takes the place of ``sig`` in the map, and the no-deposit values
    (-6, -4.5, -4.4) are scaled by ``sd = sig / unit``, one prior sigma in whitened units. ``edep_whiten_global``
    replaces every event's ``(mu, sig)``. ``edep_whiten_feed`` writes ``(mu, log unit)`` onto the token's direction
    channels (``inverse``: the (1, 1, 1) filler). Arguments and result as in ``whiten_edep``; ``rc`` is the resolved
    config.

    Used for running old flows that were trained with a variant of today's deposit scale (``whiten_legacy``).
    """
    if rc.edep_whiten_global is not None:
        c, s = rc.edep_whiten_global
        mu, sig = torch.full_like(mu, c), torch.full_like(sig, s)
    unit = sig if rc.edep_whiten_max_sig is None else sig.clamp(max=rc.edep_whiten_max_sig)
    sd   = sig / unit
    e    = _F(f).edep
    if inverse:
        back = e_dep_max * torch.sigmoid(mu + unit*e)
        new  = torch.where(e <= -4.5*sd, 0.0, back)                      # below -4.5 sd: no deposit; a NaN stays NaN
    else:
        frac = (e / e_dep_max).clamp(1e-6, 1 - 1e-6)
        y    = (torch.logit(frac) - mu) / unit
        new  = torch.where(e > 0, torch.maximum(y, -4.4*sd), -6.0*sd)    # no deposit: -6 sd; a deposit: >= -4.4 sd
    f = f.clone()                              # e still reads the caller's tensor
    _F(f).edep.copy_(torch.where(generated, new, e))
    if rc.edep_whiten_feed:
        ones, token = torch.ones_like(mu), f[..., EDEP_TOKEN, 1:7]
        code = torch.cat([nn.functional.normalize(torch.stack((a, ones, 0 * ones), -1), dim=-1)
                          for a in (mu, torch.log(unit))], -1)
        token.copy_(torch.where(generated.unsqueeze(-1), torch.ones_like(token) if inverse else code, token))
    return f


# ---- temporary: old names that files still use until they change too -------------------------------------------------

class LegacyEdepToken:
    """Empty: ``LEGOLtng`` still names it among its bases."""
