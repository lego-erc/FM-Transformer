"""Energy scales superseded by those of ``data/scales.py``, kept so that older checkpoints and datasets
still run.

```
hand-set margins   the cap ``E_in + margin(species)`` of an E_dep token on the margin scale, for a checkpoint without
                   ``model_conf.edep_excess_mev`` (the training data's own largest excess)
hand-set excess    the same for a token on the layer scale (``EnergyScales.clamp_edep``)
pole at the cap    the margin scale's logit diverges at the cap, and ``u = 1`` lies 1e-3 MeV below it: a checkpoint
                   without ``model_conf.edep_cap_odds``
log outgoing       ``e = 1 - log(e_out / cutoff) / log(e_in / cutoff)``: the outgoing energy of a model without
                   ``model_conf.out_margin``, and what the older datasets store
```
"""

import torch
from torch import Tensor

# How much more than E_in an event can deposit [MeV], per incoming species, set by hand, for checkpoints without
# ``model_conf.edep_excess_mev``. e+: annihilation; pions: absorption releases the rest mass; neutrons: binding, 3e-5 of
# events by up to 4.6 MeV. One table for each scale that the E_dep token can be on.

# The margin scale. Pions: up to +178 MeV in the stack data. A species not listed gets the widest margin.
HAND_SET_EXCESS_MARGIN_SCALE = {11: 0.0, -11: 1.022, 22: 0.0, 2212: 0.0, 2112: 10.0, 211: 200.0, -211: 200.0}

# The layer scale. Pions: up to +142.5 MeV (pi-) in the plate data. A species not listed has no cap.
HAND_SET_EXCESS_LAYER_SCALE = {11: 0.0, -11: 1.022, 22: 0.0, 2212: 0.0, 2112: 10.0, 211: 150.0, -211: 150.0}


def margin_logit_pole_at_cap(cap: Tensor, e_min: float) -> tuple[Tensor, Tensor, Tensor]:
    """Returns ``(pole, z_lo, z_hi)`` of E_dep's margin scale for a checkpoint without ``model_conf.edep_cap_odds``.

    ```
    pole = cap,   z_lo = log(e_min / cap),   z_hi = log(cap / 1e-3 MeV)      u = 1 at 1e-3 MeV below the cap
    ```

    Used for running old models, whose scale differs for deposits near the maximum (``EnergyScales._margin_scale``).
    """
    return cap, torch.log(e_min / cap), torch.log(cap / 1e-3)


def norm_out_energy_log(e_out: Tensor, e_in: Tensor, cutoff: float) -> Tensor:
    """Converts the outgoing energy from MeV to the log scale, held in [0, 1]: 0 from ``e_in`` on, 1 at the cutoff.

    ```
    e = 1 - log(e_out / cutoff) / log(e_in / cutoff)
    ```

    ``e_in`` [MeV] broadcasts against ``e_out``.

    Used for running old models, which cap the outgoing energies at the incoming one (``EnergyScales.norm_out_energy``).
    """
    ratio = torch.log(e_out.clamp(min=1e-8) / cutoff) / torch.log(e_in.clamp(min=1e-8) / cutoff).clamp(min=1e-6)
    return 1 - ratio.clamp(0, 1)


def denorm_out_energy_log(e: Tensor, e_in: Tensor, cutoff: float) -> Tensor:
    """Inverts ``norm_out_energy_log``: ``e_out = cutoff (e_in / cutoff)**(1 - e)`` [MeV], ``e`` held in [0, 1].

    Used for reading the outgoing energies of old models in MeV (``EnergyScales.denorm_out_energy``).
    """
    return cutoff * (e_in / cutoff) ** (1 - e.clamp(0.0, 1.0))
