"""``EnergyProjections``: MeV <-> the model's energy scalars.

```
incoming   e     = log(E / cutoff) / log(max_energy / cutoff)           0 at the cutoff, 1 at max_energy; held in [0, 1]
           E     = cutoff (max_energy / cutoff) ** e
outgoing   E_out = cutoff (max_energy / cutoff) ** ((1 - e_out) e)      0 at the incoming energy, 1 at the cutoff
```

The outgoing scalar is that of a model without ``out_margin``; today's models have a scale of their own for it
(``data/scales.py``). The pre-token 6-column transforms (``norm_type``) are ``legacy/energy_proj.py``.
"""

import torch
from torch import Tensor

from legofmt.legacy.energy_proj import LegacyEnergyTransforms

_E_MIN = 1e-8   # [MeV]: an energy is held at or above it before its log or a division


class EnergyProjections(LegacyEnergyTransforms):
    """Converts energies between MeV and a model's incoming and outgoing scalars (module docstring).

    Args:
        norm_type:  legacy: the pre-token transform a call applies.
        cutoff_mev: the dataset's energy cutoff [MeV]: the incoming scalar is 0 there.
        max_energy: the energy at which the incoming scalar is 1 [MeV]; None: no scalars (``gen_data.py`` keeps MeV).
    """

    def __init__(self, norm_type: str | bool = "in_frac", cutoff_mev: float = 10.0, max_energy: float | None = None):
        super().__init__(norm_type)
        self.cutoff = cutoff_mev
        self.max_energy = max_energy
        self.log_range = torch.log(torch.tensor(max_energy / cutoff_mev)).item() if max_energy else None

    def to_scalar(self, mom: Tensor) -> tuple[Tensor, Tensor]:
        """Splits a momentum [MeV] into its unit direction and the incoming scalar of its magnitude.

        Used for letting the user give the incoming particle in MeV (e.g. ``GenerateOut._to_flow_scales``).
        """
        E = mom.norm(dim=-1, keepdim=True)
        return mom / E.clamp(min=_E_MIN), self.to_scalar_e(E)

    def to_scalar_e(self, e_mev: Tensor) -> Tensor:
        """Converts an energy [MeV] to the incoming scalar, held in [0, 1].

        Used for models that resolve low incoming energies as finely as high ones (e.g. ``DataPrep.norm_e``,
        ``to_scalar``).
        """
        log_ratio = torch.log(e_mev.clamp(min=_E_MIN) / self.cutoff)
        return (log_ratio / self.log_range).clamp(0.0, 1.0)

    def from_scalar(self, dir_: Tensor, e: Tensor) -> Tensor:
        """Inverts ``to_scalar``: a unit direction and the incoming scalar -> the momentum [MeV].

        Used for giving the energies of generated events in MeV, as Geant4 does (``in_energy_mev``, ``lego_eval``).
        """
        return dir_ * self._energy(e.clamp(0.0, 1.0))

    def in_energy_mev(self, dir_: Tensor, e: Tensor) -> Tensor:
        """Returns the energies [MeV], (...,), of incoming tokens: the length of ``from_scalar``'s momentum.

        ``dir_`` (..., 3) are the unit directions, ``e`` (..., 1) the incoming scalars. The energy depends on ``e``
        alone; ``dir_`` changes at most its last bits.

        Used for getting an event's energies in MeV, as all are scaled by the incoming one (``EnergyScales``).
        """
        return self.from_scalar(dir_, e).norm(dim=-1)

    def to_mev(self, e_out: Tensor, e_in: Tensor) -> Tensor:
        """Converts an outgoing scalar of a model without ``out_margin`` to MeV; ``e_in`` is its event's incoming one.

        With ``out_margin`` the outgoing scalar has another scale: ``EnergyScales.denorm_out_energy`` converts both.

        Used for giving the outgoing energies of older models in MeV (e.g. ``_balance_energy``, ``lego-macro``).
        """
        e_out, e_in = e_out.clamp(0.0, 1.0), e_in.clamp(0.0, 1.0)
        return self._energy((1 - e_out) * e_in)

    def _energy(self, e: Tensor) -> Tensor:
        """Returns the energy [MeV] of the incoming scalar ``e``. Shared by ``from_scalar`` and ``to_mev``."""
        return self.cutoff * (self.max_energy / self.cutoff) ** e
