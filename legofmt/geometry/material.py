"""A material's two length scales, from its density ``rho`` [g/cm3], atomic number ``Z`` and mass number ``A``.

```
X0        = 716.4 A / (Z (Z + 1) log(287 / sqrt(Z)))  g/cm2      the radiation length (Dahl's fit)
lambda_I  = 35 A**(1/3)                               g/cm2      the nuclear interaction length (PDG approximation)
in mm     = 10 [g/cm2] / rho
```

The geometry encoder measures a layer's thickness in both (``cfm/geom_encoder.py``); the base head reads
``Size * Density / X0`` (``base/interface.py``).
"""

import torch
from torch import Tensor


def radiation_length_gcm2(Z: Tensor, A: Tensor) -> Tensor:
    """Computes the radiation length (Dahl's fit), in g/cm2.

    Used for giving the networks a thickness that means the same in every material (e.g. ``BaseDist._head_cont``).
    """
    return 716.4 * A / (Z * (Z + 1) * torch.log(287.0 / torch.sqrt(Z)))


def radiation_length_mm(rho: Tensor, Z: Tensor, A: Tensor) -> Tensor:
    """Computes the radiation length in mm: wraps ``radiation_length_gcm2`` and divides by the density ``rho``.

    Used for giving the flow a layer thickness that means the same in every material (``layer_features``).
    """
    return radiation_length_gcm2(Z, A) / rho * 10.0


def interaction_length_mm(rho: Tensor, A: Tensor) -> Tensor:
    """Computes the nuclear interaction length ``lambda_I`` (PDG approximation), in mm.

    Used for telling the flow how likely nuclear interactions are in each layer of a target (``layer_features``).
    """
    return 35.0 * A ** (1.0 / 3.0) / rho * 10.0


# temporary: base/interface.py and cfm/geom_encoder.py still use the old names
x0_gcm2, x0_mm, lambda_mm = radiation_length_gcm2, radiation_length_mm, interaction_length_mm
