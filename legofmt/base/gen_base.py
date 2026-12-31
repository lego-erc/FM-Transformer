"""The sampler of the flow's base: how ``x_0`` is sampled, the state that the flow starts from.

```
energy     u = Energy(s, q).sample(z)                 an outgoing particle's energy scalar
momentum   w = Angles(kappa, pw).sample(z)            theta / pi, its angle to the incoming momentum; azimuth uniform
position   w = Angles(kappa, pw).sample(z)            the same about the incoming position
E_dep      z                                          the event's deposit, in units of its prior
```

``z ~ N(0, 1)``, an independent one for every sampled value; the distributions are ``base_dists.py``. Their parameters
are the config's constants (``base_conf.sm_scale``, ``base_conf.kappa``) until the base head sets them for a batch,
per outgoing slot (``BaseDist._set_prior``).

This file samples with the options of ``configs/fm_default.yaml``, the recipe: ``scale_dist: sm_norm``,
``base_dist: poles``, ``bs_frac: 0``, and ``tanh_theta`` with the exponent ``pw``, which only a base head sets. Every
other option is ``legacy/gen_base.py``.
"""

import torch
import torch.nn.functional as F

from legofmt import rng as R
from legofmt.base.base_dists import Angles, Energy
from legofmt.data.struct import _F
from legofmt.geometry.geom_trafos import GeomTrafos
from legofmt.legacy.gen_base import LegacySampler

_GEOM = GeomTrafos()


def sample_directions(angles, axis, noise, stream=0):
    """Samples unit directions about ``axis``.

    The polar angle to the axis is ``theta = pi w`` with ``w`` sampled from ``angles``; the azimuth ``phi`` is uniform.

    Used for starting the flow from directions and exit points near the incoming particle's (``GenerateBase``).

    Args:
        angles: the distribution of ``w`` (``Angles``).
        axis:   (..., 3), unit vectors that broadcast against the noise: (B, 1, 3) is one axis per event.
        noise:  the noise source (``rng.Noise``), one value per direction.
        stream: the id of the place in the code that samples, for keyed noise (``rng.py``): ``theta`` reads ``stream``,
            ``phi`` reads ``stream + 1``.

    Returns:
        Unit vectors ``(*noise.shape, 3)``.
    """
    theta = torch.pi * angles.sample(noise.normal(stream).to(axis))
    phi   = 2 * torch.pi * noise.uniform(stream + 1).to(theta)
    return _GEOM.direction_about(axis, theta, phi)


class GenerateBase(LegacySampler):
    """The sampler of ``x_0`` for a batch.

    Holds the distributions' parameters that ``BaseDist._set_prior`` wrote for the last batch; ``lego_eval`` and
    ``BaseDist._whiten_edep_with_prior`` read ``edep_mu`` / ``edep_sig`` back.
    """

    def __init__(self, config: dict):
        base_conf = config.get("base_conf") or {}
        super().__init__(base_conf)   # the options: scale_dist, base_dist, tanh_theta, bs_frac
        self.e_dep_max = base_conf.get("e_dep_max", 1.)
        self.sm_scale  = base_conf.get("sm_scale", 0.5)   # energy s
        self.sm_pow    = 1.0                              # energy q
        self.kappa     = base_conf.get("kappa", 10.0)     # angles kappa
        self.ang_pow   = None                             # angles pw: only a base head sets it
        self.edep_mu   = 0.0                              # E_dep mu
        self.edep_sig  = 1.0                              # E_dep sig

    def __call__(self, ds_t, rng=None):
        """Samples ``x_0`` for a batch.

        Copies the batch's tokens and writes a sample on the E_dep token and on every outgoing slot. The other tokens
        (the conditioning scalar tokens and the incoming token) keep the data's values.

        Used for making the noise that the flow turns into events (``BaseDist._sample_prior``).

        Args:
            ds_t: the batch (``DataStruct``).
            rng:  keys the noise on the event and on an outgoing slot's (species, rank) (``legofmt.rng.EventRNG``);
                None: torch's noise.

        Returns:
            ``x_0`` (B, L, 7).
        """
        if not self.is_recipe(): return super().__call__(ds_t, rng)   # legacy: every other option
        f      = ds_t.f
        energy = Energy(self.sm_scale, self.sm_pow)
        angles = Angles(self.kappa, self.ang_pow)
        # an event's two axes, for all its slots, (B, 1, 3). direction_about normalises both; in_mom is normalised here
        # too only to keep every sample the same to the last bit
        in_mom = F.normalize(f.in_mom, dim=-1).unsqueeze(1)
        in_pos = f.in_pos.unsqueeze(1)
        slot_noise  = R.Noise.per_slot(f.out_pid, rng)
        event_noise = R.Noise(f.edep.shape, f.edep.device, rng)

        x0 = _F(f.model_in.clone())   # the order of these lines decides which of torch's random numbers each one gets
        x0.out_energy[:] = energy.sample(slot_noise.normal(R.BASE_E))
        x0.out_pos[:]    = sample_directions(angles, in_pos, slot_noise, R.BASE_POS)
        x0.out_mom[:]    = sample_directions(angles, in_mom, slot_noise, R.BASE_MOM)
        x0.edep[:]       = event_noise.normal(R.EDEP)
        return x0.full
