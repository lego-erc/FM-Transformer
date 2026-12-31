"""The cut on raw particles: the step before ``DataPrep.prep``.

```
{per_particle: {Incoming, Outgoing}, per_event}  ->  (particles, m, am, per_event)
```

A raw particle is ``[E_kin, p (3), x (3), pdgid]`` (MeV, mm). The particles of at least ``cutoff_mev`` move to the
front of their event, and NaN pads the rest.
"""

import torch
from torch import Tensor


class GetLEGOData:
    """Cuts a raw dataset, whose events are padded with NaN, at the energy ``cutoff_mev``.

    Args:
        cutoff_mev:    the energy [MeV] below which a particle is dropped.
        min_particles: an event left with at most this many particles (the incoming one counts) is dropped.
        device:        where the result goes.
        energy_kin:    cut on the kinetic energy; false (legacy): on |p|.
        dtype:         of the particles.
    """

    def __init__(self, cutoff_mev=10.0, min_particles=0, device="cpu", energy_kin=True, dtype=torch.float32):
        self.cutoff_mev    = cutoff_mev
        self.min_particles = min_particles
        self.dev           = device
        self.energy_kin    = energy_kin
        self.dtype         = dtype

    def __call__(self, data: dict) -> tuple[Tensor, Tensor, Tensor, dict]:
        """Drops the particles below ``cutoff_mev`` and the events left with at most ``min_particles`` particles.

        An event whose incoming particle is below the cutoff is dropped too.

        Used for making a dataset whose particles all fit on the models' energy scales (e.g. ``scripts/gen_data.py``).

        Args:
            data: ``{per_particle: {Incoming, Outgoing}, per_event}``: (N, 1, 8) and (N, n, 8) raw particles, and the
                per-event tensors by name.

        Returns:
            ``(particles, m, am, per_event)``: (N, 1 + n_out, 8) particles, the incoming one first and NaN as
            padding; ``m`` is 1 on the real outgoing particles, ``am`` True on every real particle.
        """
        raw       = data["per_particle"]
        particles = torch.cat((raw["Incoming"], raw["Outgoing"]), dim=-2).to(self.dtype)
        energy    = particles[..., 0] if self.energy_kin else particles[..., 1:4].norm(dim=-1)   # false: legacy

        keep              = energy >= self.cutoff_mev
        particles, n_kept = _to_front(particles, keep)
        events            = keep[:, 0] & (n_kept > self.min_particles)   # keep[:, 0]: the incoming particle's
        particles         = particles[events]
        per_event = {k: v[events].to(self.dev) for k, v in data["per_event"].items()}

        am = ~particles.isnan().any(-1)   # True on a real particle
        m  = am.long()                    # 1 on those that the flow generates:
        m[:, 0] = 0                       # all but the incoming one
        return particles.to(self.dev), m.to(self.dev), am.to(self.dev), per_event


# ---- plumbing --------------------------------------------------------------------------------------------------------

def _to_front(particles: Tensor, keep: Tensor) -> tuple[Tensor, Tensor]:
    """Returns each event's kept particles moved to its front, NaN after them, and how many there are.

    Part of ``GetLEGOData.__call__``.
    """
    n_kept = keep.sum(-1)
    most   = int(n_kept.max())
    filled = torch.arange(most, device=n_kept.device) < n_kept.unsqueeze(1)   # each event's first n_kept places
    front  = torch.full_like(particles[:, :most], torch.nan)
    front[filled] = particles[keep]   # both masks go event by event, with n_kept entries in each
    return front, n_kept
