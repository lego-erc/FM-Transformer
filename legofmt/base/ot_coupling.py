"""The OT coupling of each event's base sample to its data (``model_conf.ot_coupling``; training only).

Each event's base slots are permuted onto its data slots by the assignment that minimises the summed cost

```
cost[i, j] = sum_k d_k(data_i, base_j)**2     k: the token's manifold factors
d_k        = the arc on a sphere, the Euclidean distance otherwise
```

A pair is blocked when its two slots differ in pdgid, or exactly one of them is padding. Within a species an event's
base slots are i.i.d., so permuting them leaves the base distribution as it is. ``assignment.py`` solves for the
permutation, exactly or by Sinkhorn.
"""

import torch
from flow_matching.utils.manifolds import Sphere
from torch import Tensor

from legofmt.base.assignment import BLOCKED, assign, require_lap  # noqa: F401  require_lap: temporary, for modules.py
from legofmt.data.struct import DataStruct, _F


def distance(manifold, a: Tensor, b: Tensor) -> Tensor:
    """Computes ``d_k(a, b)`` of one manifold factor: the arc on a sphere, else the Euclidean distance.

    The clamp of the cosine holds an arc at 1.4e-3 or above.

    Used for measuring how far the flow has to move a noise sample to reach a particle (``pair_cost``).
    """
    if isinstance(manifold, Sphere):
        cosine = (a * b).sum(-1).float()
        return torch.acos(cosine.clamp(-1 + 1e-6, 1 - 1e-6))
    return (a - b).norm(dim=-1).float()


def pair_cost(data: Tensor, base: Tensor, manifold) -> Tensor:
    """Computes ``cost[b, i, j] = sum_k d_k(data_i, base_j)**2`` (B, n, n) over the manifold's factors.

    Part of ``ot_couple``, which minimises it.
    """
    data_i = data.unsqueeze(2).split(manifold.ambient_dims, dim=-1)   # per factor (B, n, 1, .)
    base_j = base.unsqueeze(1).split(manifold.ambient_dims, dim=-1)   # per factor (B, 1, n, .)
    return sum(distance(mf, a, b) ** 2 for mf, a, b in zip(manifold.manifolds, data_i, base_j))


def blocked(active: Tensor, pid: Tensor) -> Tensor:
    """Returns which pairs of slots, (B, n, n) bool, must not be matched: two species, or a particle with padding.

    Part of ``ot_couple``.
    """
    return (active.unsqueeze(2) != active.unsqueeze(1)) | (pid.unsqueeze(2) != pid.unsqueeze(1))


def ot_couple(base: Tensor, ds_t: DataStruct, manifold, method: str = "exact") -> Tensor:
    """Permutes each event's base slots onto its data slots by optimal assignment.

    Used for training the flow on short paths from noise to particles (``TrainStep._paths``).

    Args:
        base:     (B, L, 7), the base sample.
        ds_t:     the batch; its tokens replace the sample on padding.
        manifold: the token's product manifold.
        method:   ``exact`` or ``sinkhorn`` (``assignment.assign``).

    Returns:
        (B, L, 7), ``base`` with each event's outgoing slots permuted.
    """
    base       = torch.where(ds_t.am.full.unsqueeze(-1), base, ds_t.f.model_in)
    base_slots = _F(base).out_cc        # (B, n, 7), a view: writing it permutes ``base``
    cost       = pair_cost(ds_t.f.out_cc, base_slots, manifold) + BLOCKED * blocked(ds_t.am.out_p, ds_t.f.out_pid)
    base_of    = assign(cost, method)   # (B, n): the base slot that each data slot takes
    permuted   = torch.take_along_dim(base_slots, base_of.unsqueeze(-1), dim=1)
    base_slots.copy_(permuted)
    return base
