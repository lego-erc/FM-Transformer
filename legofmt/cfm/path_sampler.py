"""The probability path the flow trains against: from a sample of the base ``s_0`` to the data ``s_1`` (``Paths``).

```
time        t = 1 - u + s/3 (sin(pi/2 u)**2 - u)     u ~ U(0, 1),  s = t_dist_scale     (SD3's mode sampling at s/3)
            t -> t ** (1/k)                          k = t_dist_shift: a uniform t gets the density k t ** (k-1)

path        x_t = exp_{x_0}(t log_{x_0}(x_1))        flow_matching's GeodesicProbPath with the CondOT schedule

sphere      v    = log_{x_0}(x_1),   th = |v|
            x_t  = cos(t th) x_0 + sin(t th) v / th
            dx_t = cos(t th) v - th sin(t th) x_0

Euclidean   x_t  = x_0 + t (x_1 - x_0)               and the latent: z_t = z_0 + t (z_1 - z_0)
            dx_t = x_1 - x_0
```

``dx_t`` is the velocity the field regresses on. The two geodesics are written out in closed form and applied factor by
factor; flow_matching's path computes ``dx_t`` by a vmap of a forward-mode jvp, which takes longer.
"""

from typing import NamedTuple

import torch
import torch.nn.functional as F
from flow_matching.path.path_sample import PathSample
from flow_matching.utils.manifolds import Euclidean, Sphere
from torch import Tensor

from legofmt.cfm.state import BatchField, State, upload
from legofmt.data.struct import DataStruct, restore_wide_cond
from legofmt.geometry.product_manifold import ProductManifold, sphere_logmap


def sd3_time(u, s):
    """Returns training times for ``u ~ U(0, 1)`` by SD3's mode sampling: for ``s > 0`` more of them near 1/2.

    ``s = 0`` is uniform. ``s`` is three times SD3's own scale.

    Used for spending more of the training on the middle of the way from noise to event (``TrainStep._sample_t``).
    """
    return 1 - u + s / 3 * (torch.sin(torch.pi / 2 * u) ** 2 - u)


def time_shift(t, k):
    """Returns ``t ** (1/k)``: k > 1 moves the times toward 1, k < 1 toward 0.

    Used for spending more of the training near the finished event, or near the noise (``TrainStep._sample_t``).
    """
    return t if k == 1.0 else t.clamp(min=0) ** (1 / k)


def _sphere_geodesic(x0, x1, t):
    """Returns the point ``x_t`` and the velocity ``dx_t`` at ``t`` of the great circle from ``x0`` to ``x1``.

    ``x_t`` is normalised, which also puts the E_dep token's (1, 1, 1) direction filler onto the sphere. For ``th = 0``
    (``x0 = x1``) the division is by the smallest normal float, which leaves ``x_t = x0``.

    Used for training the flow to generate the directions of momentum and exit point (``ProductPathSampler``).
    """
    v        = sphere_logmap(x0, x1)
    th       = v.norm(dim=-1, keepdim=True)
    not_0    = th.clamp(min=torch.finfo(th.dtype).tiny)
    phi      = t * th
    cos, sin = torch.cos(phi), torch.sin(phi)
    x_t  = F.normalize(cos * x0 + sin * v / not_0, dim=-1)
    dx_t = cos * v - th * sin * x0
    return x_t, dx_t


def _euclidean_geodesic(x0, x1, t):
    """Returns the point ``x_t`` and the velocity ``dx_t`` at ``t`` of the straight line from ``x0`` to ``x1``.

    Used for training the flow to generate energies and deposits (``ProductPathSampler``).
    """
    dx_t = x1 - x0
    return x0 + t * dx_t, dx_t


class ProductPathSampler:
    """The geodesic path on a product manifold, factor by factor."""

    def __init__(self, p_man: ProductManifold):
        self.manifold  = p_man
        self.geodesics = [_geodesic_of(man) for man in p_man.manifolds]

    def sample(self, bases, data, t):
        """Evaluates the geodesic from ``bases`` to ``data`` at time ``t``: the point ``x_t`` and its velocity ``dx_t``.

        Named as in flow_matching, whose ``PathSample`` it returns: nothing is random here.

        Used for teaching the flow the way from noise to an event's particles and deposit (``point``).

        Args:
            bases: (B, L, 7), ``x_0``.
            data:  (B, L, 7), ``x_1``.
            t:     (B,), one time per event, broadcast over the sequence.

        Returns:
            ``PathSample`` with ``x_0``, ``x_1``, ``x_t``, ``dx_t`` and ``t`` as (B, 1), the per-event form the
            field conditions on. ``x_t`` takes a conditioning token that holds several values from ``data``: the
            geodesic normalises its channels 1:4 and 4:7 as if they were directions.
        """
        t         = t.reshape(-1, 1)
        t_tokens  = t.unsqueeze(-1)   # (B, 1, 1): over the tokens and their channels
        x_t, dx_t = _per_factor(self.geodesics, self.manifold.ambient_dims, bases, data, t_tokens)
        x_t       = restore_wide_cond(x_t, data)
        return PathSample(x_1=data, x_0=bases, t=t, x_t=x_t, dx_t=dx_t)

    def point(self, s0: State, s1: State, t: Tensor) -> tuple[State, State]:
        """Returns the state, tokens and latent, at ``t`` (B, 1) on the path from ``s0`` to ``s1``, and its velocity.

        A wrapper around ``sample``, which knows the tokens alone; the latent moves on a straight line beside them.

        Used for training the flow on states between noise and event (``TrainStep._step``, ``map_targets``).
        """
        path      = self.sample(s0.x, s1.x, t.squeeze(-1))
        z_t, dz_t = _euclidean_geodesic(s0.z, s1.z, t)
        return State(path.x_t, z_t), State(path.dx_t, dz_t)


class Paths(NamedTuple):
    """A batch's training paths, one per event, and the field that learns their velocity."""
    ds_t:  DataStruct   # the batch, in the frame and units the flow learns in
    s0:    State        # the start: a sample of the base; z_0 ~ N(0, 1)
    s1:    State        # the end: the batch's tokens; the edep_ae's encoding of its E_dep layers
    field: BatchField

    def subset(self, events: Tensor) -> "Paths":
        """Returns the paths of the batch's ``events`` (indices on the CPU).

        Used for teaching the flow large steps cheaply, on a share of each batch (``TrainStep._joint_step``).
        """
        rows = upload(events, self.s0.x.device)
        return Paths(self.ds_t[rows], self.s0.at(rows), self.s1.at(rows), self.field.subset(events))


# ---- plumbing --------------------------------------------------------------------------------------------------------

def _geodesic_of(man):
    """Returns the closed-form geodesic of a ``Sphere`` or ``Euclidean`` factor.

    Part of ``ProductPathSampler.__init__``.

    Raises:
        TypeError: any other manifold.
    """
    if isinstance(man, Sphere):
        return _sphere_geodesic
    if isinstance(man, Euclidean):
        return _euclidean_geodesic
    raise TypeError(f"no closed-form geodesic for {type(man).__name__}")


def _per_factor(geodesics, dims, x0, x1, t):
    """Applies each factor's geodesic to that factor's channels (``dims``: the channels per factor).

    Returns ``(x_t, dx_t)`` with the factors' channels concatenated again.

    Part of ``ProductPathSampler.sample``.
    """
    factors   = zip(geodesics, x0.split(dims, dim=-1), x1.split(dims, dim=-1))
    x_t, dx_t = zip(*(geodesic(start, end, t) for geodesic, start, end in factors))
    return torch.cat(x_t, dim=-1), torch.cat(dx_t, dim=-1)
