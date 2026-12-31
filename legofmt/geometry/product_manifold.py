"""``ProductManifold``: one manifold per group of a token's channels.

Each factor's map is applied to its own channels of the last dimension, so the factors' ``ambient_dims`` must sum to
the number of channels. ``sphere_logmap`` and ``sphere_expmap`` replace flow_matching's ``Sphere`` methods on the
sphere factors. The path sampler on this manifold is ``cfm/path_sampler.py``.
"""

import torch
import torch.nn.functional as F
from flow_matching.utils.manifolds import Euclidean, Manifold, Sphere

from legofmt.legacy.manifold_spec import manifold_from_string


def sphere_logmap(x, y):
    """Computes ``Sphere.logmap``, the way from ``x`` to ``y`` as a tangent vector at ``x``, accurately at small angles.

    The angle is ``atan2(|u|, x.y)``, with ``u`` the part of ``y - x`` that is tangent to the sphere at ``x``.
    flow_matching's ``acos(x.y)`` keeps few digits of small angles in fp32 (median relative error 2% at 1e-3 rad, 15% at
    3e-4), the scale of one short flow-map step.

    Used for training the flow to move directions along the shortest way (e.g. ``_sphere_geodesic``).
    """
    u     = (y - x) - _dot(x, y - x) * x   # y - x, projected onto the tangent space at x
    norm  = u.norm(dim=-1, keepdim=True)
    theta = torch.atan2(norm, _dot(x, y))
    return u * (theta / norm.clamp(min=torch.finfo(norm.dtype).tiny))


def sphere_expmap(x, u):
    """Computes ``Sphere.expmap`` with the same arithmetic (bit-identical values), differentiable at ``u = 0``.

    ``u = 0`` is every conditioning token of a solve. Where ``|u|`` is below ``Sphere.EPS`` the division sees 1, so
    the unselected branch of the ``where`` carries no ``0/0`` (``norm``'s backward is 0 at a zero norm).

    Used for moving a direction by a solver step so that it stays a unit vector (``ProductManifold.expmap``).
    """
    norm       = u.norm(dim=-1, keepdim=True)
    big        = norm > Sphere.EPS[norm.dtype]
    theta      = torch.where(big, norm, 1.0)
    geodesic   = x * torch.cos(theta) + u * torch.sin(theta) / theta
    retraction = F.normalize(x + u, dim=-1)
    return torch.where(big, geodesic, retraction)


_SPHERE_MAPS = {"expmap": sphere_expmap, "logmap": sphere_logmap}   # used in place of flow_matching's Sphere methods


class ProductManifold(Manifold):
    """The product of ``manifolds``, factor i on the next ``ambient_dims[i]`` channels of the last dimension.

    A wrapper around the factors' own maps: applies each to its factor's channels. On a sphere, ``sphere_expmap`` and
    ``sphere_logmap`` take the place of flow_matching's.
    """

    def __init__(self, manifolds: list, ambient_dims: tuple):
        if len(manifolds) != len(ambient_dims):
            raise ValueError("Number of Manifolds must match ambient_dims length!")

        super().__init__()
        self.manifolds = manifolds
        self.ambient_dims = ambient_dims

    def _per_factor(self, name, *tensors):
        """Applies each factor's map ``name`` to its own channels of the ``tensors`` and concatenates the results.

        Shared by ``expmap``, ``logmap``, ``projx`` and ``proju``.
        """
        maps     = [_map_of(man, name) for man in self.manifolds]
        channels = zip(*(t.split(self.ambient_dims, dim=-1) for t in tensors))   # per factor: its own of each tensor
        return torch.cat([map_(*own) for map_, own in zip(maps, channels)], dim=-1)

    def expmap(self, x, u):
        return self._per_factor("expmap", x, u)

    def logmap(self, x, y):
        return self._per_factor("logmap", x, y)

    def projx(self, x):
        return self._per_factor("projx", x)

    def proju(self, x, u):
        return self._per_factor("proju", x, u)


_MANIFOLDS = {"euclidean": Euclidean, "sphere": Sphere}


def build_manifold(spec: list | str) -> ProductManifold:
    """Constructs the manifold of a config: one ``{name, dim}`` per factor.

    Used for letting the config say which parts of a token are directions (``_build_flow``, ``DataPrep``).
    """
    if isinstance(spec, str): return manifold_from_string(spec, ProductManifold)   # legacy
    if not isinstance(spec, list):
        raise ValueError(f"Cannot build manifold from spec: {spec!r}")
    factors = [_MANIFOLDS[p["name"].lower()]() for p in spec]
    dims    = tuple(p["dim"] for p in spec)
    return ProductManifold(factors, dims)


# ---- plumbing --------------------------------------------------------------------------------------------------------

def _map_of(man, name):
    """Returns the map ``name`` of one factor: flow_matching's, but ``sphere_expmap`` / ``sphere_logmap`` on a sphere.

    Part of ``ProductManifold._per_factor``.
    """
    if isinstance(man, Sphere) and name in _SPHERE_MAPS:
        return _SPHERE_MAPS[name]
    return getattr(man, name)


def _dot(a, b):
    """Returns the dot product of ``a`` and ``b`` over the last dimension, kept as a size-1 dimension.

    Part of ``sphere_logmap``.
    """
    return (a * b).sum(-1, keepdim=True)
