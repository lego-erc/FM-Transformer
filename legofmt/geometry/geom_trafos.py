"""Cartesian <-> spherical conversion, rotation, the map onto the cuboid and the chord through it.

```
cartesian   x = sin(theta) cos(phi),   y = sin(theta) sin(phi),   z = cos(theta)
spherical   theta = atan2(hypot(x, y), z),   phi = atan2(y, x)

rotated     about x by alpha   z' = sin(theta) sin(phi) sin(alpha) + cos(theta) cos(alpha),   theta' = acos(z')
                               y' = sin(theta) sin(phi) cos(alpha) - cos(theta) sin(alpha),   x' = x
            then about z by beta                                                             phi' = atan2(y', x') + beta

on_cuboid   x / |x|_inf * d                        onto the surface of the cuboid with half-edges d
permute     v'_i = v_order[i]                      each event's axes relabelled, e.g. a cuboid's longest edge first
```

``cartesian``, ``spherical`` and ``rotated`` take one tensor per component; ``GeomTrafos`` applies them to components
stacked on the last dimension, ``(..., 2)`` / ``(..., 3)``. The other formulas take stacked 3-vectors.
"""

import torch
import torch.nn.functional as F

from legofmt.geometry.raytracing_proj import exit_time
from legofmt.geometry.zoom import build_zoom as AngleZoom, zoom_polar  # noqa: F401  temporary: norm.py, modules.py
from legofmt.numerics import detach_at_pole_if_grad, safe_acos, safe_atan2

_MAX_CHORD = 3.5   # cuboid_chord: above a cube's diagonal, in units of the longest half-edge


def cartesian(theta, phi):
    """Converts spherical (theta, phi) to the unit vector (x, y, z).

    Used for starting the flow from directions that its prior samples as angles (``GeomTrafos.to_cc``).
    """
    x = torch.sin(theta) * torch.cos(phi)
    y = torch.sin(theta) * torch.sin(phi)
    z = torch.cos(theta)
    return x, y, z


def spherical(x, y, z):
    """Converts the unit vector (x, y, z) to spherical (theta, phi).

    Used for measuring directions by angles, as the prior and the metrics do (``GeomTrafos.to_sph``).
    """
    x, y  = detach_at_pole_if_grad(x, y)   # with grad only: the backward overflows at the pole
    theta = torch.atan2(torch.hypot(x, y), z)
    phi   = torch.atan2(y, x)
    return theta, phi


def rotated(theta, phi, alpha, beta):
    """Rotates the direction (theta, phi) about the x-axis by alpha, then about the z-axis by beta.

    Used for starting the flow from directions near the incoming particle's (``GeomTrafos.rotate``).
    """
    sin_t, cos_t = torch.sin(theta), torch.cos(theta)
    sin_p, cos_p = torch.sin(phi), torch.cos(phi)
    sin_a, cos_a = torch.sin(alpha), torch.cos(alpha)
    # about x by alpha
    z = sin_t * sin_p * sin_a + cos_t * cos_a
    y = sin_t * sin_p * cos_a - cos_t * sin_a
    x = sin_t * cos_p
    # back to angles, then about z by beta
    theta = safe_acos(z)
    phi   = safe_atan2(y, x) + beta
    return theta, phi


def on_cuboid(x, d):
    """Maps the directions ``x`` that the tokens store onto the surface of the cuboid with half-edges ``d``.

    ``x / |x|_inf * d`` undoes ``normalize(p / d)``, the direction stored for a point ``p`` on the surface. Unless the
    cuboid is a cube, ``p`` does not lie along ``x``.

    Used for getting a position back, as the tokens store only its direction (e.g. ``DataPrep.decode``).
    """
    norm = torch.abs(x).amax(-1, keepdim=True).clamp(min=1e-8)   # |x|_inf, held at 1e-8 or above
    return x / norm * d


def permute_axes(v: torch.Tensor, order: torch.Tensor) -> torch.Tensor:
    """Relabels each event's axes by its ``order`` (B, 3): ``v'_i = v_order[i]``.

    ``v`` is (B, ..., 3k), 3-vectors side by side. ``order.argsort(dim=-1)`` relabels them back.

    Used for letting the models learn each cuboid in one orientation only (e.g. ``GenerateOut``).
    """
    triples = v.unflatten(-1, (-1, 3)).flatten(1, -2)   # each event's 3-vectors
    return torch.take_along_dim(triples, order.unsqueeze(1), dim=-1).reshape(v.shape)


def longest_first(size: torch.Tensor) -> torch.Tensor:
    """Returns the order (B, 3) of the axes in which the edges ``size`` (B, 3) run longest first (``permute_axes``).

    Used for choosing the one orientation in which the models know a cuboid (e.g. ``GenerateOut``).
    """
    return size.argsort(dim=-1, descending=True, stable=True)


def cuboid_chord(mom: torch.Tensor, pos: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    """Computes the length of the line along ``mom`` through a cuboid, in units of the cuboid's longest edge.

    ``mom`` (..., 3) is the line's unit direction. ``pos`` (..., 3) is the direction the tokens store for a point ``x``
    where the line crosses the surface, ``normalize(x / d)``. ``d`` (3,), or (..., 3) per event, are the half-edges, the
    longest one 1. Returns ``(..., 1)``.

    ```
    ahead    from x to where the line leaves the cuboid     exit_time along mom
    behind   from x back to where it enters it              exit_time along -mom
    chord    (ahead + behind) / 2                           the two are in units of the longest half-edge
    ```

    Counting both sides gives the same chord whether the entry or the exit point is stored.

    Used for letting the prior depend on how much material the incoming particle has to cross (``BaseDist._head_cont``).
    """
    d      = d.to(mom)
    x      = on_cuboid(pos, d)
    ahead  = exit_time(mom, x, d)
    behind = exit_time(-mom, x, d)
    return (ahead + behind).clamp(0.0, _MAX_CHORD) / 2


class GeomTrafos:
    """The coordinate maps between cartesian unit vectors and spherical (theta, phi), and onto the cuboid.

    A wrapper around ``cartesian``, ``spherical`` and ``rotated``, for components stacked on the last dimension, and
    around ``on_cuboid``, for the position half of a ``(mom, pos)`` 6-vector.
    """

    def to_cc(self, sph):
        """Converts the pairs (theta, phi) on the last dimension to unit vectors: ``(..., 2k) -> (..., 3k)``.

        A wrapper around ``cartesian``, which takes theta and phi as two tensors.

        Used for converting directions as one tensor, the way the tokens hold them (e.g. ``direction_about``).
        """
        return _per_group(cartesian, sph, 2)

    def to_sph(self, cc):
        """Converts the vectors on the last dimension to pairs (theta, phi): ``(..., 3k) -> (..., 2k)``.

        A wrapper around ``spherical``, which takes x, y and z of unit vectors as three tensors. ``cc`` need not be
        normalised: this does it first.

        Used for converting directions as one tensor, the way the tokens hold them (e.g. ``direction_about``).
        """
        return _per_group(spherical, cc, 3, unit=True)

    def to_cuboid(self, p_and_x, d=1.0):
        """Maps the position direction of ``p_and_x`` (..., 6) onto the surface of the cuboid with half-edges ``d``.

        A wrapper around ``on_cuboid`` for a ``(mom, pos)`` 6-vector: the momentum passes through. ``d`` is a scalar (a
        cube) or the per-axis half-edges. With the cuboid's own half-edges it inverts the direction ``DataPrep`` stores,
        ``normalize(x / cuboid_dim)``.

        Used for giving a network or a plot points on a surface, not directions (``InvModel``, ``CornerHist``).
        """
        p, x = p_and_x.split(3, dim=-1)
        return torch.cat((p, on_cuboid(x, d)), dim=-1)

    def rotate(self, sph, alpha, beta):
        """Rotates the pair (theta, phi) on the last dimension about x by ``alpha``, then about z by ``beta``.

        A wrapper around ``rotated``, which takes theta and phi as two tensors. ``alpha`` and ``beta`` are (..., 1).

        Used for rotating directions held as one tensor of angles (e.g. ``direction_about``).
        """
        theta, phi = rotated(sph[..., 0:1], sph[..., 1:2], alpha, beta)
        return torch.cat((theta, phi), dim=-1)

    def direction_about(self, axis, theta, phi):
        """Returns the unit vectors at polar angle ``theta`` and azimuth ``phi`` about the unit vectors ``axis``.

        The direction (theta, phi) about z, rotated onto ``axis``: about x by the axis' theta, then about z by its
        phi + pi/2. One per element of ``theta``; ``axis`` broadcasts against them.

        Used for starting the flow near the incoming particle's direction and exit point (``sample_directions``).
        """
        about_z = torch.stack((theta, phi), dim=-1)
        axis_theta, axis_phi = self.to_sph(axis).split(1, dim=-1)
        about_axis = self.rotate(about_z, alpha=axis_theta, beta=axis_phi + torch.pi / 2)
        return self.to_cc(about_axis)


# ---- plumbing --------------------------------------------------------------------------------------------------------

def _per_group(formula, packed, n, unit=False):
    """Applies ``formula`` to each trailing group of ``n`` components of ``packed``, one tensor per component.

    The formula's ``m`` results per group are stacked the same way: ``(..., k n) -> (..., k m)``; k is 2 for a token's
    momentum and position directions. ``unit`` normalises each group first. The components are handed over as views with
    a stride of ``n``, not as copies: CPU's atan2 picks its kernel by the input's strides, so a contiguous copy can
    change the last bits of the result.

    Shared by ``GeomTrafos.to_cc`` and ``GeomTrafos.to_sph``.
    """
    groups = packed.unflatten(-1, (-1, n))
    if unit:
        groups = F.normalize(groups, dim=-1)
    components = groups.unbind(-1)
    return torch.stack(formula(*components), dim=-1).flatten(-2, -1)
