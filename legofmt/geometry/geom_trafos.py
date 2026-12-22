"""Cartesian <-> spherical conversion, rotation, the polar zoom, the map onto the cuboid and the chord through it.

```
cartesian   x = sin(theta) cos(phi),   y = sin(theta) sin(phi),   z = cos(theta)
spherical   theta = atan2(hypot(x, y), z),   phi = atan2(y, x)

rotated     about x by alpha   z' = sin(theta) sin(phi) sin(alpha) + cos(theta) cos(alpha),   theta' = acos(z')
                               y' = sin(theta) sin(phi) cos(alpha) - cos(theta) sin(alpha),   x' = x
            then about z by beta                                                             phi' = atan2(y', x') + beta

on_cuboid   x / |x|_inf * d                        onto the surface of the cuboid with half-edges d
permute     v'_i = v_order[i]                      each event's axes relabelled, e.g. a cuboid's longest edge first

zoom        theta' = mix theta + (1 - mix) pi log1p(theta / theta_s) / log1p(pi / theta_s)
local zoom  theta' = c (theta + (m - 1) theta_s atan(theta / theta_s)),   c = pi / (pi + (m - 1) theta_s atan(pi / theta_s))
```

The formulas take one tensor per component. ``GeomTrafos`` applies them to components stacked on the last dimension,
``(..., 2)`` / ``(..., 3)``, and ``to_cuboid`` only to the position half of a ``(mom, pos)`` 6-vector (the momentum
passes through).
"""

from typing import NamedTuple

import torch
import torch.nn.functional as F

from legofmt.numerics import detach_at_pole, safe_acos, safe_atan2, safe_div

# Newton steps of ``AngleZoom.inv``: rounding is reached after 5 at the recipe's zoom (theta_s 0.003, m 10, fp64) and
# after at most 10 for theta_s in [1e-5, 0.5], m in [2, 1000] and mix in [0.05, 0.9]
_NEWTON = 10


def cartesian(theta, phi):
    """Converts spherical (theta, phi) to the unit vector (x, y, z)."""
    x = torch.sin(theta) * torch.cos(phi)
    y = torch.sin(theta) * torch.sin(phi)
    z = torch.cos(theta)
    return x, y, z


def spherical(x, y, z):
    """Converts the unit vector (x, y, z) to spherical (theta, phi)."""
    x, y  = detach_at_pole(x, y)   # with grad only: the backward overflows at the pole
    theta = torch.atan2(torch.hypot(x, y), z)
    phi   = torch.atan2(y, x)
    return theta, phi


def rotated(theta, phi, alpha, beta):
    """Rotates the direction (theta, phi) about the x-axis by alpha, then about the z-axis by beta."""
    sin_t, cos_t = torch.sin(theta), torch.cos(theta)
    sin_p, cos_p = torch.sin(phi), torch.cos(phi)
    sin_a, cos_a = torch.sin(alpha), torch.cos(alpha)
    z     = sin_t * sin_p * sin_a + cos_t * cos_a   # about x by alpha
    theta = safe_acos(z)
    y     = sin_t * sin_p * cos_a - cos_t * sin_a
    x     = sin_t * cos_p
    phi   = safe_atan2(y, x) + beta                 # then about z by beta
    return theta, phi


def on_cuboid(x, d):
    """Scales the directions ``x`` onto the surface of the cuboid with half-edges ``d``: ``x / |x|_inf * d``."""
    norm = torch.abs(x).amax(-1, keepdim=True).clamp(min=1e-8)   # |x|_inf, held at 1e-8 or above
    return x / norm * d


def permute_axes(v: torch.Tensor, order: torch.Tensor) -> torch.Tensor:
    """Returns ``v`` (B, ..., 3k), 3-vectors side by side, with each event's axes in its ``order`` (B, 3):
    ``v'_i = v_order[i]``.

    ``order.argsort(dim=-1)`` relabels them back.
    """
    triples = v.reshape(len(v), -1, 3)   # each event's 3-vectors
    return torch.take_along_dim(triples, order.unsqueeze(1), dim=-1).reshape(v.shape)


class AngleZoom(NamedTuple):
    """The zoom of a polar angle ``theta``: magnifies the angles below ~``theta_s``, keeps 0 and pi.

    ```
    fwd   theta' = mix theta + (1 - mix) log1p(theta / theta_s) / k,   k = log1p(pi / theta_s) / pi
    inv   theta  = theta_s expm1(k theta')                                                         mix = 0
          theta  = theta - (fwd(theta) - theta') / (mix + (1 - mix) / (k (theta_s + theta)))       one Newton step
    ```

    With ``mag`` = m, the local zoom: magnification c m at 0, falling as 1 / (1 + (theta / theta_s)^2) to c ~ 1.

    ```
    fwd   theta' = c (theta + (m - 1) theta_s atan(theta / theta_s))
          c      = pi / (pi + (m - 1) theta_s atan(pi / theta_s))
    inv   theta  = theta - (fwd(theta) - theta') / (c (1 + (m - 1) / (1 + (theta / theta_s)^2)))   one Newton step
    ```

    With ``fn`` = "sinh", the local zoom with an inverse in closed form: its magnification is c m at 0 as well, and within
    10 % of the one above at every angle for m <= 10 (27 % at m = 30).

    ```
    fwd   theta' = pi h_m(theta / a) / h_m(pi / a),   h_m(z) = asinh(m sinh z),   a = 1.484 theta_s (m - 1) / ln m
    inv   theta  = a h_{1/m}(theta' h_m(pi / a) / pi)
    ```

    ``inv`` is in closed form for "sinh", and for mix = 0 without ``mag``; otherwise ``_NEWTON`` steps that start from
    the closed form (the local zoom: from theta' / (c m), below the root).
    """
    theta_s: float
    mix:     float = 0.0
    mag:     float | None = None
    fn:      str = "atan"

    def fwd(self, theta):
        theta_s, mix, mag, fn = self
        if mag is not None and fn == "sinh":
            a = 1.484 * theta_s * (mag - 1) / torch.log(_float64(mag))   # 1.484: closest to the atan zoom at m = 10
            return torch.pi * _asinh_sinh(theta / a, mag) / _asinh_sinh(torch.pi / a, mag)
        if mag is not None:
            c = torch.pi / (torch.pi + (mag - 1) * theta_s * torch.atan(_float64(torch.pi / theta_s)))
            return c * (theta + (mag - 1) * theta_s * torch.atan(theta / theta_s))
        k = torch.log1p(_float64(torch.pi / theta_s)) / torch.pi
        return (
            mix * theta
            + (1 - mix) * torch.log1p(theta / theta_s) / k
        )

    def inv(self, theta_z):
        theta_s, mix, mag, fn = self
        if mag is not None and fn == "sinh":
            a = 1.484 * theta_s * (mag - 1) / torch.log(_float64(mag))
            z = theta_z * _asinh_sinh(torch.pi / a, mag) / torch.pi
            return (a * _asinh_sinh(z, 1 / mag)).clamp(0.0, torch.pi)
        if mag is not None:
            c     = torch.pi / (torch.pi + (mag - 1) * theta_s * torch.atan(_float64(torch.pi / theta_s)))
            theta = theta_z / (c * mag)
            # fwd is increasing and concave here too, so the iterates rise monotonically to the root
            for _ in range(_NEWTON):
                f     = self.fwd(theta) - theta_z
                theta = (theta - f / (c * (1 + (mag - 1) / (1 + (theta / theta_s) ** 2)))).clamp(0.0, torch.pi)
            return theta
        k     = torch.log1p(_float64(torch.pi / theta_s)) / torch.pi
        theta = theta_s * torch.expm1(theta_z * k)
        # fwd is increasing and concave, so after the first step the iterates rise monotonically to the root
        for _ in range(_NEWTON if mix else 0):
            f     = self.fwd(theta) - theta_z
            theta = (theta - f / (mix + (1 - mix) / (k * (theta_s + theta)))).clamp(0.0, torch.pi)
        return theta


def polar_about(v, u):
    """Splits the unit vectors ``v`` about the unit axes ``u``.

    Returns ``(theta, perp, sin)``: the polar angle (..., 1), the part of ``v`` perpendicular to ``u`` (..., 3), and
    that part's length ``sin(theta)`` (..., 1).
    """
    cos   = (v * u).sum(-1, keepdim=True).clamp(-1.0, 1.0)
    perp  = v - cos * u
    sin   = perp.norm(dim=-1, keepdim=True)
    theta = torch.atan2(sin, cos)
    return theta, perp, sin


def from_polar_about(theta, u, perp, sin):
    """Returns the unit vectors at the polar angle ``theta`` about ``u``, in the plane of ``u`` and ``perp``."""
    return (
        torch.cos(theta) * u
        + torch.sin(theta) * perp / sin.clamp(min=1e-30)   # sin = 0: v on +-u, which the caller keeps
    )


def zoom_polar(v: torch.Tensor, u: torch.Tensor, zoom) -> torch.Tensor:
    """Applies ``zoom`` to the polar angle of the unit vectors ``v`` about the unit axes ``u`` and keeps the azimuth.

    ``zoom`` is an ``AngleZoom``'s ``fwd``, or its ``inv`` to zoom back. A bijection of the sphere that magnifies the
    deflections below ~``theta_s``; ``mix > 0`` keeps the large angles from being squeezed; ``mag``: the local zoom,
    which leaves them nearly as they are. A ``v`` on ``+-u`` is returned as it is.
    """
    theta, perp, sin = polar_about(v, u)
    out   = from_polar_about(zoom(theta), u, perp, sin)
    return torch.where(sin > 0, out, v)


def cuboid_chord(u: torch.Tensor, pos: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    """Computes the length of the line along ``u`` through a cuboid, in units of its longest edge.

    ``u`` (..., 3) is the line's unit direction. ``d`` (3,), or (..., 3) per event, are the half-edges, the longest
    one 1. ``pos`` (..., 3) is the direction the tokens store for a point ``x`` on the surface, ``normalize(x / d)``.
    Returns ``(..., 1)``.

    ```
    line       x(s) = p + s u
    per axis   it leaves through the face at  sign(u) d  after  s = (sign(u) d - p) / u    (ahead)
               and, run backwards, through   -sign(u) d  after  s = (sign(u) d + p) / u    (behind)
    chord      (nearest face ahead + nearest face behind) / 2
    ```

    Counting both sides gives the same chord whether the entry or the exit point is stored.
    """
    d      = d.to(u)
    p      = on_cuboid(pos, d)                                        # the surface point
    # an axis the line is parallel to gets 4.0, beyond any face, so it never ends the chord
    moving = torch.abs(u) > 1e-6
    ahead  = safe_div(torch.sign(u) * d - p, u, moving, otherwise=4.0)
    behind = safe_div(p + torch.sign(u) * d, u, moving, otherwise=4.0)
    chord  = (ahead.amin(-1) + behind.amin(-1)).clamp(0.0, 3.5) / 2   # 3.5: above a cube's diagonal
    return chord.unsqueeze(-1)


class GeomTrafos:
    """The coordinate maps between cartesian unit vectors and spherical (theta, phi), and onto the cuboid."""

    def to_cc(self, sph):
        """Converts spherical (theta, phi) to cartesian unit vectors: ``cartesian`` per trailing pair.

        ``(..., 2k) -> (..., 3k)``.
        """
        return _per_group(cartesian, sph, 2)

    def to_sph(self, cc):
        """Converts cartesian vectors to spherical (theta, phi): ``spherical`` per trailing triple, normalised.

        ``(..., 3k) -> (..., 2k)``.
        """
        return _per_group(spherical, cc, 3, unit=True)

    def to_cuboid(self, p_and_x, d=1.0):
        """Maps the position direction of ``p_and_x`` (..., 6) onto the surface of the cuboid with half-edges ``d``.

        ``on_cuboid`` on the position half; the momentum half passes through. ``d`` is a scalar (a cube) or the
        per-axis half-edges. With the cuboid's own half-edges it inverts the direction ``DataPrep`` stores,
        ``normalize(x / cuboid_dim)``.
        """
        return on_position(p_and_x, lambda p, x: on_cuboid(x, d))

    def rotate(self, sph, alpha, beta):
        """Rotates spherical (theta, phi) about the x-axis by alpha, then about the z-axis by beta: ``rotated``."""
        theta, phi = rotated(sph[..., 0:1], sph[..., 1:2], alpha, beta)
        return torch.cat((theta, phi), dim=-1)

    def direction_about(self, axis, theta, phi):
        """Returns the unit vectors at polar angle ``theta`` and azimuth ``phi`` about the unit vectors ``axis``.

        The direction (theta, phi) about z, rotated onto ``axis``: about x by the axis' theta, then about z by its
        phi + pi/2. One per element of ``theta``; ``axis`` broadcasts against them.
        """
        about_z, axis_theta, axis_phi = _against_axis(theta, phi, self.to_sph(axis))
        return self.to_cc(self.rotate(about_z, axis_theta, axis_phi + torch.pi / 2))


# ---- plumbing --------------------------------------------------------------------------------------------------------

def on_position(p_and_x, new_position):
    """Replaces the position half ``x`` of ``(mom, pos)`` 6-vectors by ``new_position(p, x)``; ``p`` passes through."""
    p, x = p_and_x.split(3, dim=-1)
    return torch.cat((p, new_position(p, x)), dim=-1)


def _per_group(formula, packed, n, unit=False):
    """Applies ``formula`` to each trailing group of ``n`` components of ``packed``, one tensor per component.

    The formula's ``m`` results per group are stacked the same way: ``(..., k n) -> (..., k m)``. ``unit`` normalises
    each group first. The components are handed over as views of ``packed``, not as copies: CPU's atan2 picks its
    kernel by the input's strides, so a contiguous copy can change the last bits of the result.
    """
    one    = packed.shape[-1] == n
    groups = packed if one else packed.unflatten(-1, (-1, n))
    if unit:
        groups = F.normalize(groups, dim=-1)
    out = torch.stack(formula(*groups.unbind(-1)), dim=-1)
    return out if one else out.flatten(-2, -1)


def _against_axis(theta, phi, axis_sph):
    """Stacks ``(theta, phi)`` to (..., 2) and expands the axis' spherical angles to theta's shape, each (..., 1)."""
    axis_theta, axis_phi = axis_sph.expand((*theta.shape, -1)).split(1, dim=-1)
    return torch.stack((theta, phi), dim=-1), axis_theta, axis_phi


def _asinh_sinh(z, m):
    """Returns ``asinh(m sinh(z))``. Beyond 20 it is ``z + ln m`` to rounding, and sinh would overflow in fp32."""
    core = z.clamp(-20.0, 20.0)
    return torch.asinh(m * torch.sinh(core)) + (z - core)


def _float64(v):
    """Converts the number ``v`` to a float64 tensor."""
    return torch.tensor(v, dtype=torch.float64)
