"""The zooms: monotone maps of [0, pi] onto itself that spread out the small angles, and the small energy losses.

```
LogZoom      theta' = mix theta + (1 - mix) log1p(theta / theta_s) / k       magnifies below ~0.5 rad, squeezes the rest
AtanZoom     theta' = c (theta + (m - 1) theta_s atan(theta / theta_s))      m-fold near 0, the rest nearly as it is
SinhZoom     theta' = pi h_m(theta / width) / h_m(pi / width)                AtanZoom's slope to 10 % (m <= 10), with an
             h_m(z) = asinh(m sinh z),   width: a few theta_s                inverse in closed form
EnergyZoom   u'     = zoom(pi u) / pi                                        one of them on an energy scalar in [0, 1]
```

``build_zoom`` constructs the zoom that a config names, ``zoom_polar`` applies it to unit vectors about an axis. The
flow learns in zoomed coordinates (``cfm/frame.py``).
"""

from typing import NamedTuple

import torch

# Newton steps of an inverse: rounding is reached after 5 at the recipe's zoom (theta_s 0.003, m 10, fp64) and after at
# most 10 for theta_s in [1e-5, 0.5], m in [2, 1000] and mix in [0.05, 0.9]
_NEWTON = 10
_ATAN_FIT = 1.484   # in SinhZoom's width: the value that brings it closest to AtanZoom at m = 10


class LogZoom:
    """The log zoom: nearly linear in the angle below ``theta_s`` [rad], logarithmic far above it.

    ``mix > 0`` limits how far the large angles are squeezed: the derivative stays above ``mix``.

    ```
    fwd         theta' = mix theta + (1 - mix) log1p(theta / theta_s) / k,   k = log1p(pi / theta_s) / pi
    derivative  mix + (1 - mix) / (k (theta_s + theta))
    inv         theta  = theta_s expm1(k theta')                         mix = 0; else Newton's method from there
    ```
    """

    def __init__(self, theta_s: float, mix: float = 0.0):
        self.theta_s, self.mix = theta_s, mix
        # temporary, here and below: no .item(), as norm.py and modules.py still build zooms in compiled code
        self.k = torch.log1p(_float64(torch.pi / theta_s)) / torch.pi

    def fwd(self, theta):
        return self.mix * theta + (1 - self.mix) * torch.log1p(theta / self.theta_s) / self.k

    def derivative(self, theta):
        return self.mix + (1 - self.mix) / (self.k * (self.theta_s + theta))

    def inv(self, theta_z):
        theta = self.theta_s * torch.expm1(self.k * theta_z)
        return _newton(self, theta_z, theta) if self.mix else theta


class AtanZoom:
    """The local zoom: magnifies the angles below ~``theta_s`` ``m``-fold and leaves the large ones nearly as they are.

    ```
    fwd         theta' = c (theta + (m - 1) theta_s atan(theta / theta_s))
                c      = pi / (pi + (m - 1) theta_s atan(pi / theta_s))
    derivative  c (1 + (m - 1) / (1 + (theta / theta_s)**2))             c m at 0, c ~ 1 beyond ~3 sqrt(m) theta_s
    inv         Newton's method from theta' / (c m), below the root
    ```
    """

    def __init__(self, theta_s: float, m: float):
        self.theta_s, self.m = theta_s, m
        at_pi  = torch.pi + (m - 1) * theta_s * torch.atan(_float64(torch.pi / theta_s))   # what c scales to pi
        self.c = torch.pi / at_pi   # temporary: no .item()

    def fwd(self, theta):
        return self.c * (theta + (self.m - 1) * self.theta_s * torch.atan(theta / self.theta_s))

    def derivative(self, theta):
        return self.c * (1 + (self.m - 1) / (1 + (theta / self.theta_s) ** 2))

    def inv(self, theta_z):
        return _newton(self, theta_z, theta_z / (self.c * self.m))


class SinhZoom:
    """The local zoom with an inverse in closed form.

    Its derivative is ``AtanZoom``'s c m at 0, and within 10 % of it at every angle for m <= 10 (27 % at m = 30).

    ```
    fwd     theta' = pi h_m(theta / width) / h_m(pi / width),   h_m(z) = asinh(m sinh z)
            width  = 1.484 theta_s (m - 1) / ln m
    inv     theta  = width h_{1/m}(theta' h_m(pi / width) / pi)
    ```
    """

    def __init__(self, theta_s: float, m: float):
        width = _ATAN_FIT * theta_s * (m - 1) / torch.log(_float64(m))
        h_pi  = _asinh_sinh(torch.pi / width, m)   # h_m(pi / width)
        self.m, self.width, self.h_pi = m, width, h_pi   # temporary: no .item()

    def fwd(self, theta):
        return torch.pi * _asinh_sinh(theta / self.width, self.m) / self.h_pi

    def inv(self, theta_z):
        theta = self.width * _asinh_sinh(theta_z * self.h_pi / torch.pi, 1 / self.m)
        return theta.clamp(0.0, torch.pi)


class EnergyZoom(NamedTuple):
    """A wrapper around an angle's ``zoom`` for an energy scalar: ``u' = zoom(pi u) / pi``, magnified at ``u = 0``."""
    zoom: AtanZoom | SinhZoom

    def fwd(self, u):
        return self.zoom.fwd(torch.pi * u) / torch.pi

    def inv(self, u):
        return self.zoom.inv(torch.pi * u) / torch.pi


def build_zoom(theta_s: float, mix: float = 0.0, mag: float | None = None, fn: str = "atan"):
    """Constructs the zoom that a config names: with a magnification ``mag`` the local one, else the log zoom.

    ``fn`` is the local zoom's function, "atan" or "sinh", and ``mix`` the log zoom's linear share.

    Used for generating small deflections and energy losses accurately, as in thin targets (``Frame``).
    """
    if mag is None:
        return LogZoom(theta_s, mix)
    LocalZoom = {"atan": AtanZoom, "sinh": SinhZoom}[fn]
    return LocalZoom(theta_s, mag)


def zoom_polar(v: torch.Tensor, u: torch.Tensor, zoom) -> torch.Tensor:
    """Applies ``zoom`` to the polar angle of the unit vectors ``v`` about the unit axes ``u`` and keeps the azimuth.

    ```
    v  = cos(theta)  u + sin(theta)  e      e: the unit vector perpendicular to u, towards v; it fixes the azimuth phi
    v' = cos(theta') u + sin(theta') e      theta' = zoom(theta)
    ```

    ``zoom`` is a zoom's ``fwd``, or its ``inv`` to zoom back: a bijection of the sphere. A ``v`` on ``+-u`` has no
    azimuth and is returned as it is.

    Used for generating deflections that are too small for the flow to resolve otherwise (``Frame._zoom``).
    """
    cos    = (v * u).sum(-1, keepdim=True).clamp(-1.0, 1.0)
    perp   = v - cos * u                       # sin(theta) e
    sin    = perp.norm(dim=-1, keepdim=True)
    theta  = zoom(torch.atan2(sin, cos))
    zoomed = torch.cos(theta) * u + torch.sin(theta) * perp / sin.clamp(min=1e-30)
    return torch.where(sin > 0, zoomed, v)


# ---- plumbing --------------------------------------------------------------------------------------------------------

def _newton(zoom, theta_z, theta):
    """Solves ``zoom.fwd(theta) = theta_z`` by Newton's method from the start ``theta``.

    ``fwd`` is increasing and concave, so after the first step the iterates rise monotonically to the root.

    Shared by ``AtanZoom.inv`` and, for ``mix > 0``, ``LogZoom.inv``: these two inverses have no formula.
    """
    for _ in range(_NEWTON):
        step  = (zoom.fwd(theta) - theta_z) / zoom.derivative(theta)
        theta = (theta - step).clamp(0.0, torch.pi)
    return theta


def _asinh_sinh(z, m):
    """Returns ``asinh(m sinh(z))``. Beyond 20 it is ``z + ln m`` to rounding, and sinh would overflow in fp32.

    Shared by ``SinhZoom``'s ``__init__``, ``fwd`` and ``inv``.
    """
    core   = z.clamp(-20.0, 20.0)
    beyond = z - core
    return torch.asinh(m * torch.sinh(core)) + beyond


def _float64(v):
    """Converts the number ``v`` to a float64 tensor. Shared by the zooms, for their constants."""
    return torch.tensor(v, dtype=torch.float64)
