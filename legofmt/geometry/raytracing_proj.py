"""Where a particle's straight line leaves the cuboid.

```
x' = x + p t,   t = min over the axes with p != 0 of (h sign(p) - x) / p,   h = |x / d|_inf d
```

``CubeTrace`` moves a position ``x`` along its momentum ``p`` to that point. The cuboid is the one with the edge ratios
``d`` (``cuboid_dim``; a cube without it) whose surface holds ``x`` itself: its half-edges are ``h``. ``t`` is 0 when
the momentum already points out of the face ``x`` lies on.

An incoming token holds this point, not the one where the particle enters. ``DataPrep`` traces the incoming position
when it writes a dataset (the config's flag ``proj_ray``), ``GenerateOut`` on every call that is not ``prepped``.
``GenerateOut.proj_ray`` is the ``CubeTrace`` itself: for a model trained on data that was not traced, put a function in
its place that returns its input. With a three-edge ``Size`` that has no effect: there the generator builds a
``CubeTrace`` from each event's own edges and traces all the same.

A generated exit point can lie just across an edge from the face that its momentum leaves through:
``moved_to_exit_face`` moves it onto that face (``main/generate.py: finish_flow``).
"""

import torch

from legofmt.numerics import safe_div

EDGE_BAND = 0.95   # moved_to_exit_face: near an edge, the second-largest |component| is above this share of the largest


def exit_time(p, x, d):
    """Returns the ``t`` (..., 1) where ``x + p t`` leaves the cuboid (edge ratios ``d``) whose surface holds ``x``.

    Used for telling the models where the incoming particle would leave without interacting, and how long its line
    through the cuboid is (``CubeTrace``, ``cuboid_chord``).
    """
    half_edges = (torch.abs(x) / d).amax(-1, keepdim=True) * d
    face_ahead = torch.sign(p) * half_edges   # per axis: the face that the line meets,
    moves      = torch.abs(p) > 1e-8          # if it moves along the axis
    t          = safe_div(face_ahead - x, p, moves, otherwise=torch.inf)
    return t.amin(-1, keepdim=True)


def moved_to_exit_face(p, u):
    """Moves an exit point that lies just across an edge onto the face that its momentum leaves through.

    Exit point and momentum are separate channels of the flow, so it can put a particle on one face moving out
    through the next; Geant4 never does. Returns new exit points; ``u`` itself is not changed.

    ```
    face_axis   of u's largest |component|: the face that u lies on
    next_axis   of its second-largest one: the neighbouring face, across the nearest edge

    moved if    p points into the cuboid at the face that u lies on
          and   p points out of it at the neighbouring face
          and   u is near their edge: second > EDGE_BAND largest
    to          the two components' sizes swapped, their signs kept: the same distance to the edge, |u'| = |u|
    ```

    ``p`` and ``u`` are (..., 3): momentum directions, and exit points as the direction of x / cuboid_dim (on
    which every cuboid is the unit cube).

    Used for keeping generated particles from moving back into the cuboid they just left (``finish_flow``).
    """
    size               = torch.abs(u)
    largest, face_axis = size.max(-1, keepdim=True)
    second, next_axis  = size.scatter(-1, face_axis, -1.0).max(-1, keepdim=True)
    face_sign          = torch.sign(u.gather(-1, face_axis))
    next_sign          = torch.sign(u.gather(-1, next_axis))

    p_out_of_face = p.gather(-1, face_axis) * face_sign
    p_out_of_next = p.gather(-1, next_axis) * next_sign
    is_near_edge  = second > EDGE_BAND * largest
    on_wrong_face = (p_out_of_face < 0) & (p_out_of_next > 0) & is_near_edge

    on_next_face = u.scatter(-1, face_axis, face_sign * second).scatter(-1, next_axis, next_sign * largest)
    return torch.where(on_wrong_face, on_next_face, u)


class CubeTrace:
    """Moves a position on the cuboid's surface along its momentum to where the straight line leaves the cuboid.

    Called with ``(mom, pos)`` 6-vectors, it returns them with the new position.

    Args:
        cuboid_dim: the cuboid's edge lengths; only their ratios are used. None: a cube. (B, 3): each event's own
            cuboid, for 6-vectors (B, 6).
    """

    def __init__(self, cuboid_dim=None):
        d = torch.as_tensor([1.0, 1.0, 1.0] if cuboid_dim is None else cuboid_dim)
        self.cuboid_dim = d / d.amax(-1, keepdim=True)   # the edge ratios: the longest edge is 1

    def __call__(self, cc):
        """Advances the position ``x`` of ``cc = (p, x)`` (..., 6) to ``x + p t`` (``exit_time``); ``p`` is kept.

        Used for telling the models where the incoming particle would leave without interacting (e.g. ``DataPrep``).
        """
        p, x = cc.split(3, dim=-1)
        t    = exit_time(p, x, self.cuboid_dim.to(x))
        return torch.cat((p, x + p * t), dim=-1)

    exit_across_edge = staticmethod(moved_to_exit_face)   # temporary: main/generate.py still uses the old name
