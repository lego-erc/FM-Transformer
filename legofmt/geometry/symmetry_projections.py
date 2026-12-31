"""The canonical frame (``canon_sym``): every event's incoming position on the +x face.

```
canonicalize   v' = Q v,   v = Q^T v'   Q: one orthogonal matrix per event, for all its directions
Q              S_g M                    M: the map that the incoming position picks,  S_g: a symmetry of the +x face
```

A cube (``CubeSymmetry``): ``M`` is the rotation of the face the position points at, one of six.

A cuboid with a three-edge ``Size`` (``CuboidSymmetry``): ``M`` is a mirror, then a swap:

```
mirror  every axis the position is negative on is mirrored (x -> -x): no component of the position is negative
swap    the axis of the face the position points at becomes x, the other two axes keep their order: the face is +x
```

Every event then has its incoming position in the same quadrant of the same face, the (+, +) quadrant of +x. A mirror
leaves the cuboid as it is. The swap does not: ``Size`` holds one edge per axis, (x, y, z), so its three numbers are
swapped like the axes (``canonicalize_size``). ``DataPrep`` stores a cuboid with its longest edge on x, its shortest on
z: a 50 x 30 x 10 cuboid whose position points at the y face reaches the model as 30 x 50 x 10. One event can be
written in 48 ways (6 orders of the axes x 8 mirrors), and one is left: ``DataPrep`` picks the order, the mirrors here
the signs. Two are left on a face with two equal edges (a square plate's large face): nothing orders those two axes.

``g`` (0..7) is one of the 8 symmetries of the +x face, which mirror and swap y and z. Sampled per event
(``sym_aug``), it is an augmentation in training and a random canonical frame in generation, so the model's output
distribution has the exact symmetry of the data within the face.

The flow takes a batch into the canonical frame before it runs and back afterwards (``cfm/frame.py``); the multiplicity
model takes its input there (``MultModelBase.proj_in``).
"""

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from legofmt.data.struct import cond_dim   # temporary, as canon_symmetry's default
from legofmt.rng import randint_like


X, Y, Z = 1, 2, 3   # the axes in the tables below; -X is the mirrored one


def canonicalize(v: Tensor, Q: Tensor, inverse: bool = False) -> Tensor:
    """Takes the vectors ``v`` (B, ..., 3) into the canonical frame by their event's ``Q`` (B, 3, 3), or back.

    The components are only swapped and mirrored, and this sum of products does that exactly. Under autocast a matmul
    would round them to bf16, a direction by up to 0.2 degrees.

    Used for models that need not learn an event in every orientation (``Frame``, ``MultModelBase``).
    """
    matrix    = Q.mT if inverse else Q
    per_event = (len(v), *(1,) * (v.dim() - 2), 3, 3)   # one matrix for all of an event's vectors
    return (matrix.to(v).reshape(per_event) * v.unsqueeze(-2)).sum(-1)


def canonicalize_size(size: Tensor, Q: Tensor, inverse: bool = False) -> Tensor:
    """Swaps a cuboid's edges ``size`` (B, 3) like the axes: ``|Q| size``, as a mirror leaves an edge as it is.

    A wrapper around ``canonicalize`` that gives it ``|Q|``.

    Used for keeping each edge on its axis when the axes are swapped (``Frame``, ``MultModelBase``).
    """
    return canonicalize(size, torch.abs(Q), inverse)


def axes_to_matrices(axes: list[tuple[int, int, int]]) -> Tensor:
    """Builds a matrix from each triple of ``axes``, (n, 3, 3): the triple names the old axes of the new x, y, z.

    ``(Y, -X, Z)``: the new x is the old y, the new y the old x mirrored, and z stays.

    Used for writing the rotations and mirrors of a cuboid as readable tables (e.g. ``CubeSymmetry``).
    """
    signed_axes = torch.tensor(axes)
    axis        = torch.abs(signed_axes) - 1
    sign        = torch.sign(signed_axes)
    return (F.one_hot(axis, 3) * sign.unsqueeze(-1)).float()


# The symmetries S_g of the +x face.
FACE_SYMMETRIES = axes_to_matrices([
    (X,  Y, Z), (X, -Z,  Y), (X, -Y, -Z), (X,  Z, -Y),   # the rotations about x by 0, 90, 180 and 270 degrees
    (X, -Y, Z), (X,  Y, -Z), (X,  Z,  Y), (X, -Z, -Y),   # the reflections
])


class CubeSymmetry(nn.Module):
    """Picks for each event of a cube the matrix ``Q`` that takes its incoming position onto the +x face.

    A cube could take the maps of ``CuboidSymmetry`` too, but keeps six rotations of its own: models were trained in
    this frame, and those without ``sym_aug`` generate worse events in the cuboid's.
    """

    cuboid = False   # True: a three-edge Size is swapped along with the axes (``canonicalize_size``)

    MAPS_TO_X = axes_to_matrices([   # M: six rotations, from the face
        ( X,  Y,  Z),                # +x
        (-X, -Y,  Z),                # -x
        ( Y, -X,  Z),                # +y
        (-Y,  X,  Z),                # -y
        ( Z,  X,  Y),                # +z
        (-Z,  X, -Y),                # -z
    ])

    def __init__(self) -> None:
        super().__init__()
        Q_table = FACE_SYMMETRIES @ self.MAPS_TO_X.unsqueeze(1)   # Q for each M and g, (maps, 8, 3, 3)
        self.register_buffer("Q_table", Q_table, persistent=False)

    def forward(self, pos: Tensor, g: Tensor | int = 0) -> Tensor:
        """Returns each event's ``Q`` (B, 3, 3), picked by its incoming position ``pos`` (B, 3).

        ``g`` (B,), 0 .. 7, is the symmetry of the +x face applied on top; 0, the default, applies none.

        Used for bringing every event into the one orientation that the models know (``Frame``, ``MultModelBase``).
        """
        return self.Q_table.to(pos)[self.map_index(pos), g]

    def sample(self, pos: Tensor, rng, stream: int) -> Tensor:
        """Returns each event's ``Q`` with a random symmetry ``g`` of the +x face on top (``sym_aug``).

        A wrapper around ``forward`` that samples its ``g``: with torch's noise or, with an ``rng`` (``EventRNG``),
        keyed on the event at ``stream``.

        Used for giving the events the exact symmetry of the data: an augmentation in training, a random frame in
        generation (``Frame``, ``MultModelBase``).
        """
        g = randint_like(len(FACE_SYMMETRIES), pos[:, 0], rng, stream)
        return self(pos, g)

    def map_index(self, pos: Tensor) -> Tensor:
        """Returns each event's row of ``MAPS_TO_X``, by the face ``pos`` points at: 2 * axis + (the negative side).

        Separate from ``forward`` so that ``CuboidSymmetry`` can override it.
        """
        axis     = torch.abs(pos).argmax(-1, keepdim=True)
        negative = pos.gather(-1, axis) < 0
        return (2 * axis + negative).squeeze(-1)

    # temporary: main/modules.py and multiplicity/model.py still hand over ``map_index`` and ``g``, not ``Q``

    def pick_map(self, pos):
        return self.map_index(pos)

    def canonicalize(self, v, face, g=None, inverse=False):
        return canonicalize(v, self.Q_table.to(v)[face, 0 if g is None else g], inverse)

    def uncanonicalize(self, v, face, g=None):
        return self.canonicalize(v, face, g, inverse=True)

    def permute_size(self, size, face, g=None, inverse=False):
        return canonicalize_size(size, self.Q_table.to(size)[face, 0 if g is None else g], inverse)


class CuboidSymmetry(CubeSymmetry):
    """Picks for each event of a cuboid the matrix ``Q`` that takes its incoming position onto the +x face.

    It mirrors and swaps the axes, and the three edges of ``Size`` are swapped along with them (``canonicalize_size``).
    """

    cuboid = True

    MIRRORS = axes_to_matrices([
        ( X, Y, Z), ( X, Y, -Z), ( X, -Y, Z), ( X, -Y, -Z),
        (-X, Y, Z), (-X, Y, -Z), (-X, -Y, Z), (-X, -Y, -Z),
    ])
    SWAPS     = axes_to_matrices([(X, Y, Z), (Y, X, Z), (Z, X, Y)])   # x, y or z becomes x
    MAPS_TO_X = (SWAPS.unsqueeze(1) @ MIRRORS).flatten(0, 1)

    def map_index(self, pos: Tensor) -> Tensor:
        """Returns each event's row of ``MAPS_TO_X``: 8 * (the axis of its face) + (its negative axes, as bits).

        Overrides ``CubeSymmetry.map_index``.
        """
        neg_x, neg_y, neg_z = (pos < 0).long().unbind(-1)
        mirror = 4 * neg_x + 2 * neg_y + neg_z
        swap   = torch.abs(pos).argmax(-1)
        return 8 * swap + mirror


def canon_symmetry(cuboid: bool | None = None) -> CubeSymmetry:
    """Picks the symmetry class and constructs it: ``CuboidSymmetry`` for a three-edge ``Size``, else ``CubeSymmetry``.

    Used for bringing events into one orientation, whether in a cube or in a cuboid (``Frame``, ``MultModelBase``).
    """
    if cuboid is None: cuboid = cond_dim("Size") == 3   # temporary: main/modules.py and multiplicity/model.py
    return CuboidSymmetry() if cuboid else CubeSymmetry()
