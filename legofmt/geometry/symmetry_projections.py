"""``CubeSymmetry`` and ``CuboidSymmetry``: rotate an event's directions into one canonical frame (``canon_sym``).

A cube has six rotations, one per face, indexed by the face the incoming position points at; the canonical face is +x.
The flow rotates a batch before it runs and back afterwards (``LEGOLtng._enter_frame`` / ``_leave_frame``); the
multiplicity model rotates its input (``MultModel.proj_in``).

``g`` (0..7) applies an element of the canonical face's stabiliser on top: the dihedral group on the in-face axes
y, z. Sampled per event (``sym_aug``), it is an augmentation in training and a random canonical frame in generation,
so the model's output distribution carries the exact in-face symmetry of the data.

A cuboid with a three-edge ``Size`` takes ``CuboidSymmetry`` instead (``canon_symmetry`` picks the class from the
token layout). It has two steps, both read off the incoming position:

```
mirror   every axis the position is negative on is mirrored (x -> -x): no component of the position is negative
swap     the axis of the face the position points at becomes x, the other two axes keep their order: the face is +x
```

Every event then has its incoming position in the same quadrant of the same face, the (+, +) quadrant of +x.

A mirror leaves the cuboid as it is. The swap does not: ``Size`` holds one edge per axis, (x, y, z), so its three
numbers are swapped like the axes (``permute_size``). ``DataPrep`` stores a cuboid with its longest edge on x, its
shortest on z: a 50 x 30 x 10 cuboid whose position points at the y face reaches the model as 30 x 50 x 10.

A cube has 48 symmetries: 6 orders of its axes x 8 mirrors. ``DataPrep``'s order of the edges fixes the 6, the
mirrors here the 8 (2 opposite faces x 4 quadrants of a face). The swap fixes none, it names the axes.
"""

import torch

from legofmt.data.struct import cond_dim


class CubeSymmetry:
    """The cube rotations that bring a face onto the canonical (+x) one, and that face's stabiliser."""

    cuboid = False   # True: a three-edge Size has to be permuted along with the axes (``CuboidSymmetry``)

    # one rotation per face, indexed 2 * axis + (the face is on the negative side)
    _R = torch.tensor([
        [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        [[-1, 0, 0], [0, -1, 0], [0, 0, 1]],
        [[0, 1, 0], [-1, 0, 0], [0, 0, 1]],
        [[0, -1, 0], [1, 0, 0], [0, 0, 1]],
        [[0, 0, 1], [1, 0, 0], [0, 1, 0]],
        [[0, 0, -1], [1, 0, 0], [0, -1, 0]],
    ], dtype=torch.float32)

    # stabiliser of the canonical (+x) face: identity, 3 rotations about x, 4 reflections
    _S = torch.tensor([
        [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        [[1, 0, 0], [0, 0, -1], [0, 1, 0]],
        [[1, 0, 0], [0, -1, 0], [0, 0, -1]],
        [[1, 0, 0], [0, 0, 1], [0, -1, 0]],
        [[1, 0, 0], [0, -1, 0], [0, 0, 1]],
        [[1, 0, 0], [0, 1, 0], [0, 0, -1]],
        [[1, 0, 0], [0, 0, 1], [0, 1, 0]],
        [[1, 0, 0], [0, 0, -1], [0, -1, 0]],
    ], dtype=torch.float32)

    def __init__(self) -> None:
        self._cache: dict = {}

    def _mat(self, like, face, g):
        """Returns each event's matrix (B, 3, 3): its face's rotation, then the stabiliser element ``g`` if given."""
        r = self._rot(like)[face]
        return r if g is None else self._rot(like, "_S")[g] @ r

    def pick_map(self, pos):
        """Picks each event's rotation from its incoming position ``pos``: returns the face ``pos`` points at,
        2 * (its dominant axis) + (it is negative there)."""
        axis = torch.abs(pos).argmax(-1)
        neg  = _component(pos, axis) < 0
        return 2 * axis + neg.long()

    def canonicalize(self, dirs, face, g=None):
        """Rotates ``dirs`` (B, ..., 3) into the canonical frame of each event's ``face``, then by ``g`` if given."""
        return torch.einsum("b...i,bij->b...j", dirs, self._mat(dirs, face, g).mT)

    def uncanonicalize(self, dirs, face, g=None):
        """Inverts ``canonicalize``."""
        return torch.einsum("b...i,bij->b...j", dirs, self._mat(dirs, face, g))

    def _rot(self, like: torch.Tensor, name: str = "_R") -> torch.Tensor:
        """Returns the matrix table ``name`` on the device and dtype of ``like`` (cached)."""
        key = (name, like.device, like.dtype)
        r = self._cache.get(key)
        if r is None:
            r = self._cache[key] = getattr(self, name).to(like)
        return r


class CuboidSymmetry(CubeSymmetry):
    """A cuboid's mirrors and axis swaps: they bring the incoming position into the (+, +) quadrant of the +x face.
    ``permute_size`` permutes ``Size`` along with the axes.

    An event's map is one mirror, then one swap:

    ```
    _MIRROR   the 8 mirrors: mirror 4 * (x mirrored) + 2 * (y mirrored) + (z mirrored) has -1 on the mirrored axes
    _SWAP     the 3 swaps, one per stored axis that becomes x: the rows of a swap are the new axes (x, y, z), so
              swap 0 keeps (x, y, z), swap 1 gives (y, x, z) and swap 2 gives (z, x, y)
    _R        the 24 maps: map 8 * swap + mirror
    ```

    ``pick_map`` picks each event's map from its incoming position. The inherited ``canonicalize`` applies the map to
    the event's directions and ``uncanonicalize`` undoes it; both take the map as ``face``. ``permute_size`` applies
    the map's swap to ``Size``, which the flow and the multiplicity model do when ``cuboid`` is set.
    """

    cuboid = True

    _MIRROR = torch.tensor([
        [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        [[1, 0, 0], [0, 1, 0], [0, 0, -1]],
        [[1, 0, 0], [0, -1, 0], [0, 0, 1]],
        [[1, 0, 0], [0, -1, 0], [0, 0, -1]],
        [[-1, 0, 0], [0, 1, 0], [0, 0, 1]],
        [[-1, 0, 0], [0, 1, 0], [0, 0, -1]],
        [[-1, 0, 0], [0, -1, 0], [0, 0, 1]],
        [[-1, 0, 0], [0, -1, 0], [0, 0, -1]],
    ], dtype=torch.float32)

    _SWAP = torch.tensor([
        [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        [[0, 1, 0], [1, 0, 0], [0, 0, 1]],
        [[0, 0, 1], [1, 0, 0], [0, 1, 0]],
    ], dtype=torch.float32)

    _R = (_SWAP.unsqueeze(1) @ _MIRROR).flatten(0, 1)

    def pick_map(self, pos):
        """Picks each event's map from its incoming position ``pos`` (B, 3): the mirror of the axes ``pos`` is negative
        on, and the swap that makes its dominant axis (the face it points at) x. Returns 8 * swap + mirror."""
        neg_x, neg_y, neg_z = (pos < 0).long().unbind(-1)
        mirror = 4 * neg_x + 2 * neg_y + neg_z
        swap   = torch.abs(pos).argmax(-1)
        return 8 * swap + mirror

    def permute_size(self, size, face, g=None, inverse=False):
        """Permutes ``size`` (B, 3), each cuboid's edge per axis, along with the axes of ``canonicalize``: by the
        event's map without its signs, as a mirror leaves an edge as it is. ``inverse``: back, as ``uncanonicalize``."""
        swap = torch.abs(self._mat(size, face, g))
        return torch.einsum("bi,bij->bj", size, swap if inverse else swap.mT)


def canon_symmetry() -> CubeSymmetry:
    """Returns the symmetry of the token layout: a ``CuboidSymmetry`` when ``Size`` holds three edges, else a
    ``CubeSymmetry``."""
    return CuboidSymmetry() if cond_dim("Size") == 3 else CubeSymmetry()


# ---- plumbing --------------------------------------------------------------------------------------------------------

def _component(v: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """Returns each vector's component ``idx``: ``v[..., idx]`` per row."""
    return v.gather(-1, idx.unsqueeze(-1)).squeeze(-1)
