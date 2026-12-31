"""``CuboidSymmetry``: the canonical frame has the incoming position in the (+, +) quadrant of the +x face, an
event's eight mirror images share it, the cuboid's edges are swapped like the axes, and both round-trip."""
import torch
import torch.nn.functional as F

from legofmt.geometry.symmetry_projections import CuboidSymmetry, canonicalize, canonicalize_size


def _events(n: int = 500) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns ``(dirs, pos, size, order)``: directions (n, 5, 3), incoming positions (n, 3), edges (n, 3), and the
    axes of the canonical frame (n, 3): the axis ``pos`` is largest on, then the other two in their order."""
    torch.manual_seed(0)
    dirs, pos = F.normalize(torch.randn(n, 5, 3), dim=-1), F.normalize(torch.randn(n, 3), dim=-1)
    order = torch.tensor([[0, 1, 2], [1, 0, 2], [2, 0, 1]])[torch.abs(pos).argmax(-1)]
    return dirs, pos, 100 * torch.rand(n, 3), order


def test_the_position_lands_in_the_positive_quadrant_of_the_canonical_face() -> None:
    _, pos, _, order = _events()
    assert torch.equal(canonicalize(pos, CuboidSymmetry()(pos)), torch.abs(pos).gather(-1, order))


def test_the_edges_are_swapped_like_the_axes() -> None:
    _, pos, size, order = _events()
    assert torch.equal(canonicalize_size(size, CuboidSymmetry()(pos)), size.gather(-1, order))


def test_the_eight_mirror_images_of_an_event_share_one_canonical_frame() -> None:
    sym = CuboidSymmetry()
    dirs, pos, size, _ = _events()
    Q = sym(pos)
    for flip in torch.cartesian_prod(*[torch.tensor([1.0, -1.0])] * 3):
        mirrored = sym(pos * flip)
        assert torch.equal(canonicalize(dirs * flip, mirrored), canonicalize(dirs, Q))
        assert torch.equal(canonicalize_size(size, mirrored), canonicalize_size(size, Q))


def test_directions_and_edges_round_trip() -> None:
    dirs, pos, size, _ = _events()
    for g in (0, torch.randint(8, (len(pos),))):   # g: a symmetry of the +x face on top (sym_aug)
        Q = CuboidSymmetry()(pos, g)
        assert torch.equal(canonicalize(canonicalize(dirs, Q), Q, inverse=True), dirs)
        assert torch.equal(canonicalize_size(canonicalize_size(size, Q), Q, inverse=True), size)


def test_an_axis_the_position_is_zero_on_is_not_mirrored() -> None:
    """A position at the centre of the -x face: only x is mirrored."""
    pos, dirs = torch.tensor([[-1.0, 0.0, 0.0]]), torch.tensor([[0.5, 0.6, 0.7]])
    assert torch.equal(canonicalize(dirs, CuboidSymmetry()(pos)), torch.tensor([[-0.5, 0.6, 0.7]]))
