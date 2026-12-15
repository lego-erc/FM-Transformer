"""``CuboidSymmetry``: the canonical frame has the incoming position in the (+, +) quadrant of the +x face, an
event's eight mirror images share it, the cuboid's edges are swapped like the axes, and both round-trip."""
import torch
import torch.nn.functional as F

from legofmt.geometry.symmetry_projections import CuboidSymmetry


def _events(n: int = 500) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns ``(dirs, pos, size, order)``: directions (n, 5, 3), incoming positions (n, 3), edges (n, 3), and the
    axes of the canonical frame (n, 3): the axis ``pos`` is largest on, then the other two in their order."""
    torch.manual_seed(0)
    dirs, pos = F.normalize(torch.randn(n, 5, 3), dim=-1), F.normalize(torch.randn(n, 3), dim=-1)
    order = torch.tensor([[0, 1, 2], [1, 0, 2], [2, 0, 1]])[torch.abs(pos).argmax(-1)]
    return dirs, pos, 100 * torch.rand(n, 3), order


def test_the_position_lands_in_the_positive_quadrant_of_the_canonical_face() -> None:
    cs = CuboidSymmetry()
    _, pos, _, order = _events()
    assert torch.equal(cs.canonicalize(pos, cs.pick_map(pos)), torch.abs(pos).gather(-1, order))


def test_the_edges_are_swapped_like_the_axes() -> None:
    cs = CuboidSymmetry()
    _, pos, size, order = _events()
    assert torch.equal(cs.permute_size(size, cs.pick_map(pos)), size.gather(-1, order))


def test_the_eight_mirror_images_of_an_event_share_one_canonical_frame() -> None:
    cs = CuboidSymmetry()
    dirs, pos, size, _ = _events()
    face = cs.pick_map(pos)
    for flip in torch.cartesian_prod(*[torch.tensor([1.0, -1.0])] * 3):
        mirrored = cs.pick_map(pos * flip)
        assert torch.equal(cs.canonicalize(dirs * flip, mirrored), cs.canonicalize(dirs, face))
        assert torch.equal(cs.permute_size(size, mirrored), cs.permute_size(size, face))


def test_directions_and_edges_round_trip() -> None:
    cs = CuboidSymmetry()
    dirs, pos, size, _ = _events()
    face = cs.pick_map(pos)
    for g in (None, torch.randint(8, (len(pos),))):   # g: a symmetry of the canonical face on top (sym_aug)
        assert torch.equal(cs.uncanonicalize(cs.canonicalize(dirs, face, g), face, g), dirs)
        assert torch.equal(cs.permute_size(cs.permute_size(size, face, g), face, g, inverse=True), size)


def test_an_axis_the_position_is_zero_on_is_not_mirrored() -> None:
    """A position at the centre of the -x face: only x is mirrored."""
    cs = CuboidSymmetry()
    pos, dirs = torch.tensor([[-1.0, 0.0, 0.0]]), torch.tensor([[0.5, 0.6, 0.7]])
    assert torch.equal(cs.canonicalize(dirs, cs.pick_map(pos)), torch.tensor([[-0.5, 0.6, 0.7]]))
