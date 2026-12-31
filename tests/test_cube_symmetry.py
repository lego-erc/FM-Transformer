"""``CubeSymmetry``: the 8 symmetries of the +x face are orthogonal and fix +x, every event's position lands on that
face, the inverse restores the directions, a normal-incidence gun at the face centre is invariant, and a sampled
symmetry symmetrises a y-asymmetric cloud."""
import torch

from legofmt.geometry.symmetry_projections import FACE_SYMMETRIES, CubeSymmetry, canonicalize


def test_face_symmetries() -> None:
    S, x = FACE_SYMMETRIES, torch.tensor([1.0, 0.0, 0.0])
    assert torch.equal(S @ S.mT, torch.eye(3).expand(8, 3, 3))
    assert torch.equal(S @ x, x.expand(8, 3))
    assert len(S.flatten(1).unique(dim=0)) == 8


def test_round_trip_and_canonical_face() -> None:
    sym = CubeSymmetry()
    torch.manual_seed(0)
    dirs = torch.nn.functional.normalize(torch.randn(500, 5, 3), dim=-1)
    pos = torch.nn.functional.normalize(torch.randn(500, 3), dim=-1)
    for g in (0, torch.randint(8, (500,))):
        Q = sym(pos, g)
        assert torch.equal(canonicalize(canonicalize(dirs, Q), Q, inverse=True), dirs)
        on_face = canonicalize(pos, Q)
        assert (on_face.abs().argmax(-1) == 0).all() and (on_face[:, 0] > 0).all()


def test_gun_is_a_fixed_point_and_cloud_is_symmetrised() -> None:
    sym = CubeSymmetry()
    gun = torch.tensor([[1.0, 0.0, 0.0]])
    assert torch.equal(canonicalize(gun.expand(8, 3), sym(gun.expand(8, 3), torch.arange(8))), gun.expand(8, 3))
    torch.manual_seed(0)
    cloud = torch.randn(100000, 1, 3)
    cloud[..., 1] += 0.5
    symmetrised = canonicalize(cloud, sym(gun.expand(100000, 3), torch.randint(8, (100000,))))
    assert abs(float(symmetrised[..., 1].mean())) < 0.01 and abs(float(symmetrised[..., 2].mean())) < 0.01


def test_canonicalize_is_exact_under_autocast() -> None:
    """A bf16-mixed run canonicalizes its training batches in the trainer's autocast, which runs a matmul in bf16."""
    pos  = torch.nn.functional.normalize(torch.randn(8, 3), dim=-1)
    dirs = torch.nn.functional.normalize(torch.randn(8, 5, 3), dim=-1)
    Q    = CubeSymmetry()(pos)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        under_autocast = canonicalize(dirs, Q)
    assert torch.equal(under_autocast, canonicalize(dirs, Q))


def test_canonicalize_keeps_the_dtype_of_the_vectors() -> None:
    """The matrices are float32, and a flow in float64 has float64 vectors."""
    pos = torch.nn.functional.normalize(torch.randn(8, 3), dim=-1)
    out = canonicalize(pos.double(), CubeSymmetry()(pos))
    assert out.dtype == torch.float64
    torch.testing.assert_close(out.float(), canonicalize(pos, CubeSymmetry()(pos)))
