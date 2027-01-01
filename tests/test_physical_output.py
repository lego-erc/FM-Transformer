"""The generator's output in physical units, as a dict of named quantities (``DataPrep.decode``, ``physical=True``).

```
E_dep, E_in, E_kin   MeV
direction            the unit momentum direction
position             mm, the exit point on the surface, the volume centred at 0
pdgid, pdgid_in      PDG ids, int64; 0 on padding
```
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from legofmt.data.struct import _F
from legofmt.data.write.norm import DataPrep
from legofmt.main.generate import GenerateOut
from test_helpers import _flow_config, _gun_cond, _prep_config, _save_flow_ckpt, _save_mult_ckpt

PID_IN = torch.tensor([-211, 11])
PID    = torch.tensor([[22, 2112, 0], [11, 22, 22]])   # 0: event 0's third slot is padding
SIZE   = torch.tensor([[100.0, 100.0, 100.0], [100.0, 100.0, 10.0]])   # a cube; a slab, its edges longest first


def _dp(**kw) -> DataPrep:
    """The current recipe's scales: the outgoing energy and the E_dep token on margin scales, the cap odds 1000."""
    return DataPrep(_prep_config(**{
        "cutoff_mev": 0.1, "proj_ray": True, "max_energy": 2000.0, "cond_scalars": ["Density", "Z", "A", "Size"],
        "out_margin": True, "out_excess_mev": {-211: {22: 120.0, 2112: 60.0}, 11: {22: 0.0}},
        "edep_margin": True, "edep_excess_mev": {-211: 140.0, 11: 1.0}, "edep_log_min": 1e-6,
        "edep_cap_odds": 1000.0, **kw}))


def _raw() -> tuple:
    """Returns ``prep``'s raw batch: a pi- into the cube, an e- into the slab, each outgoing particle on the surface."""
    nan = [float("nan")] * 8
    particles = torch.tensor([
        [[500.0, 1.0, 0.0, 0.0, -50.0, 10.0, 5.0, -211.0],
         [300.0, 1.0, 0.2, -0.1, 50.0, 20.0, -10.0, 22.0],
         [40.0, 0.1, -1.0, 0.3, 12.0, -50.0, 30.0, 2112.0],
         nan],
        [[900.0, 0.0, 0.0, 1.0, 3.0, 4.0, -5.0, 11.0],
         [600.0, 0.05, 0.1, 1.0, 10.0, 20.0, 5.0, 11.0],
         [20.0, 1.0, -0.2, 0.1, 50.0, -7.0, 1.0, 22.0],
         [150.0, 0.0, 0.3, 1.0, -30.0, 44.0, 5.0, 22.0]]])
    am = ~particles.isnan().any(-1)
    m  = am.long()
    m[:, 0] = 0
    per_event = {"E_dep": torch.tensor([150.0, 120.0]), "Density": torch.tensor([2.7, 7.87]),
                 "Z": torch.tensor([13.0, 26.0]), "A": torch.tensor([26.98, 55.85]), "Size": SIZE}
    return particles, m, am, per_event


def _decoded(dp: DataPrep, blank=None) -> dict:
    """``decode`` of the raw batch after ``prep`` and ``norm_e``; ``blank`` (event, slot): that token NaN, pdgid 0."""
    f, _, am = dp.norm_e(dp.prep(_raw()))
    pid = PID.clone()
    if blank is not None:
        b, j = blank
        f[b, -3 + j, :7] = torch.nan   # the species filter's token: NaN, its pdgid 0
        pid[b, j] = 0
    return dp.decode(f, am, PID_IN, pid)


def test_decode_inverts_prep_and_norm_e() -> None:
    particles, _, _, per_event = _raw()
    out  = _decoded(_dp())
    mask = torch.tensor([[True, True, False], [True, True, True]])
    assert torch.equal(out["mask"], mask)
    torch.testing.assert_close(out["E_dep"], per_event["E_dep"], rtol=1e-4, atol=0)
    torch.testing.assert_close(out["E_in"], torch.tensor([500.0, 900.0]), rtol=1e-4, atol=0)
    torch.testing.assert_close(out["E_kin"][mask], particles[:, 1:, 0][mask], rtol=1e-4, atol=0)
    torch.testing.assert_close(out["direction"][mask], F.normalize(particles[:, 1:, 1:4], dim=-1)[mask],
                               rtol=0, atol=1e-6)
    torch.testing.assert_close(out["position"][mask], particles[:, 1:, 4:7][mask], rtol=0, atol=1e-3)
    assert torch.equal(out["pdgid"], PID) and out["pdgid"].dtype == torch.int64
    assert torch.equal(out["pdgid_in"], PID_IN)
    assert torch.equal(out["Size"], SIZE) and torch.equal(out["Density"], per_event["Density"])
    assert torch.equal(out["A"], per_event["A"])


def test_decode_pads_with_nan() -> None:
    """Event 0's third slot is padding, event 1's third token is NaN with pdgid 0 (``couple_in_out_pdgids``)."""
    out = _decoded(_dp(), blank=(1, 2))
    for b in (0, 1):
        assert not out["mask"][b, 2] and out["pdgid"][b, 2] == 0
        assert out["E_kin"][b, 2].isnan() and out["position"][b, 2].isnan().all()
        assert out["direction"][b, 2].isnan().all()
    assert out["mask"][1, :2].all() and not out["E_kin"][1, :2].isnan().any()


def test_decode_keeps_a_broken_particle_visible() -> None:
    """A real particle whose values came out NaN stays in the mask with NaN values: it is not dropped unseen."""
    dp = _dp()
    f, _, am = dp.norm_e(dp.prep(_raw()))
    f[1, -1, :7] = torch.nan   # pdgid kept: not the species filter
    out = dp.decode(f, am, PID_IN, PID)
    assert out["mask"][1, 2] and out["pdgid"][1, 2] == 22 and out["E_kin"][1, 2].isnan()


def test_decode_is_differentiable() -> None:
    """The density design differentiates through generation: the decode keeps the graph."""
    dp = _dp()
    f, _, am = dp.norm_e(dp.prep(_raw()))
    f.requires_grad_()
    out = dp.decode(f, am, PID_IN, PID)
    (out["E_dep"].sum() + out["E_kin"][out["mask"]].sum() + out["position"][out["mask"]].sum()).backward()
    assert f.grad is not None and f.grad[:, 1, 0].ne(0).all()


def test_decode_refuses_a_legacy_cuboid_dim() -> None:
    """A legacy cuboid (model_conf.cuboid_dim) with one Size value: the edge Size stands for is not fixed."""
    dp = DataPrep(_prep_config(max_energy=2000.0, cond_scalars=["Density", "Size"], cuboid_dim=[100.0, 100.0, 108.8]))
    with pytest.raises(ValueError, match="cuboid_dim"):
        dp.decode(torch.zeros(1, 6, 8), torch.ones(1, 6, dtype=torch.bool), PID_IN[:1], PID[:1, :3])


def test_decode_needs_size() -> None:
    dp = DataPrep(_prep_config(max_energy=2000.0))
    with pytest.raises(ValueError, match="Size"):
        dp.decode(torch.zeros(1, 5, 8), torch.ones(1, 5, dtype=torch.bool), PID_IN[:1], PID[:1, :3])


# ---- GenerateOut(..., physical=True) ---------------------------------------------------------------------------------

SLAB = [10.0, 100.0, 100.0]   # half edges 5, 50, 50: a gun at (-5, 30, 0) along (1, 0.3, 0) leaves at (5, 33, 0)
KEYS = {"E_dep", "E_in", "pdgid_in", "Density", "Z", "A", "Size", "passthrough", "mask", "pdgid", "E_kin",
        "direction", "position"}


def _gen(tmp_path, cuboid: bool | None = True) -> GenerateOut:
    """An untrained flow on the layout [Density, (Z, A), Size], a cuboid's Size unless ``cuboid`` is false; on
    [Density] alone with ``cuboid=None``."""
    torch.manual_seed(0)
    cfg = _flow_config()
    if cuboid is not None:
        cfg["model_conf"].update(cond_scalars=["Density", ["Z", "A"], "Size"], cond_dims={"Size": 3} if cuboid else {})
        cfg["model_conf"]["model_args"].update(max_seq_l=9, ntypes=6)
    return GenerateOut(str(_save_flow_ckpt(tmp_path, cfg)), str(_save_mult_ckpt(tmp_path)), device="cpu")


def _gun(xy=(0, 1, 2)) -> dict:
    """150 MeV photons fired along (1, 0.3, 0) from (-5, 30, 0) into the slab; ``xy`` relabels the axes of the gun
    and the slab alike."""
    xy = list(xy)
    return dict(pos=torch.tensor([[-5.0, 30.0, 0.0]])[:, xy], mom=torch.tensor([[1.0, 0.3, 0.0]])[:, xy],
                energy=torch.tensor([150.0]), density=torch.tensor([1.0]), size=torch.tensor([SLAB])[:, xy],
                pdgids=torch.tensor([22]), Z=torch.tensor([18.0]), A=torch.tensor([39.95]))


@torch.no_grad()
def _g4(gen: GenerateOut, n: int = 64, xy=(0, 1, 2)) -> dict:
    torch.manual_seed(0)
    return gen.gen_model_w_g4_args(n, **_gun(xy), physical=True)


def _cond(gen: GenerateOut, n: int) -> torch.Tensor:
    g = _gun()
    return gen._g4_cond(n, g["pos"], g["mom"], g["energy"], g["density"], g["size"], g["pdgids"], g["Z"], g["A"], {})


def test_physical_dict_keys_and_units(tmp_path) -> None:
    gen  = _gen(tmp_path)
    out  = _g4(gen)
    mask = out["mask"]
    assert set(out) == KEYS and mask.any()
    assert out["pdgid"].dtype == torch.int64 and torch.isin(out["pdgid"][mask], gen.pdgids).all()
    assert (out["pdgid"][~mask] == 0).all() and out["E_kin"][~mask].isnan().all()
    ones = torch.ones(int(mask.sum()))
    torch.testing.assert_close((out["position"][mask] / (torch.tensor(SLAB) / 2)).abs().amax(-1), ones)
    torch.testing.assert_close(out["direction"][mask].norm(dim=-1), ones)
    torch.testing.assert_close(out["E_in"], torch.full((64,), 150.0), rtol=1e-5, atol=0)
    assert (out["E_dep"] >= 0).all() and (out["E_kin"][mask] > 0).all()
    assert torch.equal(out["Size"], torch.tensor([SLAB]).expand(64, 3))
    assert torch.equal(out["pdgid_in"], torch.full((64,), 22))


def test_physical_decodes_the_tuple(tmp_path) -> None:
    """The same seed: the dict is the tuple's tokens decoded, its pdgids the vocabulary's exact ids."""
    gen  = _gen(tmp_path)
    cond = _cond(gen, 8)
    with torch.no_grad():
        torch.manual_seed(0)
        sols, _, am = gen(cond)
        torch.manual_seed(0)
        out = gen(cond, physical=True)
    s = _F(sols)
    e_in, pid_in = gen.pen.in_energy_mev(s.in_mom, s.in_energy), gen.pdgids_of(s.in_pid)
    torch.testing.assert_close(out["E_dep"], gen.dp.denorm_edep_margin(s.edep, e_in, pid_in))
    assert torch.equal(out["mask"], am[:, gen.n_prefix + 1:] & (s.out_pid != 0))
    assert torch.equal(out["pdgid"], torch.where(out["mask"], gen.pdgids_of(s.out_pid), 0))


def test_physical_g4_args_is_the_physical_call(tmp_path) -> None:
    gen = _gen(tmp_path)
    with torch.no_grad():
        torch.manual_seed(0)
        want = gen(_cond(gen, 64), physical=True)
    got = _g4(gen)
    for k in KEYS:
        torch.testing.assert_close(got[k], want[k], rtol=0, atol=0, equal_nan=True)


@torch.no_grad()
@pytest.mark.parametrize("cuboid", [True, False])
def test_no_gun_gives_no_event(tmp_path, cuboid) -> None:
    """An empty batch comes back empty: the last particle of a chain of cuboids may have been absorbed."""
    guns = {**_gun(), "size": torch.tensor([SLAB if cuboid else [100.0] * 3])}
    none = {name: v[:0] for name, v in guns.items()}
    gen  = _gen(tmp_path, cuboid)
    out  = gen.gen_model_w_g4_args(1, **none, physical=True)
    assert {name: len(v) for name, v in out.items()} == dict.fromkeys(KEYS, 0)
    assert len(gen.gen_model_w_g4_args(1, **none)["per_particle"]["Outgoing"]) == 0


def test_physical_cuboid_on_the_callers_axes(tmp_path) -> None:
    """The slab and the gun with x and y swapped give the same events with x and y swapped."""
    gen  = _gen(tmp_path)
    a, b = _g4(gen, n=8), _g4(gen, n=8, xy=(1, 0, 2))
    for k in ("position", "direction"):
        torch.testing.assert_close(b[k], a[k][..., [1, 0, 2]], rtol=0, atol=1e-5, equal_nan=True)
    assert torch.equal(b["Size"], a["Size"][:, [1, 0, 2]])


def test_physical_passthrough(tmp_path, monkeypatch) -> None:
    """A pass-through photon deposits nothing and leaves with its energy where its ray leaves the slab."""
    gen = _gen(tmp_path)
    monkeypatch.setattr(type(gen.gen_mult), "sample_passthrough",
                        lambda self, in_tok, idx, rng=None: torch.ones(len(in_tok), dtype=torch.bool))
    out  = _g4(gen, n=4)
    mask = out["mask"]
    assert out["passthrough"].all() and (out["E_dep"] == 0).all() and (mask.sum(-1) == 1).all()
    torch.testing.assert_close(out["E_kin"][mask], torch.full((4,), 150.0), rtol=1e-5, atol=0)
    torch.testing.assert_close(out["position"][mask], torch.tensor([[5.0, 33.0, 0.0]]).expand(4, 3), rtol=0,
                               atol=1e-3)


def test_physical_needs_size(tmp_path) -> None:
    gen = _gen(tmp_path, cuboid=None)
    with torch.no_grad(), pytest.raises(ValueError, match="Size"):
        gen(_gun_cond(22, batch=2), physical=True)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_g4_args_take_pdgids_of_any_dtype(tmp_path, dtype) -> None:
    gen = _gen(tmp_path)
    gun = {**_gun(), "pdgids": torch.tensor([22], dtype=dtype)}
    torch.manual_seed(0)
    got, want = gen.gen_model_w_g4_args(8, **gun, physical=True), _g4(gen, n=8)
    for k in KEYS:
        torch.testing.assert_close(got[k], want[k], rtol=0, atol=0, equal_nan=True)
