"""Cuboid targets: ``model_conf.cuboid_dim`` (edge lengths, only their ratios matter).

Positions are stored as the direction of ``x / cuboid_dim``, i.e. of the point on the
unit cube the cuboid maps to, so every face pair keeps a third of the sphere whatever
the aspect ratio; for a cube that is exactly the direction of ``x``. The slab below is
10 x 100 x 100 (half-sizes 5, 50, 50): a gun at (-5, 30, 0) firing along +x exits
at (5, 30, 0), whose stored direction is that of (1, 0.6, 0).
"""

from __future__ import annotations

import json

import pytest
import torch
import torch.nn.functional as F

from legofmt.data.write.norm import DataPrep
from legofmt.data.struct import DataStruct, _F, _M
from legofmt.geometry.geom_trafos import GeomTrafos
from legofmt.geometry.material import radiation_length_gcm2
from legofmt.geometry.raytracing_proj import CubeTrace
from legofmt.geometry.symmetry_projections import CubeSymmetry, CuboidSymmetry
from legofmt.legacy.dataset import PaddedData
from legofmt.data.write.pack import concat, pack
from legofmt.main.generate import GenerateOut
from legofmt.main.modules import LEGOLtng
from legofmt.config import resolve_legoltng_config
from legofmt.multiplicity.model import MultModel
from test_helpers import MANIFOLD, _flow_config, _gun_cond, _pt_mult_config, _save_mult_ckpt
from test_helpers import _head_batch as _batch, _head_config as _config

SLAB = [10.0, 100.0, 100.0]


def test_raytrace_exits_the_cuboid() -> None:
    x = torch.tensor([[-5.0, 30.0, 0.0], [-5.0, 30.0, 0.0]])
    p = F.normalize(torch.tensor([[1.0, 0.0, 0.0], [0.1, 1.0, 0.0]]), dim=-1)
    out = CubeTrace(SLAB)(torch.cat((p, x), -1))[..., 3:]
    # straight through the thin axis; and out of the +y side face at x = -3
    assert torch.allclose(out, torch.tensor([[5.0, 30.0, 0.0], [-3.0, 50.0, 0.0]]), atol=1e-4)


def test_raytrace_cube_box_is_the_old_cube_trace() -> None:
    g = torch.Generator().manual_seed(0)
    x = F.normalize(torch.randn(256, 3, generator=g), dim=-1)
    x = 50.0 * x / x.abs().amax(-1, keepdim=True)
    p = F.normalize(torch.randn(256, 3, generator=g), dim=-1)
    ray = torch.cat((p, x), -1)
    assert torch.equal(CubeTrace([7.0, 7.0, 7.0])(ray), CubeTrace()(ray))


def test_an_exit_point_across_an_edge_is_mirrored_onto_the_face_the_momentum_leaves() -> None:
    """Exit points on the +x and -x faces just short of the edge to +y, momentum into that face and out through +y:
    the two largest |components| swap. An outward momentum, a point far from the edge, and a momentum into +y too
    stay."""
    u = F.normalize(torch.tensor([[1.0, 0.97, 0.2], [-1.0, 0.97, 0.2], [1.0, 0.97, 0.2], [1.0, 0.5, 0.2],
                                  [1.0, 0.97, 0.2]]), dim=-1)
    p = F.normalize(torch.tensor([[-0.3, 1.0, 0.0], [0.3, 1.0, 0.0], [0.3, 1.0, 0.0], [-0.3, 1.0, 0.0],
                                  [-0.3, -1.0, 0.0]]), dim=-1)
    want = u.clone()
    want[0] = F.normalize(torch.tensor([0.97, 1.0, 0.2]), dim=-1)
    want[1] = F.normalize(torch.tensor([-0.97, 1.0, 0.2]), dim=-1)
    assert torch.allclose(CubeTrace().exit_across_edge(p, u), want, atol=1e-6)


def _across_edge(p: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """Whether an exit point lies just across an edge from the face its momentum leaves through."""
    mag, ax = u.abs().sort(-1, descending=True)
    a, b = ax[..., :1], ax[..., 1:2]
    into = p.gather(-1, a) * u.gather(-1, a).sign() < 0
    out_b = p.gather(-1, b) * u.gather(-1, b).sign() > 0
    return (into & (mag[..., 1:2] > 0.95 * mag[..., :1]) & out_b).squeeze(-1)


def test_generate_leaves_no_exit_point_across_an_edge(tmp_path) -> None:
    """An untrained flow puts exit points and momenta at random, so some land across an edge; none is left."""
    cfg = _flow_config()
    torch.manual_seed(0)
    m = LEGOLtng({"state_dict": {}, "config": cfg})
    torch.save({"state_dict": m.model.vf.state_dict(), "config": cfg}, tmp_path / "flow.pt")
    gen = GenerateOut(str(tmp_path / "flow.pt"), str(_save_mult_ckpt(tmp_path)), device="cpu")
    with torch.no_grad():
        sols, _, attn = gen(_gun_cond(22, batch=512))
    out = _F(sols)
    live = _M(attn).out_p
    assert live.sum() > 500
    assert not (_across_edge(out.out_mom, out.out_pos) & live).any()


def _prep(cuboid_dim=None) -> DataPrep:
    cfg = {"cutoff_mev": 10.0, "max_energy": 300.0, "manifold": MANIFOLD, "proj_ray": True}
    if cuboid_dim is not None:
        cfg["cuboid_dim"] = cuboid_dim
    return DataPrep(cfg)


def _slab_event() -> tuple[torch.Tensor, torch.Tensor]:
    """Returns ``(cc, e_kin)`` of one event: incoming at (-5, 30, 0) along +x, one outgoing particle exiting at
    (5, 40, 10)."""
    mom = torch.tensor([[[150.0, 0.0, 0.0], [0.0, 80.0, 0.0]]])
    pos = torch.tensor([[[-5.0, 30.0, 0.0], [5.0, 40.0, 10.0]]])
    return torch.cat((mom, pos), -1), torch.tensor([[[150.0], [80.0]]])


def test_prep_stores_positions_as_unit_box_directions() -> None:
    cc, e_kin = _slab_event()
    pos = _prep(SLAB).particle_tokens(cc, e_kin=e_kin)[..., 4:7]
    want = F.normalize(torch.tensor([[[1.0, 0.6, 0.0], [1.0, 0.8, 0.2]]]), dim=-1)
    assert torch.allclose(pos, want, atol=1e-5)


def test_prep_cube_box_matches_the_default() -> None:
    cc, e_kin = _slab_event()
    cc = cc.clone()
    cc[0, 0, 3:] = torch.tensor([-50.0, 30.0, 0.0])
    cc[0, 1, 3:] = torch.tensor([50.0, 40.0, 10.0])
    assert torch.equal(_prep([100.0] * 3).particle_tokens(cc, e_kin=e_kin), _prep().particle_tokens(cc, e_kin=e_kin))


def test_generate_preps_the_incoming_like_prep(tmp_path) -> None:
    cfg = _flow_config()
    cfg["model_conf"]["cuboid_dim"] = SLAB
    torch.manual_seed(0)
    m = LEGOLtng({"state_dict": {}, "config": cfg})
    torch.save({"state_dict": m.model.vf.state_dict(), "config": cfg}, tmp_path / "flow.pt")
    gen = GenerateOut(str(tmp_path / "flow.pt"), str(_save_mult_ckpt(tmp_path)), device="cpu")
    cond = torch.tensor([[1.0, 150.0, 0.0, 0.0, -5.0, 30.0, 0.0, 22.0]])
    with torch.no_grad():
        sols, _, _ = gen(cond)
    want = F.normalize(torch.tensor([1.0, 0.6, 0.0]), dim=-1)
    assert torch.allclose(_F(sols).in_cc[0, 0, 4:7], want, atol=1e-5)


@pytest.mark.parametrize("cuboid_dim, chord", [(None, 1.0), (SLAB, 0.1)])
def test_base_head_chord_is_measured_in_the_cuboid(cuboid_dim, chord) -> None:
    """Incoming along +x: the chord is the x edge, in units of the longest edge."""
    cfg = _config(False)
    if cuboid_dim is not None:
        cfg["config"]["model_conf"]["cuboid_dim"] = cuboid_dim
    model = LEGOLtng(cfg)
    seen = []
    model.base_head[0].register_forward_pre_hook(lambda _m, a: seen.append(a[0]))
    model.base_head_params(_batch(torch.full((2,), 0.1), torch.tensor([1, 2])))
    assert torch.allclose(seen[0][:, -2], torch.full((2,), chord), atol=1e-6)


def test_canon_sym_is_turned_off_for_a_legacy_cuboid() -> None:
    cfg = _flow_config()
    cfg["model_conf"].update(canon_sym=True, cuboid_dim=SLAB)
    with pytest.warns(UserWarning, match="canon_sym turned off"):
        m = LEGOLtng({"state_dict": {}, "config": cfg})
    assert not m.rc.canon_sym and m.sym is None and m.rc.config["model_conf"]["canon_sym"] is False


def test_cuboid_dim_comes_from_meta(tmp_path) -> None:
    meta = {"ntokens": 7, "particles": [22, 211, 2212], "max_energy": 300.0,
            "cutoff_mev": 10.0, "cond_scalars": ["Density"], "cuboid_dim": SLAB}
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    cfg = _flow_config()
    cfg["dl_conf"]["lds_args"]["data"] = str(tmp_path)
    rc = resolve_legoltng_config({"config": cfg})
    assert rc.config["model_conf"]["cuboid_dim"] == SLAB


def test_to_cuboid_maps_stored_directions_back_onto_the_box() -> None:
    cc, e_kin = _slab_event()
    pos = _prep(SLAB).particle_tokens(cc, e_kin=e_kin)[..., 4:7]
    out = GeomTrafos().to_cuboid(torch.cat((torch.zeros_like(pos), pos), -1), d=torch.tensor(SLAB) / 2)[..., 3:]
    # the incoming particle is stored at the point where its ray leaves the cuboid, (5, 30, 0)
    assert torch.allclose(out, torch.tensor([[[5.0, 30.0, 0.0], [5.0, 40.0, 10.0]]]), atol=1e-4)


@pytest.mark.parametrize("pos_scale", [50.0, [5.0, 50.0, 50.0]])
def test_mult_pos_scale_is_the_box_half_width(pos_scale) -> None:
    """``mm_conf.pos_scale`` (a scalar, or one value per axis) is the ``d`` of ``to_cuboid``: a stored slab exit
    (1, 0.6, 0) enters the input projection at its physical point. It is not a ``state_dict`` key, so old checkpoints
    load as they are."""
    m = MultModel({"state_dict": {}, "config": _pt_mult_config(pos_scale=pos_scale)})
    d = torch.as_tensor(pos_scale)
    assert torch.equal(m.rc.pos_scale, d) and torch.equal(m.pos_scale, d) and "pos_scale" not in m.state_dict()
    x = torch.tensor([[0.5, 150.0, 1.0, 0.0, 0.0, *F.normalize(torch.tensor([1.0, 0.6, 0.0]), dim=-1)]])
    want = x.clone()
    want[:, -3:] = torch.tensor([1.0, 0.6, 0.0]) * d
    assert torch.allclose(m.proj_in(x), m.proj_in_(want), atol=1e-5)


# ---- the layout [Density, (Z, A), Size]: a cube's Size is one value, a cuboid's its three edges -------------------

TOKENS = ["Density", ["Z", "A"], "Size"]   # tokens [Density, E_dep, (Z, A), Size, incoming, ...]
CUBE = [100.0, 100.0, 100.0]


def _raw(edges: list) -> tuple:
    """Returns ``prep``'s raw batch of two events, the slab event (``_slab_event``) and a 100 mm cube event entering
    at (-50, 20, 10) along +x, whose Size is ``edges`` (2, 3); and ``(cc, e_kin)``."""
    cc, e_kin = _slab_event()
    cube = cc.clone()
    cube[0, 0, 3:] = torch.tensor([-50.0, 20.0, 10.0])
    cube[0, 1, 3:] = torch.tensor([50.0, 40.0, 10.0])
    cc, e_kin = torch.cat((cc, cube)), torch.cat((e_kin, e_kin))
    particles = torch.cat((e_kin, cc, torch.tensor([22.0, 2212.0]).expand(2, 2).unsqueeze(-1)), -1)
    per_event = {"Density": torch.ones(2), "E_dep": torch.zeros(2), "Z": torch.full((2,), 18.0),
                 "A": torch.full((2,), 39.95), "Size": torch.tensor(edges)}
    m = torch.tensor([[0, 1], [0, 1]])   # the outgoing particle is generated, the incoming one is not
    return (particles, m, torch.ones(2, 2, dtype=torch.bool), per_event), cc, e_kin


def _prep_tokens(**kw) -> DataPrep:
    return DataPrep({"cutoff_mev": 10.0, "max_energy": 300.0, "manifold": MANIFOLD, "proj_ray": True,
                     "cond_scalars": TOKENS, **kw})


SLAB_SORTED = [100.0, 100.0, 10.0]   # the slab's edges longest first: its axes (y, z, x)


def test_prep_takes_a_cuboid_from_sizes_three_edges() -> None:
    """Differing edges make the layout a cuboid's: the Size token holds the 3 edges, longest first, the (Z, A) token
    both values, and each event's positions are what a fixed cuboid_dim of its sorted edges gives in that frame."""
    batch, cc, e_kin = _raw([SLAB, CUBE])
    prep = _prep_tokens()
    f, _, _ = prep(batch)
    assert prep.cond_dims == {"Size": 3}
    assert torch.equal(f[:, 3], torch.tensor([SLAB_SORTED + [1.0] * 4 + [0.0], CUBE + [1.0] * 4 + [0.0]]))
    assert torch.equal(f[0, 2], torch.tensor([18.0, 39.95, 1, 1, 1, 1, 1, 0]))
    assert torch.equal(_F(f).cond("Size"), torch.tensor([SLAB_SORTED, CUBE]))
    assert torch.equal(_F(f).cond("A"), torch.full((2,), 39.95))
    yzx = cc[..., [1, 2, 0, 4, 5, 3]]   # the slab event in its sorted frame
    for b, edges, c in ((0, SLAB_SORTED, yzx), (1, CUBE, cc)):   # (each DataPrep sets the global layout: last)
        want = _prep(edges).particle_tokens(c[b:b + 1], e_kin=e_kin[b:b + 1])[0]
        assert torch.allclose(f[b, 4:, :7], want, atol=1e-6)


def test_prep_stores_a_cuboid_the_same_whichever_way_its_axes_run() -> None:
    """The slab event with its x and y axes swapped, edges and coordinates, is stored as the same tokens."""
    batch, _, _ = _raw([SLAB, CUBE])
    particles, m, am, per_event = batch
    xy = [0, 2, 1, 3, 5, 4, 6, 7]   # [E, p (3), x (3), pdgid] with x and y swapped
    size = per_event["Size"].clone()
    size[0] = size[0, [1, 0, 2]]
    swapped = (torch.cat((particles[:1, :, xy], particles[1:])), m, am, {**per_event, "Size": size})
    assert torch.allclose(_prep_tokens()(batch)[0], _prep_tokens()(swapped)[0], atol=1e-6)


def test_prep_takes_three_equal_edges_as_a_cube() -> None:
    """Three equal edges in every event are a cube: one Size value, the tokens of a (B,) Size."""
    batch, _, _ = _raw([CUBE, CUBE])
    prep = _prep_tokens()
    f, _, _ = prep(batch)
    assert prep.cond_dims == {}
    batch[3]["Size"] = torch.tensor([100.0, 100.0])
    assert torch.equal(f, _prep_tokens()(batch)[0])
    with pytest.raises(ValueError, match="cube"):   # the layout is a cube's now: differing edges do not fit
        prep(_raw([SLAB, CUBE])[0])


def test_the_padded_dataset_reads_every_value_of_a_token() -> None:
    """The legacy padded dataset gives a name its own values: A next to Z in one token, Size's three edges."""
    ds = PaddedData(*_prep_tokens()(_raw([SLAB, CUBE])[0]))
    assert torch.equal(ds.cond("A"), torch.full((2,), 39.95))
    assert torch.equal(ds.cond("Size"), torch.tensor([SLAB_SORTED, CUBE]))


def test_packing_keeps_a_token_with_several_values() -> None:
    batch, _, _ = _raw([SLAB, CUBE])
    f, m, am = _prep_tokens()(batch)
    packed = pack(f, m, am, n_prefix=4)
    assert packed.prefix.shape == (2, 4, 3)
    assert all(torch.equal(a, b) for a, b in zip(packed.unpack(), (f, m, am)))
    assert torch.equal(packed.cond("Size"), torch.tensor([SLAB_SORTED, CUBE]))
    assert torch.equal(packed.edep, torch.zeros(2))


def test_padded_parts_of_different_cuboids_pack_and_join() -> None:
    """Padding stays one template whatever an event's edges, and parts whose prefix tokens hold several values join
    (their templates are NaN on those channels)."""
    parts = []
    for edges in ([SLAB, CUBE], [CUBE, SLAB]):
        (particles, m, am, per_event), _, _ = _raw(edges)
        padded = (F.pad(particles, (0, 0, 0, 1), value=float("nan")), F.pad(m, (0, 1)), F.pad(am, (0, 1)), per_event)
        parts.append(pack(*_prep_tokens()(padded), n_prefix=4))
    joined = concat(parts)
    assert len(joined) == 4 and torch.equal(joined.cond("Size")[2:], torch.tensor([CUBE, SLAB_SORTED]))


def _token_config(cuboid: bool = True, **model_conf) -> dict:
    """Returns ``_flow_config`` on the layout ``TOKENS``, a cuboid's Size unless ``cuboid`` is false."""
    cfg = _flow_config()
    cfg["model_conf"].update(cond_scalars=TOKENS, cond_dims={"Size": 3} if cuboid else {}, **model_conf)
    cfg["model_conf"]["model_args"].update(max_seq_l=9, ntypes=len(TOKENS) + 3)
    return cfg


@pytest.mark.parametrize("method", ["euler", "midpoint", "rk4"])
def test_the_field_sees_a_token_with_several_values_as_stored(method) -> None:
    """In a training step and in every field call of a solve, (Z, A) and Size reach the field as the dataset holds
    them: no map of the manifold touches them, while Density's filler is put on the spheres."""
    batch, _, _ = _raw([SLAB, CUBE])
    prep = _prep_tokens()
    packed = pack(*prep(batch), n_prefix=4)
    packed.norm_e(prep)
    ds = packed[torch.arange(2)]
    torch.manual_seed(0)
    m = LEGOLtng({"state_dict": {}, "config": {**_token_config(), "odeint_conf": {"method": method}}})
    seen, field = [], m.model.vf.forward
    m.model.vf.forward = lambda x, *a, **kw: seen.append(x.detach().clone()) or field(x, *a, **kw)
    m.train()
    m._step(ds, 0)
    m.eval()
    with torch.no_grad():
        m(ds)
    assert len(seen) > 2 and all(torch.equal(x[:, 2:4], ds.f.full[:, 2:4, :7]) for x in seen)
    assert torch.allclose(seen[0][:, 0, 1:], torch.full((2, 6), 3 ** -0.5))   # Density's filler on the spheres


def _head_chord_log_t(cond_scalars: list, **values) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns the base head's inputs ``(chord, log t)``, (2,) each, on a cuboid layout ``cond_scalars`` whose
    conditioning ``values`` are given by name: a proton in along +x through the centre of the -x face, two e- out."""
    model = LEGOLtng(_config(False, {"max_seq_l": 7}, cond_scalars=cond_scalars, cond_dims={"Size": 3}))
    f = torch.zeros(2, 7, 8)
    _F(f).non_p[..., 1:-1] = 1.0
    for name, value in values.items():
        _F(f).cond(name).copy_(torch.as_tensor(value))
    f[:, 4, :7] = torch.tensor([1.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0])
    f[:, 4, 7], f[:, 5:, 7] = 2212.0, 11.0
    f[:, 5:, 1:7] = F.normalize(torch.ones(2, 2, 6), dim=-1)
    m = torch.zeros(2, 7, dtype=torch.long)
    m[:, 1], m[:, 5:] = 1, 1
    cont, _, _ = model._head_inputs(DataStruct(f, m, torch.ones(2, 7, dtype=torch.bool)))
    return cont[:, 1], cont[:, 2]


@pytest.mark.parametrize("edges, chord", [(SLAB, 0.1), ([20.0, 100.0, 50.0], 0.2), ([100.0, 50.0, 20.0], 1.0)])
def test_base_head_reads_a_cuboids_edges(edges, chord) -> None:
    """Incoming along +x through the centre of the -x face: the chord is the x edge over the longest one, and the
    edge in ``t = Size * Density / X0`` is the longest one."""
    got, log_t = _head_chord_log_t(TOKENS, Density=3.0, Z=18.0, A=39.95, Size=edges)
    want = torch.log(max(edges) * 3.0 / radiation_length_gcm2(torch.tensor(18.0), torch.tensor(39.95)))
    assert torch.allclose(got, torch.full((2,), chord), atol=1e-6)
    assert torch.allclose(log_t, want.expand(2), atol=1e-5)


def _gen(tmp_path, cuboid: bool = True, mult: dict | None = None, **model_conf) -> GenerateOut:
    """Returns a generator of a tiny flow on ``_token_config`` (``model_conf`` keys set) and a multiplicity model of
    the config ``mult`` (None: ``_mult_config``)."""
    torch.manual_seed(0)
    cfg = _token_config(cuboid)
    cfg["model_conf"].update(model_conf)
    m = LEGOLtng({"state_dict": {}, "config": cfg})
    torch.save({"state_dict": m.model.vf.state_dict(), "config": cfg}, tmp_path / "flow.pt")
    return GenerateOut(str(tmp_path / "flow.pt"), str(_save_mult_ckpt(tmp_path, mult)), device="cpu")


def _g4(gen: GenerateOut, size: torch.Tensor, **scalars) -> dict:
    """Generates one event per gun, at (-5, 30, 0) and at (-50, 20, 10) along +x; ``scalars`` by name, Z and A given."""
    scalars = {"Z": torch.tensor([18.0]), "A": torch.tensor([39.95]), **scalars}
    with torch.no_grad():
        return gen.gen_model_w_g4_args(1, pos=torch.tensor([[-5.0, 30.0, 0.0], [-50.0, 20.0, 10.0]]),
                                       mom=torch.tensor([[1.0, 0.0, 0.0]]), energy=torch.tensor([150.0]),
                                       density=torch.tensor([1.0]), size=size, pdgids=torch.tensor([22]), **scalars)


def test_generate_traces_each_incoming_in_its_own_cuboid(tmp_path) -> None:
    """A cuboid model and a (B, 3) ``size``: each row's incoming is ray-traced onto its own cuboid, as ``prep``
    stores it; a cube's edge is taken as three equal ones."""
    gen = _gen(tmp_path, cuboid=True)
    out = _g4(gen, torch.tensor([SLAB, CUBE]))
    want = F.normalize(torch.tensor([[1.0, 0.6, 0.0], [1.0, 0.4, 0.2]]), dim=-1)
    assert torch.allclose(out["per_particle"]["Incoming"][:, 0, 4:7], want, atol=1e-5)
    assert torch.equal(out["per_event"]["Size"], torch.tensor([SLAB, CUBE]))
    assert torch.equal(_g4(gen, torch.tensor([100.0]))["per_event"]["Size"], torch.tensor([CUBE, CUBE]))


def test_generate_gives_a_cuboid_the_same_whichever_way_its_axes_run(tmp_path) -> None:
    """The slab with its x and y axes swapped, edges and gun alike, generates the same events with those axes
    swapped: both run in the frame of the edges longest first, and come back in the caller's."""
    gen = _gen(tmp_path, cuboid=True)

    def run(xy):
        torch.manual_seed(0)
        with torch.no_grad():
            return gen.gen_model_w_g4_args(4, pos=torch.tensor([[-5.0, 30.0, 0.0]])[:, xy],
                                           mom=torch.tensor([[1.0, 0.3, 0.0]])[:, xy], energy=torch.tensor([150.0]),
                                           density=torch.tensor([1.0]), size=torch.tensor([SLAB])[:, xy],
                                           pdgids=torch.tensor([22]), Z=torch.tensor([18.0]), A=torch.tensor([39.95]))

    a, b = run([0, 1, 2]), run([1, 0, 2])
    assert torch.equal(b["per_event"]["Size"], a["per_event"]["Size"][:, [1, 0, 2]])
    assert torch.equal(b["per_event"]["E_dep"], a["per_event"]["E_dep"])
    for k in ("Incoming", "Outgoing"):
        ta, tb = a["per_particle"][k], b["per_particle"][k]
        assert torch.allclose(tb, ta[..., [0, 2, 1, 3, 5, 4, 6, 7]], atol=1e-5, equal_nan=True)


def test_a_cube_model_takes_three_equal_edges_only(tmp_path) -> None:
    gen = _gen(tmp_path, cuboid=False)
    assert torch.equal(_g4(gen, torch.tensor([CUBE]))["per_event"]["Size"], torch.tensor([100.0, 100.0]))
    with pytest.raises(ValueError, match="cube"):
        _g4(gen, torch.tensor([SLAB]))


def test_canon_sym_takes_a_cubes_symmetry_or_a_cuboids() -> None:
    cube   = LEGOLtng({"state_dict": {}, "config": _token_config(False, canon_sym=True)})
    cuboid = LEGOLtng({"state_dict": {}, "config": _token_config(True, canon_sym=True)})
    assert type(cube.sym) is CubeSymmetry and type(cuboid.sym) is CuboidSymmetry and cuboid.rc.canon_sym


def test_the_flow_works_in_a_cuboids_canonical_frame() -> None:
    """``canon_sym`` on a cuboid: in the flow's frame the incoming position is in the (+, +) quadrant of the +x face
    and the Size token's numbers are swapped like the axes (the slab is left through its thin axis: 10 first);
    leaving the frame gives the stored tokens back."""
    batch, _, _ = _raw([SLAB, CUBE])
    prep = _prep_tokens()
    m = LEGOLtng({"state_dict": {}, "config": _token_config(canon_sym=True)})
    stored = pack(*prep(batch), n_prefix=4)[torch.arange(2)]
    ds_t, frame = m._enter_frame(stored)
    assert (ds_t.f.in_pos >= 0).all() and (ds_t.f.in_pos.argmax(-1) == 0).all()
    assert torch.equal(ds_t.f.cond("Size"), torch.tensor([[10.0, 100.0, 100.0], CUBE]))
    assert torch.equal(m._leave_frame(ds_t.f.full, ds_t, frame), stored.f.full)


def test_the_multiplicity_model_reads_a_cuboid_in_its_canonical_frame() -> None:
    """``mm_conf.canon_sym`` on a cuboid: an incoming particle whose position is on the +y face enters the input
    projection with y first, mirrored in x and z, the cuboid's edges in that order."""
    torch.manual_seed(0)
    m = MultModel({"state_dict": {}, "config": _pt_mult_config(cond_scalars=TOKENS, cond_dims={"Size": 3},
                                                               canon_sym=True)})
    mom, pos = F.normalize(torch.tensor([[0.2, 1.0, 0.3], [-0.4, 1.0, -0.2]]), dim=-1)
    x    = torch.cat((torch.tensor([1.0, 18.0, 39.95, 100.0, 50.0, 10.0, 0.5]), mom, pos)).unsqueeze(0)
    want = torch.cat((torch.tensor([1.0, 18.0, 39.95, 50.0, 100.0, 10.0, 0.5]),
                      mom[[1, 0, 2]] * torch.tensor([1, -1, -1]),
                      torch.tensor([50.0, 20.0, 10.0]))).unsqueeze(0)   # the position on the cube of half-edge 50
    assert torch.allclose(m.proj_in(x), m.proj_in_(want), atol=1e-6)


def test_generate_mirrors_the_events_of_a_mirrored_gun(tmp_path) -> None:
    """``canon_sym`` on a cuboid: a gun mirrored in x, y and z (which no rotation does) generates the mirrored
    events. The flow's frame decides that; the untrained multiplicity model samples the same counts for both guns
    with or without its own ``canon_sym``, which only runs here."""
    gen = _gen(tmp_path, canon_sym=True,
               mult=_pt_mult_config(cond_scalars=TOKENS, cond_dims={"Size": 3}, canon_sym=True))

    def run(mirror):
        torch.manual_seed(0)
        with torch.no_grad():
            return gen.gen_model_w_g4_args(4, pos=torch.tensor([[-5.0, 30.0, 10.0]]) * mirror,
                                           mom=torch.tensor([[1.0, 0.3, 0.2]]) * mirror, energy=torch.tensor([150.0]),
                                           density=torch.tensor([1.0]), size=torch.tensor([SLAB]),
                                           pdgids=torch.tensor([22]), Z=torch.tensor([18.0]), A=torch.tensor([39.95]))

    mirror = torch.tensor([-1.0, -1.0, -1.0])
    a, b = run(torch.ones(3)), run(mirror)
    assert torch.equal(b["per_event"]["E_dep"], a["per_event"]["E_dep"])
    assert torch.equal(b["per_event"]["Size"], torch.tensor([SLAB]).expand(4, 3))   # on the caller's axes again
    assert torch.isfinite(a["per_particle"]["Outgoing"]).any()
    for k in ("Incoming", "Outgoing"):
        want = a["per_particle"][k] * torch.cat((torch.ones(1), mirror, mirror, torch.ones(1)))
        assert torch.allclose(b["per_particle"][k], want, atol=1e-5, equal_nan=True)


def test_a_training_step_and_the_count_model_run_on_the_token_layout() -> None:
    batch, _, _ = _raw([SLAB, CUBE])
    prep = _prep_tokens()
    packed = pack(*prep(batch), n_prefix=4)
    packed.norm_e(prep)
    torch.manual_seed(0)
    m = LEGOLtng({"state_dict": {}, "config": _token_config()})
    m.train()
    assert torch.isfinite(m._step(packed[torch.arange(2)], 0))
    mult = MultModel({"state_dict": {}, "config": _pt_mult_config(cond_scalars=TOKENS, cond_dims={"Size": 3})})
    assert mult.proj_in_.in_features == 6 + 7   # Density, Z, A, 3 edges, the incoming token's 7


def test_a_cuboids_size_and_cuboid_dim_conflict() -> None:
    with pytest.raises(ValueError, match="cuboid_dim"):
        LEGOLtng({"state_dict": {}, "config": _token_config(True, cuboid_dim=SLAB)})


# ---- problem 4: a material token of pyg4lego's descriptors, the base head's X0 its own ---------------------------

MATERIAL = ["Density", ["ZoverA", "X0", "LambdaI", "wH"], "Size"]   # tokens [Density, E_dep, material, Size, ...]
WATER = [0.5551, 36.08, 75.4, 0.112]                                 # Z/A, X0 and lambda_I [g/cm2], w_H


def test_base_head_takes_a_materials_own_x0() -> None:
    """With an X0 conditioning scalar, t = Size * Density / X0 takes it, not Dahl's fit of Z and A."""
    _, log_t = _head_chord_log_t(MATERIAL, Density=1.0, Size=SLAB_SORTED, **dict(zip(MATERIAL[1], WATER)))
    assert torch.allclose(log_t, torch.log(torch.tensor(100.0 * 1.0 / 36.08)).expand(2), atol=1e-5)


def test_generate_takes_the_material_descriptors_by_name(tmp_path) -> None:
    gen = _gen(tmp_path, cond_scalars=MATERIAL)
    out = _g4(gen, torch.tensor([SLAB]), **dict(zip(MATERIAL[1], torch.tensor(WATER).reshape(4, 1))))
    assert all(torch.equal(out["per_event"][k], torch.full((2,), v)) for k, v in zip(MATERIAL[1], WATER))
