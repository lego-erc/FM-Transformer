"""Offline tests of :class:`legofmt.legacy.direct.GenerateOutDirect` and ``GenerateIn``, end to end on tiny checkpoints
written to disk (no HF download) and a synthetic ``cond``."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from legofmt.config_checks import check_mult_fits_flow
from legofmt.data.struct import _F
from legofmt.legacy.direct import GenerateOutDirect, LEGOLtngDirect
from legofmt.main.generate import GenerateIn, GenerateOut, mult_energy_scale
from test_helpers import _gun_cond, _mult_config, _save_flow_ckpt, _save_mult_ckpt


@pytest.fixture(scope="module")
def generator(tmp_path_factory: pytest.TempPathFactory) -> GenerateOutDirect:
    tmp = tmp_path_factory.mktemp("direct_ckpts")
    return GenerateOutDirect(str(_save_flow_ckpt(tmp, cls=LEGOLtngDirect)), str(_save_mult_ckpt(tmp)), device="cpu")


def test_instantiation(generator: GenerateOutDirect) -> None:
    assert isinstance(generator.model, torch.nn.Module)
    assert generator.pdgids.numel() > 0
    assert generator.max_seq_l > 3


@torch.no_grad()
def test_forward_shapes(generator: GenerateOutDirect) -> None:
    sols, mask, attn_mask = generator(_gun_cond(generator.pdgids[0].item(), batch=2))
    L = generator.max_seq_l
    assert sols.shape == (2, L, 8)
    assert mask.shape == attn_mask.shape == (2, L)
    assert torch.isfinite(sols[attn_mask]).all(), "non-finite values at attended slots"


@torch.no_grad()
def test_unknown_incoming_pdgid_raises(generator: GenerateOutDirect) -> None:
    """An incoming species outside the multiplicity model's ``ptypes_in`` must raise: relabelled as its
    ``searchsorted`` neighbour, it would silently generate another species' event."""
    cond = _gun_cond(generator.pdgids[0].item(), batch=2)
    cond[0, -1] = 2112.0  # neighbour of 2212 in ptypes_in = (22, 211, 2212)
    with pytest.raises(ValueError, match="ptypes_in"):
        generator(cond)


@torch.no_grad()
def test_saturation_refill_adds_no_unpredicted_species(generator: GenerateOutDirect, monkeypatch) -> None:
    """Counts (22: 5, 211: 1) exceed the 4 outgoing slots, and flooring the rescaled counts (3, 0) frees one slot.
    Its species must be sampled in proportion to the counts: never 2212, which the multiplicity model did not
    predict."""
    B = 2000
    monkeypatch.setattr(type(generator.gen_mult), "forward",
                        lambda self, in_tok, pid, pt_mask=None, rng=None: torch.tensor([[5, 1]]).expand(B, -1))
    cond = generator._to_flow_scales(_gun_cond(generator.pdgids[0].item(), batch=B), prepped=False)
    cond_fm, _, attn = generator.gen_batch(cond, passthrough=False)
    out_idx = _F(cond_fm).out_p[..., -1]
    assert (attn[:, generator.n_prefix + 1:].sum(-1) == 4).all()
    assert not (out_idx == 3).any(), "a 2212 (flow index 3) was refilled"


def _counts_of(out_pid: torch.Tensor) -> list:
    """Returns each event's outgoing count per species of the multiplicity model's ``ptypes`` = (22, 211)."""
    return torch.stack([(out_pid == p).sum(1) for p in (22, 211)], dim=1).tolist()


@torch.no_grad()
def test_gt_mult_replaces_the_sampled_counts(generator: GenerateOutDirect, monkeypatch) -> None:
    """``gt_mult`` takes the place of the multiplicity model's sample, so that the flow is evaluated on its own: the
    multiplicity model is not run, the slots hold exactly the given counts, and no event is a pass-through."""
    def sampled(*args, **kwargs):
        raise AssertionError("the multiplicity model was sampled")
    monkeypatch.setattr(type(generator.gen_mult), "forward", sampled)
    monkeypatch.setattr(type(generator.gen_mult), "sample_passthrough", sampled)
    gt_mult = torch.tensor([[2, 1], [0, 3], [1, 0]])

    sols, mask, _ = generator(_gun_cond(generator.pdgids[0].item(), batch=3), gt_mult=gt_mult)

    assert _counts_of(generator.pdgids_of(_F(sols).out_p[..., -1])) == gt_mult.tolist()
    assert (mask.sum(-1) > 0).all(), "an event generates nothing: it was treated as a pass-through"


def test_an_unknown_incoming_species_raises(generator: GenerateOutDirect) -> None:
    """A species outside the flow's ``pdgids`` raises: its token would be the padding species'. With ``gt_mult`` no
    multiplicity model checks it."""
    with pytest.raises(ValueError, match="incoming pdgid"):
        generator(_gun_cond(1000010020, batch=1), gt_mult=torch.tensor([[1, 1]]))


def test_a_cubes_count_model_does_not_pair_with_a_cuboids_flow() -> None:
    pdgids = torch.tensor([22, 211])
    mult = SimpleNamespace(cond_scalars=("Density", "Size"), mm_conf={}, dl_conf={},   # as a checkpoint without dl_conf
                           passthrough_head=False, ptypes=pdgids)
    flow = SimpleNamespace(cond_scalars=("Density", "Size"), max_energy=1e3, cutoff_mev=0.1, pdgids_template=pdgids,
                           config={"model_conf": {"cond_dims": {"Size": 3}}}, exclude_passthrough=False)
    with pytest.raises(ValueError, match="cond_dims"):
        check_mult_fits_flow(mult, flow)
    mult.mm_conf["cond_dims"] = {"Size": 3}
    check_mult_fits_flow(mult, flow)
    assert mult_energy_scale(mult, flow) == 1.0   # neither names a max_energy of its own
    flow.exclude_passthrough = True
    with pytest.warns(UserWarning, match="passthrough_head"):
        check_mult_fits_flow(mult, flow)
    mult.ptypes, flow.exclude_passthrough = torch.tensor([22, 2112]), False
    with pytest.warns(UserWarning, match="2112"):
        check_mult_fits_flow(mult, flow)


@torch.no_grad()
def test_gt_mult_through_the_g4_arguments(generator: GenerateOutDirect) -> None:
    """``gen_model_w_g4_args`` takes ``gt_mult`` per generated event: ``B * n`` rows, in the events' order."""
    gt_mult = torch.tensor([[1, 1], [0, 2], [3, 0], [2, 2]])   # 2 energies, n = 2 events each

    out = generator.gen_model_w_g4_args(
        2, torch.tensor([[0.0, 0.0, -1.0]]), torch.tensor([[0.0, 0.0, 1.0]]), torch.tensor([150.0, 300.0]),
        torch.tensor([1.0]), torch.tensor([1.0]), generator.pdgids[:1], gt_mult=gt_mult)

    assert _counts_of(generator.pdgids_of(out["per_particle"]["Outgoing"][..., -1])) == gt_mult.tolist()


@torch.no_grad()
@pytest.mark.parametrize("shape", [(3, 3), (2, 2)])   # a species too many; an event too few
def test_gt_mult_of_another_shape_raises(generator: GenerateOutDirect, shape: tuple) -> None:
    """``gt_mult`` is one row per event and one column per species of ``ptypes``. A column too many would be
    read as if it were not there, and the events would be generated from the wrong counts."""
    with pytest.raises(ValueError, match="gt_mult"):
        generator(_gun_cond(generator.pdgids[0].item(), batch=3), gt_mult=torch.ones(shape, dtype=torch.long))


def _fake_shower(B: int = 2, L: int = 7) -> tuple:
    """Returns a synthetic batch ``(f, m, am)`` with raw PDG ids in the pdgid channel, as a dataset batch has them."""
    f = torch.zeros(B, L, 8)
    f[:, 0, 0] = 1.0
    _F(f).non_p[..., 1:-1] = 1.0
    f[:, 3:, 0] = 0.5
    g = torch.Generator().manual_seed(0)
    f[:, 3:, 1:4] = torch.nn.functional.normalize(torch.randn(B, L - 3, 3, generator=g), dim=-1)
    f[:, 3:, 4:7] = torch.nn.functional.normalize(torch.randn(B, L - 3, 3, generator=g), dim=-1)
    f[:, 3:, 7] = torch.tensor([22.0, 211.0, 22.0, 211.0])
    m = torch.zeros(B, L, dtype=torch.long)
    m[:, 3:] = 1
    am = torch.ones(B, L, dtype=torch.bool)
    return f, m, am


@torch.no_grad()
def test_generate_in_smoke(tmp_path_factory: pytest.TempPathFactory) -> None:
    """``GenerateIn`` infers the incoming particle from a batch with raw PDG ids, on tiny offline checkpoints."""
    tmp = tmp_path_factory.mktemp("in_ckpts")
    gen_in = GenerateIn(
        str(_save_flow_ckpt(tmp)), str(_save_mult_ckpt(tmp)), device="cpu",
    )
    in_p = gen_in(_fake_shower())
    assert in_p.shape == (2, 1, 8)
    assert torch.isfinite(in_p).all(), "non-finite incoming features"
    raw_ids = in_p[..., -1].flatten().long()
    assert all(i in gen_in.pdgids for i in raw_ids), raw_ids


@torch.no_grad()
def test_the_incoming_species_does_not_depend_on_the_padding(tmp_path, monkeypatch) -> None:
    """Generated events have NaN padding: a model that attended to it would give NaN logits, i.e. always species 0."""
    gen_in = GenerateIn(str(_save_flow_ckpt(tmp_path)), str(_save_mult_ckpt(tmp_path)), device="cpu")
    seen, predict = [], gen_in.gen_mult.inv.forward
    monkeypatch.setattr(gen_in.gen_mult.inv, "forward", lambda *a: seen.append(predict(*a)) or seen[-1])
    f, m, am = _fake_shower()
    am[:, -2:] = False
    for padding in (0.0, torch.nan):
        f[:, -2:, :7] = padding
        gen_in((f, m, am))
    assert torch.isfinite(seen[0]).all() and torch.equal(*seen)


def test_pdgids_of_is_exact_for_nuclei(generator: GenerateOutDirect, monkeypatch) -> None:
    """The output's species indices map to exact int64 PDG ids: a float32 channel would round a nucleus' 10 digits."""
    monkeypatch.setattr(generator.model, "pdgids_template", torch.tensor([22, 1000010020, 1000010030]))
    assert generator.pdgids_of(torch.tensor([[0.0, 2.0, 3.0]])).tolist() == [[0, 1000010020, 1000010030]]


@torch.no_grad()
def test_the_count_model_reads_the_energy_on_its_own_scale(tmp_path) -> None:
    """A multiplicity model with its own ``max_energy`` reads 150 MeV as ln(E / cutoff) / ln(max_energy / cutoff)."""
    cfg = _mult_config()
    cfg["mm_conf"]["max_energy"] = 1000.0                     # the flow's is 300, the cutoff 10 MeV
    gen = GenerateOut(str(_save_flow_ckpt(tmp_path)), str(_save_mult_ckpt(tmp_path, cfg)), device="cpu")
    mult_in, _ = gen._to_mult_input(gen._to_flow_scales(_gun_cond(22, e_mev=150.0, batch=2), False))
    want = torch.full((2,), math.log(150.0 / 10.0) / math.log(1000.0 / 10.0))
    torch.testing.assert_close(mult_in[:, gen.n_cond], want)
