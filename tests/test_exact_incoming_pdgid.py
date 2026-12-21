"""Exact incoming pdgids: float32 rounds d (1000010020) and t (1000010030) to one value, which matches both: the float
token channel gave each the sum of their E_dep margins and the widest outgoing margin of all. The packed file's int32
``pdgid`` field keeps them apart in ``norm_e``. ``GenerateOut`` reads the conditioning's species as vocabulary indices
on request (``cond_pid_is_idx``)."""

from __future__ import annotations

import copy

import torch

from legofmt.data.load.packed import PackedData
from legofmt.data.write.norm import DataPrep

from test_helpers import MANIFOLD, PACKED_COND
from test_physical_output import _cond, _gen

D, T, ALPHA = 1000010020, 1000010030, 1000020040
EDEP_MARGIN = {D: 1.0, T: 50.0, ALPHA: 20.0, 22: 5.0, 2212: 30.0, 11: 2.0}   # alpha's is not the widest
OUT_MARGIN = {D: {22: 3.0}, T: {22: 40.0}, ALPHA: {22: 90.0}, 22: {22: 0.0}, 2212: {22: 7.0}, 11: {22: 4.0}}


def _prep() -> DataPrep:
    return DataPrep({"cutoff_mev": 0.1, "manifold": MANIFOLD, "proj_ray": False, "cond_scalars": list(PACKED_COND),
                     "energy_kin": True, "max_energy": 2000.0, "edep_log_min": 1e-6, "edep_margin": True,
                     "edep_excess_mev": EDEP_MARGIN, "edep_cap_odds": 1000.0, "out_margin": True,
                     "out_excess_mev": OUT_MARGIN})


def _packed(guns: list[int]) -> PackedData:
    """Two events per gun at E_in 100 MeV: the gun, then a gamma; the same E_dep (6 MeV) and outgoing energy (20 MeV)."""
    n, P = 2 * len(guns), len(PACKED_COND) + 1
    gun = torch.tensor(guns).repeat_interleave(2)
    tok = torch.ones(n, 3, 8)
    tok[:, :, 0] = torch.tensor([100.0, 20.0, 20.0])
    pid = torch.stack((gun, torch.full_like(gun, 22), torch.full_like(gun, 22)), 1)
    tok[..., 7] = pid.float()                       # float32: d and t are one value
    tok[:, 2, 7] = 22.0
    prefix = torch.ones(n, P)
    prefix[:, 1] = 6.0
    pid = pid[:, :2]
    pk = PackedData(prefix=prefix, tokens=tok[:, :2].reshape(-1, 8).clone(), offsets=torch.arange(n + 1) * 2,
                    pad_e0=torch.full((n,), float("nan")), pad_token=torch.ones(8), prefix_token=torch.ones(8),
                    n_prefix=P, L=P + 2, out_energy_mev=True, pdgid=pid.reshape(-1).int())
    return pk


def test_ion_guns_take_their_own_margins() -> None:
    prep, pk = _prep(), _packed([D, T, ALPHA, 22])
    assert pk.tokens[0, 7] == pk.tokens[2 * 2, 7]            # d and t: one float32 value
    e_in = pk.incoming[:, 0].double()
    pid = pk.pdgids[pk.offsets[:-1]].long()
    want_edep = prep.norm_edep_margin(pk.edep.double(), e_in, pid).float()
    want_out = prep.norm_out_energy(torch.full((len(pk),), 20.0), e_in, pid, torch.full_like(pid, 22))
    pk.norm_e(prep)
    assert torch.equal(pk.edep, want_edep)
    assert torch.equal(pk.tokens[pk.offsets[:-1] + 1, 0], want_out)
    assert pk.edep[0] != pk.edep[2] and pk.tokens[1, 0] != pk.tokens[5, 0]   # d vs t: separate margins


def test_exact_values_are_bit_identical_to_before() -> None:
    """Without colliding ions channel 7 holds every id exactly: ``norm_e`` is the pre-change computation."""
    prep, new = _prep(), _packed([22, 2212, 11])
    old = copy.deepcopy(new)
    new.norm_e(prep)
    f = prep.norm_e(old._prefix_and_incoming(), inplace=True, out_mev=True)[0]   # the pre-change call: channel 7's pid
    out = torch.ones(old.tokens.shape[0], dtype=torch.bool)
    out[old.offsets[:-1]] = False                                                # the pre-change _norm_out_energy
    e_in, pid_in = (old.incoming[:, c].repeat_interleave(old.n_out) for c in (0, -1))
    old.tokens[out, 0] = prep.norm_out_energy(old.tokens[out, 0], e_in, pid_in, old.pdgids[out])
    old.prefix = f[:, :old.n_prefix, :1].reshape(old.prefix.shape).clone()
    old.tokens[old.offsets[:-1], 0] = f[:, old.n_prefix, 0]
    assert torch.equal(new.tokens, old.tokens) and torch.equal(new.prefix, old.prefix)


def test_a_file_without_the_int32_field_reads_channel_7() -> None:
    """A file from before the int32 ``pdgid`` field: alpha's float32 value in channel 7 finds alpha's own E_dep margin,
    whose pdgid rounds the same way, not the widest."""
    prep, pk = _prep(), _packed([ALPHA, 22])
    pk.pdgid = None
    pid = torch.tensor([ALPHA, ALPHA, 22, 22])
    want = prep.norm_edep_margin(pk.edep.double(), pk.incoming[:, 0].double(), pid).float()
    pk.norm_e(prep)
    assert torch.equal(pk.edep, want)


def test_generate_reads_cond_pid_as_index(tmp_path) -> None:
    """A prepped ``cond`` whose pdgid column holds the vocabulary index generates what the same ``cond`` with the
    pdgid does."""
    gen = _gen(tmp_path)
    cond = gen._model_cond(_cond(gen, 8), False)
    idx = cond.clone()
    idx[:, -1] = gen.model.convert_pdgids(cond[:, -1])
    outs = []
    for flag, c in ((False, cond), (True, idx)):
        gen.cond_pid_is_idx = flag
        with torch.no_grad():
            torch.manual_seed(0)
            outs.append(gen(c, prepped=True))
    for a, b in zip(*outs):
        torch.testing.assert_close(a, b, rtol=0, atol=0, equal_nan=True)   # NaN: padding


def test_norm_out_energy_block_by_block() -> None:
    """``_norm_out_energy`` 7 events or 1 event at a time is bit-identical to one block: events of 0 to 5 outgoing
    particles, ion guns, a margin per pair of species."""
    g, n = torch.Generator().manual_seed(0), 101
    offsets = torch.nn.functional.pad((torch.randint(0, 6, (n,), generator=g) + 1).cumsum(0), (1, 0))
    pid = torch.full((int(offsets[-1]),), 22)
    pid[offsets[:-1]] = torch.tensor([D, T, ALPHA, 22, 2212, 11])[torch.randint(0, 6, (n,), generator=g)]
    tokens = torch.ones(len(pid), 8)
    tokens[:, 0] = 1 + 60 * torch.rand(len(pid), generator=g)   # outgoing energies, MeV
    tokens[offsets[:-1], 0] = 100.0                              # incoming energies
    P = len(PACKED_COND) + 1
    pk = PackedData(prefix=torch.ones(n, P), tokens=tokens, offsets=offsets, pad_e0=torch.full((n,), float("nan")),
                    pad_token=torch.ones(8), prefix_token=torch.ones(8), n_prefix=P, L=P + 6, out_energy_mev=True,
                    pdgid=pid.int())
    prep, out = _prep(), []
    for kw in ({}, {"block": 7}, {"block": 1}):
        b = copy.deepcopy(pk)
        b._norm_out_energy(prep, **kw)
        out.append(b.tokens)
    assert not torch.equal(out[0], tokens) and torch.equal(out[0], out[1]) and torch.equal(out[0], out[2])
