"""``MultLoader`` reads the incoming species' exact pdgid (int32 ``pdgid``): float32 rounds d (1000010020) and t
(1000010030) to one value and alpha (1000020040) to another id."""

from __future__ import annotations

import pytest
import torch

import legofmt.multiplicity.model as mm
from legofmt.data.struct import cond_scalars, vocab_index
from legofmt.data.load.packed import PackedData
from legofmt.multiplicity.model import MultLoader
from test_helpers import _mult_config

D, T, ALPHA = 1000010020, 1000010030, 1000020040


def _packed(guns: list[int]) -> PackedData:
    """Two events per gun: the gun, then a gamma."""
    n, P = 2 * len(guns), len(cond_scalars()) + 1
    gun = torch.tensor(guns).repeat_interleave(2)
    pid = torch.stack((gun, torch.full_like(gun, 22)), 1)
    tok = torch.ones(n, 2, 8)
    tok[..., 7] = pid.float()
    return PackedData(prefix=torch.ones(n, P), tokens=tok.reshape(-1, 8), offsets=torch.arange(n + 1) * 2,
                      pad_e0=torch.full((n,), float("nan")), pad_token=torch.ones(8), prefix_token=torch.ones(8),
                      n_prefix=P, L=P + 2, out_energy_mev=True, pdgid=pid.reshape(-1).int())


def _loader(monkeypatch, guns: list[int], ptypes_in: list[int]) -> MultLoader:
    monkeypatch.setattr(mm, "load_dataset", lambda **kw: _packed(guns))
    cfg = _mult_config()
    cfg["mm_conf"].update(ptypes=torch.tensor([22]), ptypes_in=torch.tensor(ptypes_in), max_out_particles=4, max_energy=300.0, train_inverse=False)
    return MultLoader(cfg)


def test_ion_guns_get_distinct_indices(monkeypatch) -> None:
    vocab = sorted([22, D, T, ALPHA])
    ld = _loader(monkeypatch, [D, T, ALPHA, 22], vocab)
    assert ld.pdgid_in_idx[::2].tolist() == [vocab.index(g) for g in (D, T, ALPHA, 22)]


def test_exact_guns_match_the_float32_expression(monkeypatch) -> None:
    guns, vocab = [22, 2212, 11, 2112], torch.tensor([11, 22, 2112, 2212])
    ld = _loader(monkeypatch, guns, vocab.tolist())
    assert torch.equal(ld.pdgid_in_idx, vocab_index(vocab, _packed(guns).incoming[:, -1].contiguous())[0])


def test_unknown_incoming_raises(monkeypatch) -> None:
    with pytest.raises(ValueError, match="not in ptypes_in"):
        _loader(monkeypatch, [D, T], [22, D])


def test_listed_shards_are_joined(monkeypatch) -> None:
    """``lds_args.shard`` listing several shards: their events joined, in the listed order."""
    shards = {0: [22, 2212], 1: [11]}
    monkeypatch.setattr(mm, "load_dataset", lambda shard=None, **kw: _packed(shards[shard]))
    cfg = _mult_config()
    cfg["mm_conf"].update(ptypes=torch.tensor([22]), ptypes_in=torch.tensor([11, 22, 2212]), max_out_particles=4,
                          max_energy=300.0, train_inverse=False)
    cfg["dl_conf"]["lds_args"]["shard"] = [0, 1]
    assert MultLoader(cfg).pdgid_in_idx[::2].tolist() == [1, 2, 0]
