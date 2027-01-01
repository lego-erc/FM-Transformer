"""Tests for ``mm_conf.passthrough_head``: a Bernoulli token that says "this particle did not interact".

In the data an event has ``E_dep == 0`` exactly when its incoming particle leaves unchanged (100 % coincident), and
only neutral incoming particles do so, so the head is masked to the neutral incoming species.
"""

from __future__ import annotations

import pytest
import torch

from legofmt.data.load.counts import MultBatch
from legofmt.legacy.mult_model import ResidualHead
from legofmt.multiplicity.model import MultModel
from legofmt.rng import EventRNG
from test_helpers import _pt_mult_model as _model


def _inputs(model: MultModel, pdgid_in_idx: int, n: int = 64):
    torch.manual_seed(1)
    return (torch.randn(n, model.rc.in_dim),
            torch.full((n,), pdgid_in_idx, dtype=torch.long))


def test_head_is_absent_by_default() -> None:
    assert _model().pt_head is None


def test_default_allowed_species_are_the_neutrals() -> None:
    m = _model(passthrough_head=True)
    # ptypes_in = [22, 211, 2112, 2212]; only the photon and the neutron
    assert m._pt_covered.tolist() == [True, False, True, False]


def test_allowed_species_can_be_overridden() -> None:
    m = _model(passthrough_head=True, passthrough_pdgids=[2112])
    assert m._pt_covered.tolist() == [False, False, True, False]


def test_a_covered_species_must_be_an_outgoing_one() -> None:
    """A pass-through event is its incoming particle, one of the outgoing species."""
    with pytest.raises(ValueError, match="pass-through species"):
        _model(passthrough_head=True, passthrough_pdgids=[2212])


def test_disabled_head_never_fires() -> None:
    m = _model()
    assert not m.sample_passthrough(*_inputs(m, 0)).any()


def test_charged_incoming_never_fires_however_large_the_logit() -> None:
    m = _model(passthrough_head=True)
    with torch.no_grad():
        m.pt_head[-1].bias.fill_(50.0)
    for charged in (1, 3):  # 211, 2212
        assert not m.sample_passthrough(*_inputs(m, charged)).any()
    for neutral in (0, 2):  # 22, 2112
        assert m.sample_passthrough(*_inputs(m, neutral)).all()


def test_a_fired_event_emits_exactly_the_incoming_particle() -> None:
    m = _model(passthrough_head=True)
    with torch.no_grad():
        m.pt_head[-1].bias.fill_(50.0)
    in_tok, idx = _inputs(m, 2)  # neutron in, ptypes index 2
    pt_mask = m.sample_passthrough(in_tok, idx)
    counts = m(in_tok, idx, pt_mask=pt_mask)
    assert counts[:, 2].eq(1).all()
    assert counts[:, [0, 1]].eq(0).all()


def test_skipping_nothing_reproduces_the_plain_decode() -> None:
    """The head must not change the counts of an event whose pass-through flag is not set."""
    m = _model(passthrough_head=True)
    in_tok, idx = _inputs(m, 2)
    torch.manual_seed(5)
    a = m(in_tok, idx)
    torch.manual_seed(5)
    b = m(in_tok, idx, pt_mask=torch.zeros(len(in_tok), dtype=torch.bool))
    assert torch.equal(a, b)


def test_partial_skip_leaves_the_decoded_rows_untouched() -> None:
    m = _model(passthrough_head=True)
    in_tok, idx = _inputs(m, 2, n=8)
    pt_mask = torch.tensor([True, False] * 4)
    counts = m(in_tok, idx, pt_mask=pt_mask, rng=EventRNG(torch.arange(8)))
    assert counts[pt_mask][:, 2].eq(1).all()
    assert counts[pt_mask][:, [0, 1]].eq(0).all()
    assert torch.equal(counts[~pt_mask], m(in_tok, idx, rng=EventRNG(torch.arange(8)))[~pt_mask])


def test_training_step_consumes_the_passthrough_label() -> None:
    m = _model(passthrough_head=True)
    m.trainer = None
    n = 8
    in_tok = torch.randn(n, m.rc.in_dim)
    counts = torch.randint(0, m.rc.n_counts, (n, m.rc.n_ptypes))
    idx = torch.zeros(n, dtype=torch.long)
    lo = m.training_step(MultBatch(in_tok, counts, idx, torch.zeros(n, dtype=torch.bool)), 0)
    hi = m.training_step(MultBatch(in_tok, counts, idx, torch.ones(n, dtype=torch.bool)), 0)
    assert torch.isfinite(lo) and torch.isfinite(hi)
    assert not torch.allclose(lo, hi)


def test_training_step_without_the_head_needs_no_label() -> None:
    m = _model()
    m.trainer = None
    n = 8
    batch = MultBatch(torch.randn(n, m.rc.in_dim),
                      torch.randint(0, m.rc.n_counts, (n, m.rc.n_ptypes)),
                      torch.zeros(n, dtype=torch.long))
    assert torch.isfinite(m.training_step(batch, 0))


def test_head_is_nonlinear_in_the_conditioning() -> None:
    """A bare ``Linear`` would compose with ``proj_in`` into one affine map, which cannot bend from 86 % pass-through
    at low density to 24 % at high density."""
    m = _model(passthrough_head=True)
    x = torch.zeros(7, m.rc.in_dim)
    x[:, 0] = torch.linspace(1.0, 10.0, 7)
    idx = torch.zeros(7, dtype=torch.long)
    with torch.no_grad():
        logit = m.pt_head(m.proj_in(x) + m.embd_pp_(idx)).squeeze(-1)
    slopes = torch.diff(logit) / torch.diff(x[:, 0])
    assert not torch.allclose(slopes, slopes[0], rtol=1e-3)


def test_passthrough_dim_is_configurable() -> None:
    m = _model(passthrough_head=True, passthrough_dim=8)
    assert m.pt_head[0].out_features == 8


def _count_batch(m, n=64, seed=3):
    torch.manual_seed(seed)
    return (torch.randn(n, m.rc.in_dim),
            torch.randint(0, m.rc.n_counts, (n, m.rc.n_ptypes)),
            torch.zeros(n, dtype=torch.long))


def _trunk(m, in_tok, counts, idx):
    """Returns ``(in_embd, out)``, the incoming embedding and the trunk's outputs of training's teacher-forced pass."""
    in_embd = m.proj_in(in_tok) + m.embd_pp_(idx)
    seq = torch.cat((in_embd.unsqueeze(1), m.embd_in_(counts[:, : m.rc.n_ptypes - 1] + m._in_offsets)), dim=1)
    return in_embd, m.model(seq, mask=None, condition=in_embd)


def test_count_loss_ignores_passthrough_rows() -> None:
    """The counts are modelled as P(counts | interacted): changing the count targets of the events the pass-through
    token owns must not move the loss. Trained on them, the trunk would also produce their single outgoing particle,
    on top of the token."""
    m = _model(passthrough_head=True)
    m.trainer = None
    in_tok, counts, idx = _count_batch(m)
    label = torch.arange(len(in_tok)) % 2 == 0
    a = m.training_step(MultBatch(in_tok, counts, idx, label), 0)
    masked = counts.clone()
    masked[::2] = (counts[::2] + 1) % m.rc.n_counts
    assert torch.allclose(a, m.training_step(MultBatch(in_tok, masked, idx, label), 0))
    kept = counts.clone()
    kept[1::2] = (counts[1::2] + 1) % m.rc.n_counts
    assert not torch.allclose(a, m.training_step(MultBatch(in_tok, kept, idx, label), 0))


def test_a_passthrough_row_the_token_cannot_own_still_trains_the_decoder() -> None:
    m = _model(passthrough_head=True)
    m.trainer = None
    in_tok, counts, _ = _count_batch(m)
    idx = torch.full((len(in_tok),), 1, dtype=torch.long)  # 211, charged
    label = torch.ones(len(in_tok), dtype=torch.bool)
    a = m.training_step(MultBatch(in_tok, counts, idx, label), 0)
    other = (counts + 1) % m.rc.n_counts
    assert not torch.allclose(a, m.training_step(MultBatch(in_tok, other, idx, label), 0))


def test_an_unmasked_batch_is_the_plain_cross_entropy() -> None:
    m = _model()
    m.trainer = None
    in_tok, counts, idx = _count_batch(m)
    logits = torch.einsum("bsh,shp->bsp", _trunk(m, in_tok, counts, idx)[1], m.proj_out_w) + m.proj_out_b
    expect = torch.nn.functional.cross_entropy(logits.reshape(-1, m.rc.n_counts), counts.reshape(-1))
    assert torch.allclose(m.training_step(MultBatch(in_tok, counts, idx), 0), expect, atol=1e-6)


def test_validation_rolls_out_with_the_token() -> None:
    m = _model(passthrough_head=True)
    with torch.no_grad():
        m.pt_head[-1].bias.fill_(50.0)
    in_tok, counts, _ = _count_batch(m, n=16)
    idx = torch.full((16,), 2, dtype=torch.long)  # neutron in, ptypes index 2
    m.on_validation_epoch_start()
    m.validation_step((in_tok, counts, idx), 0)
    assert m._val_sums[0].tolist() == [0.0, 0.0, 16.0]


def test_validation_repeats_and_leaves_the_training_noise() -> None:
    """The same weights sample the same counts at every check, and validation does not shift the training noise."""
    m = _model(passthrough_head=True)
    in_tok, counts, _ = _count_batch(m, n=64)
    idx = torch.full((64,), 2, dtype=torch.long)
    before, sums = torch.get_rng_state(), []
    for _ in range(2):
        m.on_validation_epoch_start()
        m.validation_step((in_tok, counts, idx), 0)
        sums.append(m._val_sums[0].clone())
        torch.rand(1)
    assert torch.equal(*sums)
    torch.set_rng_state(before)
    m.validation_step((in_tok, counts, idx), 0)
    assert torch.equal(torch.get_rng_state(), before)


def test_deep_head_is_residual_and_configurable() -> None:
    m = _model(passthrough_head=True, passthrough_depth=2, passthrough_dim=32)
    assert isinstance(m.pt_head, ResidualHead)
    assert len(m.pt_head.blocks) == 2
    assert m.pt_head.blocks[0][1].out_features == 32
    in_tok, idx = _inputs(m, 2)
    assert m.pt_head(m.proj_in(in_tok) + m.embd_pp_(idx)).shape == (len(in_tok), 1)
    with torch.no_grad():
        m.pt_head.out[-1].bias.fill_(50.0)
    assert m.sample_passthrough(in_tok, idx).all()


def test_trunk_head_sampling_matches_training_slot0() -> None:
    """The trunk is causal, so its first output sees only the incoming embedding: the sampler's one-token pass must
    equal training's first output (``out[:, 0]`` of ``_teacher_logits``), whatever the counts."""
    m = _model(passthrough_head=True, passthrough_on="trunk").eval()
    in_tok, counts, idx = _count_batch(m, n=16)
    with torch.no_grad():
        in_embd, out = _trunk(m, in_tok, counts, idx)
        train_slot0 = out[:, 0]
        sample_slot0 = m.model(in_embd.unsqueeze(1), mask=None, condition=in_embd)[:, 0]
    assert torch.allclose(train_slot0, sample_slot0, atol=1e-5)


def test_trunk_head_trains_the_trunk_and_in_embd_head_does_not() -> None:
    """With every event a pass-through, the count loss has zero weight: any gradient that reaches the trunk comes
    from the pass-through BCE alone."""
    def trunk_grad(**mm):
        m = _model(passthrough_head=True, **mm)
        m.trainer = None
        in_tok, counts, _ = _count_batch(m, n=16)
        idx = torch.full((16,), 2, dtype=torch.long)  # neutron: the head covers it
        m.training_step(MultBatch(in_tok, counts, idx, torch.ones(16, dtype=torch.bool)), 0).backward()
        return max(float(p.grad.abs().max()) for p in m.model.parameters()
                   if p.grad is not None)
    assert trunk_grad(passthrough_on="trunk") > 0.0
    assert trunk_grad() == 0.0
