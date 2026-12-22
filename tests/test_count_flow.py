"""Tests for ``CountFlow`` (``mm_conf.kind: count_flow``): the count classes, the exact evidence and the state's step,
the joint distribution, ``log_prob`` against the samples, the loss, the keyed draws and the way into ``GenerateOut``."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from legofmt.main.generate import GenerateOut
from legofmt.multiplicity import count_flow
from legofmt.multiplicity.count_flow import (CountFlow, bayes_step, class_counts, count_class, evidence, mult_model,
                                             signal)
from legofmt.multiplicity.model import MultModel
from legofmt.rng import EventRNG
from test_helpers import _pt_mult_config, _save_flow_ckpt, write_two_dirs

COUNT_MAX = [3, 1, 2]


def _config(**mm) -> dict:
    cfg = _pt_mult_config(**{"kind": "count_flow", "event_types": 4, "count_max": COUNT_MAX, "h_dim": 16,
                             "ptypes": torch.tensor([22, 211, 2112]), "ptypes_in": torch.tensor([22, 211, 2112, 2212]),
                             **mm})
    cfg["opt_conf"] = {"opt": "muon", "lr": 1e-3, "weight_decay": 0.01}
    return cfg


def _model(**mm) -> CountFlow:
    """Returns a seeded count flow with random (not near-zero) output maps, so that its species depend on each other."""
    torch.manual_seed(0)
    m = mult_model({"state_dict": {}, "config": _config(**mm)})
    for p in m._count_params():
        torch.nn.init.normal_(p, std=0.5)
    return m


def _batch(m, B: int = 32):
    g = torch.Generator().manual_seed(5)
    counts = (torch.rand(B, 3, generator=g) * (torch.tensor(m.rc.count_max) + 1)).long()
    return (torch.randn(B, m.rc.in_dim, generator=g), counts, torch.randint(0, 4, (B,), generator=g),
            torch.randint(0, 2, (B,), generator=g).float())


def test_the_keyword_picks_the_model() -> None:
    assert type(mult_model({"state_dict": {}, "config": _pt_mult_config()})) is MultModel
    assert type(mult_model({"state_dict": {}, "config": _config()})) is CountFlow


def test_a_fresh_config_with_an_unknown_keyword_is_refused(tmp_path) -> None:
    _, pk, _ = write_two_dirs(tmp_path)
    cfg = {"mm_conf": {"kind": "flow", "h_dim": 16, "n_layers": 1, "n_heads": 2},
           "dl_conf": {"lds_args": {"data": str(pk)}}}
    with pytest.raises(ValueError, match="kind"):
        mult_model(cfg)


def test_a_fresh_config_reads_its_counts_from_the_data(tmp_path) -> None:
    """The count range and the starting class frequencies come from the training data; the legacy options stay off."""
    _, pk, _ = write_two_dirs(tmp_path)
    m = mult_model({"mm_conf": {"kind": "count_flow", "h_dim": 16, "n_layers": 1, "n_heads": 2},
                    "dl_conf": {"lds_args": {"data": str(pk)}, "bs": 2, "num_workers": 0}})
    counts = m.rc.data.counts.long()
    assert m.rc.count_max == counts.amax(0).tolist() and m.inv is None and m.pt_on_trunk
    share = torch.bincount(counts[:, 0], minlength=3)[:3] / len(counts)
    torch.testing.assert_close(m.model.bias_out[0].exp()[:3], share)
    m.setup("fit")
    assert m.training_step(next(iter(m.train_dataloader())), 0).isfinite()


def test_classes_partition_the_counts() -> None:
    """Every count lies in its class, the classes are consecutive, exact below 32 and at most 1/16 wide above."""
    n = torch.arange(5000)
    k = count_class(n)
    low, width = class_counts(k)
    assert ((low <= n) & (n < low + width)).all()
    assert set(k.diff().tolist()) == {0, 1} and k[0] == 0
    assert (width[:32] == 1).all() and (width <= (n / 16).clamp(min=1)).all()


def test_the_state_carries_the_evidence_of_its_time() -> None:
    """``bayes_step`` from a state at r to r' gives r' g + noise of unit variance: the state drawn at r' directly."""
    g, r1, r2 = torch.tensor(1.3), signal(torch.tensor(0.3)), signal(torch.tensor(0.6))
    gen = torch.Generator().manual_seed(0)
    e1, e2 = torch.randn(2, 400_000, generator=gen)
    z = bayes_step(r1 * g + e1, r1, r2, g, e2)
    assert abs((z.mean() - r2 * g).item()) < 0.01 and abs(z.std().item() - 1) < 0.01
    assert signal(torch.tensor(0.0)) == 0
    k = evidence(torch.tensor([[50 * 0.6931]]), torch.tensor([[50.0]]), torch.log1p(torch.arange(5.0))).argmax()
    assert k == 1   # z = r log 2 at a large r: one particle


def test_log_prob_is_a_distribution_over_the_counts() -> None:
    """The joint probabilities of all possible count vectors add up to 1 for every incoming particle."""
    m = _model()
    grid = torch.cartesian_prod(*(torch.arange(n + 1) for n in COUNT_MAX))
    x, _, pid, _ = _batch(m, 3)
    p = torch.stack([m.log_prob(x[i:i + 1].expand(len(grid), -1), grid, pid[i:i + 1].expand(len(grid))).exp().sum()
                     for i in range(3)])
    torch.testing.assert_close(p, torch.ones(3))
    beyond = torch.tensor([[4, 0, 0], [0, 2, 0], [0, 0, 900]])   # above the species' largest counts
    assert (m.log_prob(x, beyond, pid) == float("-inf")).all()


def test_log_prob_matches_sampling_frequencies_and_the_species_are_dependent() -> None:
    m, n = _model(), 40_000
    x, _, pid, _ = _batch(m, 1)
    torch.manual_seed(11)
    counts = m((x.expand(n, -1), None, pid.expand(n)))
    grid = torch.cartesian_prod(*(torch.arange(c + 1) for c in COUNT_MAX))
    p    = m.log_prob(x.expand(len(grid), -1), grid, pid.expand(len(grid))).exp()
    freq = (counts.unsqueeze(1) == grid).all(-1).double().mean(0)
    assert ((freq - p).abs() <= 5 * (p * (1 - p) / n) ** 0.5 + 1e-4).all()
    p = p.reshape(4, 2, 3)
    assert (p - torch.einsum("i,j,k->ijk", p.sum((1, 2)), p.sum((0, 2)), p.sum((0, 1)))).abs().max() > 1e-3


def test_wide_counts_are_scored_per_count() -> None:
    """A class of several counts shares its probability among them, and samples reach all of them."""
    m = _model(count_max=[200, 1, 2], max_count=201)
    x, _, pid, _ = _batch(m, 1)
    grid = torch.cartesian_prod(torch.arange(201), torch.arange(2), torch.arange(3))
    p = m.log_prob(x.expand(len(grid), -1), grid, pid.expand(len(grid))).exp()
    assert p.sum() <= 1 + 1e-5   # the last class reaches beyond 200
    assert torch.allclose(p.reshape(201, -1)[64], p.reshape(201, -1)[67])   # 64 .. 67 are one class


def test_the_steps_agree_with_each_other() -> None:
    """A network that ignores its state gives the same distribution for any number of steps: the evidence alone is
    exact. Here one type and no species input, so every step draws from P(k) E, which the steps before leave at P(k)."""
    m = _model(event_types=1, n_layers=1)
    with torch.no_grad():
        for p in (m.model.count_in, m.model.film.weight, m.model.film_s, m.model.count_out, m.model.shape_out):
            p.zero_()
    x, _, pid, _ = _batch(m, 1)
    n = 60_000
    means = []
    for steps in (1, 5):
        m.rc = replace(m.rc, steps=steps)
        torch.manual_seed(3)
        means.append(m((x.expand(n, -1), None, pid.expand(n))).double().mean(0))
    assert (means[0] - means[1]).abs().max() < 0.02


def test_log_prob_refuses_several_steps() -> None:
    m = _model(steps=4)
    x, counts, pid, _ = _batch(m)
    with pytest.raises(NotImplementedError, match="steps"):
        m.log_prob(x, counts, pid)


def test_the_loss_trains_every_parameter_and_falls() -> None:
    m = _model(passthrough_head=True, passthrough_on="trunk")
    batch = _batch(m, 256)
    m.train()
    losses = []
    for step in range(30):
        torch.manual_seed(step)
        loss = m.training_step(batch, step)
        m.opt.zero_grad(); loss.backward(); m.opt.step()
        losses.append(loss.item())
    assert all(p.grad is not None and p.grad.isfinite().all() for p in m.parameters())
    assert sum(losses[-5:]) < sum(losses[:5])


def test_the_loss_is_the_likelihood_of_the_events(monkeypatch) -> None:
    """With every event at ``tau = 0`` the loss is ``-log_prob`` per species: the counts and the pass-through flag weigh
    as in the probability of the event. With the training's times the pass-through term is the same on average."""
    m = _model(passthrough_head=True)
    x, counts, pid, pt = _batch(m, 4096)
    terms, exact = {}, -m.log_prob(x, counts, pid, pt.bool() & m._pt_pdgid_allowed[pid]).mean() / 3
    monkeypatch.setattr(m, "_log_losses", lambda total, **parts: terms.update(parts))
    mean = torch.stack([(m.training_step((x, counts, pid, pt), 0), terms["passthrough"])[1] for _ in range(20)]).mean()
    monkeypatch.setattr(count_flow, "AT_START", 1 - 1e-6)
    torch.testing.assert_close(m.training_step((x, counts, pid, pt), 0), exact, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(mean, terms["passthrough"], atol=0, rtol=0.03)


def test_the_last_training_time_is_finite(monkeypatch) -> None:
    """The latest time a batch can draw rounds to 1 in fp32, where the state would be infinite."""
    m = _model()
    batch = _batch(m, 8192)
    monkeypatch.setattr(torch, "rand", lambda *a, **k: torch.full(a, 1 - 2 ** -24))
    assert m.training_step(batch, 0).isfinite()


def test_the_pass_through_head_does_not_see_the_counts() -> None:
    """The head trains at ``tau = 0`` only, where the network's input is the same for all counts."""
    m = _model(passthrough_head=True, passthrough_on="trunk")
    x, counts, pid, _ = _batch(m)
    h_in = m.proj_in(x) + m.embd_pp_(pid)
    a = m._start(h_in, count_class(counts))[0][:, 0]
    torch.testing.assert_close(a, m._start(h_in, count_class(counts.flip(0)))[0][:, 0])
    torch.testing.assert_close(a, m._slot0(h_in))


def test_only_covered_species_pass_through() -> None:
    """The network runs on the covered events alone, and gives each the probability it has on its own."""
    m = _model(passthrough_head=True)
    x, _, pid, _ = _batch(m)
    p = m.passthrough_prob(x, pid)
    covered = m._pt_pdgid_allowed[pid]
    assert (p[~covered] == 0).all() and (p[covered] > 0).all()
    torch.testing.assert_close(p, MultModel.passthrough_prob(m, x, pid))


def test_the_count_maps_train_on_adamw_without_decay() -> None:
    m = _model()
    group = m.opt.param_groups[-1]
    assert not group["use_muon"] and group["weight_decay"] == 0.0
    maps = {id(p) for n, p in m.model.named_parameters() if not n.startswith("trunk.")}
    assert {id(p) for p in group["params"]} == maps


@pytest.mark.parametrize("steps", [1, 3])
def test_a_keyed_event_keeps_its_counts_in_any_batch(steps: int, monkeypatch) -> None:
    m = _model(steps=steps, canon_sym=True, sym_aug=True, passthrough_head=True, passthrough_on="trunk")
    x, _, pid, _ = _batch(m, 64)
    x[:, -3:] = torch.nn.functional.normalize(x[:, -3:], dim=-1)
    rng  = EventRNG(torch.arange(64), 7)
    pt   = m.sample_passthrough(x, pid, rng)
    full = m((x, None, pid), pt_mask=pt, rng=rng)
    rows = torch.randperm(64)[:20]
    assert torch.equal(full[rows], m((x[rows], None, pid[rows]), pt_mask=pt[rows], rng=rng.sub(rows)))
    monkeypatch.setattr(count_flow, "DECODE_SLOTS", 3 * 9)   # 9 events at once
    assert torch.equal(full, m((x, None, pid), pt_mask=pt, rng=rng))


def test_a_checkpoint_generates_through_generate_out(tmp_path) -> None:
    m = mult_model({"state_dict": {}, "config": _pt_mult_config(
        kind="count_flow", event_types=4, count_max=[2, 2], passthrough_head=True, passthrough_on="trunk")})
    path = tmp_path / "count_flow.pt"
    torch.save({"state_dict": m.state_dict(), "config": m.rc.config}, path)
    gen = GenerateOut(str(_save_flow_ckpt(tmp_path)), str(path))
    assert isinstance(gen.gen_mult, CountFlow)
    for a, b in zip(m.state_dict().values(), gen.gen_mult.state_dict().values()):
        assert torch.equal(a, b)
    cond = torch.zeros(8, gen.n_cond + 8)
    cond[:, gen.n_cond], cond[:, gen.n_cond + 1], cond[:, gen.n_cond + 4], cond[:, -1] = 0.5, 1.0, -1.0, 22
    pt, counts = gen.sample_counts(cond)
    assert counts.shape == (8, 2) and (counts <= 2).all()
