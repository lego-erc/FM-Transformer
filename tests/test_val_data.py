"""``val_conf.val_data``: validation on a test set, its metrics pooled over the checks, the paired MMD**2 and the
Wasserstein metric."""

import json
from dataclasses import replace

import lightning as ltng
import pytest
import torch
import torch.nn.functional as F

from legofmt.data.load.packed import load_dataset
from legofmt.main.modules import LEGOLtng
from legofmt.metrics import wasserstein
from legofmt.metrics.events import mmd2_paired, standardize
from legofmt.metrics.wasserstein import Features, wass_excess, wass_null
from test_helpers import _tiny_config, write_two_dirs


def test_standardize_by_the_true_set_reads_an_over_dispersed_model_as_such():
    real = torch.randn(1000, 4) * 5 + 2
    real_s, fake_s = standardize(real, (real - 2) * 3 + 2, by=real)
    assert torch.allclose(real_s.std(0), torch.ones(4), atol=1e-5)
    assert torch.allclose(fake_s.std(0), torch.full((4,), 3.0), atol=1e-4)


def test_mmd2_paired_is_unbiased_when_rows_share_their_conditions():
    """Same marginals, row i of X correlated with row i of Y: the mean over draws is 0, and single draws are signed."""
    torch.manual_seed(0)
    draws = []
    for _ in range(50):
        Y = torch.randn(200, 2)
        draws.append(mmd2_paired(0.9 * Y + 0.19**0.5 * torch.randn(200, 2), Y))   # variance 0.81 + 0.19 = 1, as Y
    draws = torch.stack(draws)
    assert abs(draws.mean().item()) < 5e-4 and (draws < 0).any()
    assert mmd2_paired(Y + 3.0, Y) > 0.5


def _features(n=6000, shift=0.0):
    """n events in one E_in decade, two photons each, with uniform features (energies + ``shift``)."""
    g = torch.Generator().manual_seed(0)
    dirs = lambda: F.normalize(torch.randn(2 * n, 3, generator=g), dim=-1) / torch.pi
    edep, event = torch.rand(n, generator=g), torch.arange(n).repeat_interleave(2)
    u = (torch.rand(2 * n, 1, generator=g) + shift).clamp(0, 1)
    x = torch.cat((u, edep[event].unsqueeze(-1), dirs(), dirs()), dim=-1)
    return Features(edep, torch.zeros(n, dtype=torch.int8), event, torch.zeros(2 * n, dtype=torch.int8), x)


def test_a_perfect_model_scores_the_geant4_null(monkeypatch):
    """Over the null's own splits, a model that reproduces the truth has a mean excess of 0; over the few it is scored
    on, one with an energy defect scores far above it."""
    T, sel = _features(), torch.ones(6000, dtype=torch.bool)
    null = wass_null(T, sel, 1)
    final, _ = wass_excess(T, T, sel, 1, null)
    bad, _   = wass_excess(_features(shift=0.05), T, sel, 1, null)
    assert bad.min() > 1.0 > final.abs().max()
    monkeypatch.setattr(wasserstein, "WASS_WSPLIT", wasserstein.WASS_NNULL)
    assert all(torch.abs(score.mean()) < 1e-12 for score in wass_excess(T, T, sel, 1, null))


@pytest.mark.parametrize("field", ["edep", "x"])
def test_a_generated_nan_is_not_a_perfect_score(field):
    """The means leave out the species that are not scored, which are NaN: a generated event's NaN must stay."""
    T, everything = _features(), torch.ones(6000, dtype=torch.bool)
    G = _features()
    getattr(G, field)[0] = torch.nan
    without_it = everything.index_fill(0, torch.tensor([0]), False)
    for sel, is_nan in ((everything, True), (without_it, False)):
        scores = wass_excess(G, T, sel, 1, wass_null(T, sel, 1))
        assert all((score.isnan() == is_nan).all() for score in scores)


def _validate(pk, limit, checks, bs=None):
    """Validates a tiny flow on the test set ``pk`` ``checks`` times; returns the module and the last logs."""
    torch.manual_seed(0)
    cfg = _tiny_config()
    cfg["config"]["dl_conf"]["lds_args"]["data"] = str(pk)
    cfg["config"]["additional"] = {"data_meta": json.loads((pk / "meta.json").read_text())}
    cfg["config"]["model_conf"]["model_args"]["max_seq_l"] = 10   # write_two_dirs' L with 4 conditioning scalars
    cfg["config"]["val_conf"]["val_data"] = str(pk)
    cfg["config"]["dl_conf"]["bs"] = bs or cfg["config"]["dl_conf"]["bs"]
    m = LEGOLtng(cfg)
    m.on_fit_start()
    trainer = ltng.Trainer(accelerator="cpu", devices=1, logger=False, enable_progress_bar=False,
                           enable_model_summary=False, limit_val_batches=limit)
    for _ in range(checks):
        logs = trainer.validate(m, verbose=False)[0]
    return m, {k: v for k, v in logs.items() if k.startswith("val/")}


def test_checks_roll_through_the_test_set_and_pool_like_one_whole_pass(tmp_path):
    """Each check reads the next batch; once all three have been read, every logged number equals that of one pass
    over the whole test set with the same weights, the Wasserstein metric included."""
    _, pk, _ = write_two_dirs(tmp_path)
    rolled_m, rolled = _validate(pk, 1, 3)
    _, whole = _validate(pk, 1.0, 1)
    assert len(rolled_m.test_set) == 3 and rolled_m.test_set.first_batch == 0
    assert {"val/mmd2_particle", "val/wass/final", "val/wass/joint"} <= set(whole)
    torch.testing.assert_close(rolled, whole, equal_nan=True)


def test_a_diverged_event_shows_in_the_metrics_of_the_test_set(tmp_path, monkeypatch):
    """The padding of a generated batch is NaN and counts as 0; a generated particle that is NaN does not."""
    _, pk, _ = write_two_dirs(tmp_path)
    generate = LEGOLtng._generate_batch

    def diverged(self, ds_t, **kwargs):
        made, *rest = generate(self, ds_t, **kwargs)
        return made.index_fill(0, torch.tensor([0]), torch.nan), *rest
    monkeypatch.setattr(LEGOLtng, "_generate_batch", diverged)
    _, logs = _validate(pk, 1.0, 1)
    assert all(logs[name] != logs[name] for name in ("val/mmd2_particle", "val/wass/final", "val/wass/joint"))   # NaN


@pytest.mark.parametrize("train, test", [("exact", "pk"), ("exact", "pad"), ("pk", "exact"), ("pad", "exact")])
def test_the_training_file_decides_how_the_batches_name_a_species(tmp_path, train, test):
    """Only one of the training file and the test set holds the exact PDG ids: the batches of both name every
    particle's species as the flow reads it."""
    _, pk, _ = write_two_dirs(tmp_path)
    raw, exact = load_dataset(str(pk)), tmp_path / "exact"
    exact.mkdir()
    (exact / "meta.json").write_text((pk / "meta.json").read_text())
    torch.save(replace(raw, pdgid=raw.tokens[:, 7].int()).to_dict(), exact / "data_packed.pt")

    cfg = _tiny_config()
    cfg["config"]["dl_conf"]["lds_args"]["data"] = str(tmp_path / train)
    cfg["config"]["val_conf"]["val_data"] = str(tmp_path / test)
    cfg["config"]["additional"] = {"data_meta": json.loads((pk / "meta.json").read_text())}
    cfg["config"]["model_conf"]["model_args"]["max_seq_l"] = 10
    m = LEGOLtng(cfg)
    m.setup("fit")
    everything = torch.arange(len(raw))
    want = m.convert_pdgids(raw[everything].f.pdgids)
    for ds in (m._train_ds.ds, m.test_set.events.ds):
        assert torch.equal(m.species_idx(ds[everything].f.pdgids), want)


def test_a_lone_last_event_does_not_get_a_batch_of_its_own(tmp_path):
    """One event has no spread and no pair: its batch would turn most pooled metrics into NaN."""
    _, pk, _ = write_two_dirs(tmp_path)
    n = len(_validate(pk, 1, 1)[0].test_set.events)
    m, logs = _validate(pk, 1.0, 1, bs=n - 1)
    assert sorted(map(len, m.test_set)) == [n // 2, n - n // 2]
    assert not any(v != v for v in logs.values())
