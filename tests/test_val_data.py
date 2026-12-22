"""``val_conf.val_data``: validation on a test set, its metrics pooled over the checks, the paired MMD**2 and the
scaling study's Wasserstein yardstick."""

import json

import lightning as ltng
import torch
import torch.nn.functional as F

from test_helpers import _tiny_config, write_two_dirs
from legofmt.main.modules import LEGOLtng
from legofmt.main.val_metrics import mmd2_paired, standardize, wass_excess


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
    """``wass_features`` of n events in one E_in decade, two photons each, uniform features (energies + ``shift``)."""
    g = torch.Generator().manual_seed(0)
    dirs = lambda: F.normalize(torch.randn(2 * n, 3, generator=g), dim=-1) / torch.pi
    return {"edep": torch.rand(n, generator=g), "dec": torch.zeros(n, dtype=torch.int8),
            "ev": torch.arange(n).repeat_interleave(2), "sp": torch.zeros(2 * n, dtype=torch.int8),
            "x": torch.cat(((torch.rand(2 * n, 1, generator=g) + shift).clamp(0, 1), dirs(), dirs()), dim=-1)}


def test_a_perfect_model_scores_the_geant4_null():
    """A model that reproduces the truth scores, split for split, what the truth scores against itself; one with an
    energy defect scores far above it."""
    T, sel = _features(), torch.ones(6000, dtype=torch.bool)
    null_final, null_joint, null = wass_excess(T, T, sel, 1)
    final, joint, _ = wass_excess(T, T, sel, 1, null)
    assert torch.equal(final, null_final[:4]) and torch.equal(joint, null_joint[:4])
    bad, _, _ = wass_excess(_features(shift=0.05), T, sel, 1, null)
    assert bad.min() > 1.0 > final.abs().max()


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
    over the whole test set with the same weights, the yardstick included."""
    _, pk, _ = write_two_dirs(tmp_path)
    rolled_m, rolled = _validate(pk, 1, 3)
    _, whole = _validate(pk, 1.0, 1)
    assert len(rolled_m._val_batches) == 3 and rolled_m._val_cursor == 0
    assert {"val/mmd2_particle", "val/wass/final", "val/wass/joint"} <= set(whole)
    torch.testing.assert_close(rolled, whole, equal_nan=True)


def test_a_lone_last_event_does_not_get_a_batch_of_its_own(tmp_path):
    """One event has no spread and no pair: its batch would turn most pooled metrics into NaN."""
    _, pk, _ = write_two_dirs(tmp_path)
    n = len(_validate(pk, 1, 1)[0]._val_test)
    m, logs = _validate(pk, 1.0, 1, bs=n - 1)
    assert sorted(map(len, m._val_batches)) == [n // 2, n - n // 2]
    assert not any(v != v for v in logs.values())
