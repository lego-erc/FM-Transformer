"""Tests for the validation metrics: the MMD and W1 functions, the event summary, and the set of logged keys (finite
values; a key is synced only where every rank emits it)."""

from types import SimpleNamespace

import torch

from legofmt.config import SolveOptions
from legofmt.data.struct import DataStruct, set_layout
from legofmt.main import val_metrics
from legofmt.metrics.events import (
    KIN_NAMES,
    SUMMARY_FEATURE_NAMES,
    UNSYNCED_PREFIXES,
    compute_mmd,
    edep_by_species,
    event_summary,
    particle_kinematics,
    standardize,
    w1_per_feature,
)


def test_mmd_identical_is_zero():
    X = torch.randn(256, 5)
    assert compute_mmd(X, X.clone()).item() < 1e-5


def test_mmd_separated_is_positive():
    X = torch.randn(256, 5)
    Y = torch.randn(256, 5) + 5.0
    assert compute_mmd(X, Y).item() > 0.1


def test_w1_identical_is_zero():
    X = torch.randn(128, 7)
    w1 = w1_per_feature(X, X.clone())
    assert w1.shape == (7,)
    assert torch.allclose(w1, torch.zeros(7), atol=1e-6)


def test_w1_shift_matches_mean_gap():
    X = torch.randn(512, 1)
    assert torch.allclose(w1_per_feature(X, X + 3.0), torch.tensor([3.0]), atol=1e-5)


def test_standardize_zero_mean_unit_std():
    a = torch.randn(100, 4) * 5 + 2
    b = torch.randn(100, 4) * 5 + 2
    both = torch.cat(standardize(a, b))
    assert torch.allclose(both.mean(0), torch.zeros(4), atol=1e-5)
    assert torch.allclose(both.std(0), torch.ones(4), atol=1e-2)


def test_summary_shape_matches_names():
    B, K = 8, 12
    pdg = torch.tensor([11, -11, 22, 0]).repeat(B, K // 4 + 1)[:, :K]
    active = torch.ones(B, K, dtype=torch.bool)
    s = event_summary(
        torch.randn(B, K, 7), pdg, active, torch.rand(B),
    )
    assert s.shape == (B, len(SUMMARY_FEATURE_NAMES)) == (B, 31)


def test_kinematics_packs_active():
    B, K = 4, 6
    active = torch.zeros(B, K, dtype=torch.bool)
    active[:, :3] = True
    feats = particle_kinematics(torch.randn(B, K, 7))[active]
    assert feats.shape == (B * 3, len(KIN_NAMES))


def test_summary_identical_metrics_zero():
    B, K = 64, 10
    pdg = torch.full((B, K), 11)
    active = torch.ones(B, K, dtype=torch.bool)
    s = event_summary(
        torch.randn(B, K, 7), pdg, active, torch.rand(B),
    )
    sa, sb = standardize(s, s.clone())
    assert compute_mmd(sa, sb).item() < 1e-5
    assert torch.allclose(w1_per_feature(sa, sb), torch.zeros(31), atol=1e-6)


class _StubLego:
    """The parts of ``LEGOLtng`` that ``batch_metrics`` uses; its ``solve`` returns the batch itself."""

    edep_ae      = None
    rc           = SimpleNamespace(solve_options=SolveOptions(step_size=0.5, method="euler"))
    frame        = SimpleNamespace(enter=lambda ds_t: (ds_t, None), leave=lambda x, _: x)   # the batch's own frame
    token_pdgids = staticmethod(lambda pid: pid)   # the batches hold PDG ids
    _groups      = staticmethod(lambda ds_t: "groups")

    def solve(self, ds_t, step_size, method, groups):
        assert (step_size, method, groups) == (0.5, "euler", "groups")
        return ds_t.f.model_in


def _batch() -> DataStruct:
    """Returns 16 events of 5 outgoing particles, in random tokens."""
    set_layout(("Density",))
    f = torch.randn(16, 8, 8)
    f[..., 7] = torch.tensor([0, 0, 0, 11, -11, 22, 11, 0.0])
    am = torch.zeros(16, 8, dtype=torch.bool)
    am[:, 2:] = True
    mm = am.clone().long()
    mm[:, :3] = 0
    return DataStruct(f, mm, am)


def test_batch_metrics_are_finite_under_synced_static_keys():
    out = val_metrics.batch_metrics(_StubLego(), _batch())
    assert sum(k.startswith("val/w1_particle/") for k in out) == len(KIN_NAMES)
    assert sum(k.startswith("val/w1_summary/") for k in out) == len(SUMMARY_FEATURE_NAMES)
    assert all(torch.isfinite(v) for v in out.values())
    synced = {k for k in out if not k.startswith(UNSYNCED_PREFIXES)}
    assert synced == (
        {"val/mmd_particle", "val/mmd_summary"}
        | {f"val/w1_particle/{n}" for n in KIN_NAMES}
        | {f"val/w1_summary/{n}" for n in SUMMARY_FEATURE_NAMES}
    )


def test_a_diverged_flow_logs_nan():
    """One generated NaN makes the metrics NaN; read as an energy of 0 it would look like a slightly worse flow."""
    class Diverged(_StubLego):
        def solve(self, ds_t, **_solver):
            x = ds_t.f.model_in.clone()
            x[0, 4, 0] = torch.nan
            return x

    out = val_metrics.batch_metrics(Diverged(), _batch())
    assert out["val/mmd_particle"].isnan() and out["val/mmd_summary"].isnan()


def test_edep_by_species_splits_the_guns():
    """A proton-only E_dep error must show up on the proton keys and nowhere else."""
    edep_real = torch.cat([torch.full((64,), 0.4), torch.full((64,), 0.4)])
    edep_fake = edep_real.clone()
    edep_fake[64:] *= 1.25                       # protons only, +25%
    pdgid_in = torch.cat([torch.full((64,), 11), torch.full((64,), 2212)])
    n_out = torch.full((128,), 4)

    out = edep_by_species(edep_fake, edep_real, pdgid_in, n_out)
    assert set(out) == {"val/w1_edep/em", "val/w1_edep/p",
                        "val/edep_ratio_multi/em", "val/edep_ratio_multi/p"}
    assert out["val/w1_edep/em"].item() == 0.0
    assert out["val/edep_ratio_multi/em"].item() == 1.0
    assert abs(out["val/edep_ratio_multi/p"].item() - 1.25) < 1e-5


def test_edep_by_species_skips_thin_and_single_particle_cells():
    edep = torch.rand(40)
    pdgid_in = torch.full((40,), 2112)
    # 8 events with n_out >= 2 are below the 32-event floor: no ratio key
    n_out = torch.cat([torch.full((32,), 1), torch.full((8,), 3)])
    out = edep_by_species(edep, edep.clone(), pdgid_in, n_out)
    assert set(out) == {"val/w1_edep/n"}


def test_population_dependent_keys_are_excluded_from_sync():
    """Every key whose presence depends on a rank's shard of the events must match ``UNSYNCED_PREFIXES``.

    ``validation_step`` logs every other key with ``sync_dist``. A synced key that one rank emits and another does not
    leaves the ranks issuing different numbers of collectives: NCCL then hangs at the sanity check and times out after
    30 min.
    """
    both = edep_by_species(                         # e- and p, both with events of n_out >= 2
        torch.rand(128), torch.rand(128),
        torch.cat([torch.full((64,), 11), torch.full((64,), 2212)]),
        torch.full((128,), 4),
    )
    thin = edep_by_species(                         # protons only, all n_out == 1
        torch.rand(64), torch.rand(64),
        torch.full((64,), 2212), torch.ones(64),
    )
    varying = set(both) ^ set(thin)
    assert varying, "fixture no longer exercises a varying key set"
    assert all(k.startswith(UNSYNCED_PREFIXES) for k in varying), sorted(varying)


def test_overflow_sentinel_is_decoded_before_comparing():
    """A model that reproduces the data exactly, but writes a zero outgoing energy and a zero E_dep as the
    ``-overflow_delta`` it was trained on, must score zero."""
    B, L = 64, 6
    f = torch.zeros(B, L, 8)
    f[:, 0, 0] = 1.0
    f[:, 1, 0] = torch.rand(B) * (torch.rand(B) > 0.5)  # E_dep with exact zeros
    f[:, 2:, 1:7] = torch.nn.functional.normalize(torch.randn(B, L - 2, 6), dim=-1)
    f[:, 3:, 0] = torch.rand(B, L - 3) * (torch.rand(B, L - 3) > 0.5)
    f[:, 3:, 7] = 22.0
    m = torch.zeros(B, L, dtype=torch.long); m[:, 1] = 1; m[:, 3:] = 1
    ds = DataStruct(f, m, torch.ones(B, L, dtype=torch.bool))

    class Sentinel(_StubLego):
        def solve(self, ds_t, **_solver):
            g = ds_t.f.model_in.clone()
            g[:, 1, 0].masked_fill_(g[:, 1, 0] == 0, -0.1)
            g[:, 3:, 0].masked_fill_(g[:, 3:, 0] == 0, -0.1)
            return g

    set_layout(("Density",))
    out = val_metrics.batch_metrics(Sentinel(), ds)
    assert out["val/w1_particle/energy"] < 1e-6 and out["val/w1_summary/E_dep"] < 1e-6
