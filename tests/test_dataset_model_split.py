"""A stored dataset must carry no model parameters.

``DataPrep.prep`` writes every energy in MeV, and ``DataPrep.norm_e`` puts
them on the model scale when ``load_dataset`` loads the file. So one dataset
can feed models with different ``max_energy``, and a dataset can be generated
before any model exists. The padded files here are older ones
(``as_older_file``): they store the outgoing energy as a cutoff-only log
ratio, which needs no conversion either.
"""

from __future__ import annotations

import json
import math

import pytest
import torch

from legofmt.config import resolve_legoltng_config, resolve_mult_config
from legofmt.data.load.packed import load_dataset
from legofmt.data.struct import _F
from legofmt.data.write.norm import DataPrep
from legofmt.main.modules import LEGOLtng
from test_helpers import _fresh_config, _prep_config, as_older_file

CUTOFF = 10.0
E_IN, E_OUT, E_DEP = 200.0, 50.0, 60.0


def _in_scalar(max_energy: float = 300.0) -> float:
    """Returns the incoming energy on the scale of a model with this ``max_energy``."""
    return math.log(E_IN / CUTOFF) / math.log(max_energy / CUTOFF)


def _raw(n=4):
    def token(e, d, p, pid):
        return [e, *[e * c for c in d], *p, pid]
    inc = torch.tensor([[token(E_IN, (1, 0, 0), (-50, 0, 0), 2212.0)]]).repeat(n, 1, 1)
    out = torch.tensor([[token(E_OUT, (0, 1, 0), (0, 50, 0), 22.0)]]).repeat(n, 2, 1)
    return {"per_particle": {"Incoming": inc, "Outgoing": out},
            "per_event": {"E_dep": torch.full((n,), E_DEP),
                          "Density": torch.full((n,), 3.0)}}


@pytest.fixture
def dataset_dir(tmp_path):
    """A dataset directory written by a ``DataPrep`` that knows no model's ``max_energy``."""
    ds = load_dataset(data=_raw(), prep=DataPrep(_prep_config()), cutoff_mev=CUTOFF).data
    torch.save(as_older_file((ds.f.full, ds.m.full, ds.am.full), CUTOFF), tmp_path / "data_prepped.pt")
    (tmp_path / "meta.json").write_text(json.dumps({
        "ntokens": ds.f.full.shape[1], "particles": [22.0, 2212.0],
        "particles_in": [2212.0], "cutoff_mev": CUTOFF,
        "cond_scalars": ["Density"], "energy_kin": True, "max_energy": 300.0,
    }))
    return tmp_path


def test_prep_needs_no_max_energy(dataset_dir) -> None:
    f = torch.load(dataset_dir / "data_prepped.pt", weights_only=False)[0]
    assert float(_F(f).in_p[..., 0, 0][0]) == pytest.approx(E_IN)
    assert float(_F(f).edep[0]) == pytest.approx(E_DEP)


@pytest.mark.parametrize("max_energy", [300.0, 1000.0])
def test_one_file_feeds_models_with_different_max_energy(dataset_dir, max_energy) -> None:
    d = load_dataset(data=str(dataset_dir / "data_prepped.pt"),
                    prep=DataPrep(_prep_config(max_energy=max_energy))).data
    assert float(_F(d.f.full).in_p[..., 0, 0][0]) == pytest.approx(_in_scalar(max_energy), abs=1e-5)
    assert float(_F(d.f.full).edep[0]) == pytest.approx(E_DEP / max_energy, abs=1e-6)


def test_outgoing_column_is_max_energy_independent(dataset_dir) -> None:
    want = 1 - math.log(E_OUT / CUTOFF) / math.log(E_IN / CUTOFF)
    for max_energy in (300.0, 1000.0):
        d = load_dataset(data=str(dataset_dir / "data_prepped.pt"),
                        prep=DataPrep(_prep_config(max_energy=max_energy))).data
        assert float(_F(d.f.full).out_p[..., 0, 0][0]) == pytest.approx(want, abs=1e-5)


def test_norm_e_does_not_mutate_the_caller(dataset_dir) -> None:
    stored = torch.load(dataset_dir / "data_prepped.pt", weights_only=False)
    before = stored[0].clone()
    DataPrep(_prep_config(max_energy=300.0)).norm_e(stored)
    assert torch.equal(stored[0], before)


@pytest.mark.parametrize("prep", [None, lambda x: x])
def test_loading_without_a_dataprep_gives_the_file_verbatim(dataset_dir, prep) -> None:
    # a caller that inspects or plots the file wants the stored tensors
    d = load_dataset(data=str(dataset_dir / "data_prepped.pt"), prep=prep).data
    assert float(_F(d.f.full).in_p[..., 0, 0][0]) == pytest.approx(E_IN)   # MeV
    assert float(_F(d.f.full).edep[0]) == pytest.approx(E_DEP)


def test_setup_normalises_the_training_data(dataset_dir) -> None:
    """``LEGOLtng.setup`` loads the dataset with a ``DataPrep``: without one the stored
    file reaches the model in MeV, silently."""
    model = LEGOLtng(_fresh_config(dataset_dir))
    model.setup()
    f = model._train_ds.ds.data.f
    assert float(_F(f.full).in_p[..., 0, 0][0]) == pytest.approx(_in_scalar(), abs=1e-5)
    assert float(_F(f.full).edep[0]) == pytest.approx(E_DEP / 300.0, abs=1e-6)


@pytest.mark.parametrize("conf, names", [({"cond_scalars": ["Z"]}, "cond_scalars"),
                                         ({"cond_dims": {"Density": 3}}, "cond_dims")])
@pytest.mark.parametrize("resolve, section", [(resolve_legoltng_config, "model_conf"),
                                              (resolve_mult_config, "mm_conf")])
def test_a_fresh_config_must_name_the_datasets_scalars(dataset_dir, resolve, section, conf, names) -> None:
    """Else the model would read the density as Z, without an error."""
    cfg = {"dl_conf": {"lds_args": {"data": str(dataset_dir)}}, section: {"model_args": {}, **conf}}
    with pytest.raises(ValueError, match=names):
        resolve(cfg)


@pytest.mark.parametrize("resolve, section", [(resolve_legoltng_config, "model_conf"),
                                              (resolve_mult_config, "mm_conf")])
def test_the_energy_scale_must_reach_the_datasets_largest(dataset_dir, resolve, section) -> None:
    """Else every event above ``max_energy`` would be trained as one of ``max_energy``."""
    cfg = {"dl_conf": {"lds_args": {"data": str(dataset_dir)}}, section: {"model_args": {}, "max_energy": 299.0}}
    with pytest.raises(ValueError, match="max_energy"):   # meta.json: 300
        resolve(cfg)


@pytest.mark.parametrize("asked, got", [(None, 5), (3, 5), (300, 300)])
def test_the_field_has_room_for_the_datasets_longest_event(dataset_dir, asked, got) -> None:
    """``model_args.max_seq_l`` can ask for more tokens than its 5, not for fewer."""
    assert resolve_legoltng_config(_fresh_config(dataset_dir, {"max_seq_l": asked})).max_seq_l == got


def test_an_empty_base_conf_is_its_defaults(dataset_dir) -> None:
    """A YAML's ``base_conf:`` with nothing under it."""
    assert resolve_legoltng_config({**_fresh_config(dataset_dir), "base_conf": None}).base_conf == {}


# ---- legacy files ----------------------------------------------------------------------------------------------------

# Datasets written before this split already carry the normalisation. norm_e detects that and passes them through.
# Normalised a second time, every incoming energy would collapse to 0: the log of an already-normalised value is
# negative.

def _legacy(dataset_dir, max_energy=300.0):
    """Returns the same events as an older file stores them: both MeV channels normalised."""
    return DataPrep(_prep_config(max_energy=max_energy)).norm_e(
        torch.load(dataset_dir / "data_prepped.pt", weights_only=False), out_energy_mev=False)


def test_already_normalised_file_is_passed_through(dataset_dir) -> None:
    legacy = _legacy(dataset_dir)
    with pytest.warns(DeprecationWarning, match="already carries"):
        again = DataPrep(_prep_config(max_energy=300.0)).norm_e(legacy, out_energy_mev=False)
    assert torch.equal(again[0], legacy[0])


def test_mev_file_is_still_normalised(dataset_dir) -> None:
    stored = torch.load(dataset_dir / "data_prepped.pt", weights_only=False)
    assert float(_F(stored[0]).in_p[..., 0, 0][0]) == pytest.approx(E_IN)  # MeV
    out = DataPrep(_prep_config(max_energy=300.0)).norm_e(stored)
    assert float(_F(out[0]).in_p[..., 0, 0][0]) == pytest.approx(_in_scalar(), abs=1e-5)


def test_events_below_1_mev_are_normalised_like_any_others() -> None:
    """Incoming energies in [0, 1] mark a normalised file only among the legacy ones: a file with the outgoing energy in
    MeV holds MeV."""
    raw = _raw()
    raw["per_particle"]["Incoming"][:, 0, :4] *= 0.5 / E_IN     # 0.5 MeV guns
    raw["per_particle"]["Outgoing"][..., :4]  *= 0.2 / E_OUT
    prep = DataPrep(_prep_config(cutoff_mev=0.1, max_energy=300.0))
    ds = load_dataset(data=raw, prep=prep, cutoff_mev=0.1).data   # in MeV, as gen_data writes a file
    f = prep.norm_e((ds.f.full, ds.m.full, ds.am.full))[0]
    assert float(_F(f).in_p[..., 0, 0][0]) == pytest.approx(math.log(0.5 / 0.1) / math.log(300.0 / 0.1), abs=1e-5)


def test_legacy_file_loads_through_load_dataset(dataset_dir, tmp_path) -> None:
    torch.save(_legacy(dataset_dir), tmp_path / "legacy.pt")
    with pytest.warns(DeprecationWarning):
        d = load_dataset(data=str(tmp_path / "legacy.pt"), prep=DataPrep(_prep_config(max_energy=300.0))).data
    assert float(_F(d.f.full).in_p[..., 0, 0][0]) == pytest.approx(_in_scalar(), abs=1e-5)
    assert float(_F(d.f.full).edep[0]) == pytest.approx(E_DEP / 300.0, abs=1e-6)
