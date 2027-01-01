"""What training reads from a whole dataset has the same values on a packed file as on a padded one, and is read
without materialising the padded tensors (``PackedData.data`` warns when it does)."""

from __future__ import annotations

import warnings
from contextlib import contextmanager

import pytest
import torch
from torch.utils.data import random_split

from legofmt.data.load.counts import MultDataset
from legofmt.data.load.loader import split_val
from legofmt.data.load.packed import load_dataset, without
from legofmt.main.modules import LEGOLtng
from legofmt.multiplicity.training import MultModelLtng
from test_helpers import PACKED_COND, _tiny_config, packed_prep, write_two_dirs


@contextmanager
def _no_materialising():
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="materialising", category=UserWarning)
        yield


def test_event_lengths_and_interacting_match(tmp_path) -> None:
    pad, pk, _ = write_two_dirs(tmp_path)
    a, b = (load_dataset(str(d), prep=packed_prep()) for d in (pad, pk))
    split = lambda ds: split_val(ds, {"val_frac": 0.34})[0]
    with _no_materialising():
        lb, ib = split(b).lengths, without(b, passthrough=True)
        lib = ib.lengths
    assert torch.equal(split(a).lengths, lb)
    ia = without(a, passthrough=True)
    assert torch.equal(ia.idx, ib.idx)
    assert torch.equal(ia.lengths, lib)


def _mult_cfg(d, train_inverse: bool) -> dict:
    return {"mm_conf": {"max_out_particles": 8, "ptypes": torch.tensor([22.0, 2212.0]),
                        "ptypes_in": torch.tensor([2212.0]), "max_energy": 300.0, "cond_scalars": list(PACKED_COND),
                        "passthrough_head": True, "train_inverse": train_inverse},
            "dl_conf": {"lds_args": {"data": str(d), "cutoff_mev": 10.0}}}


@pytest.mark.parametrize("train_inverse", [False, True])
def test_the_multiplicity_dataset_matches(tmp_path, train_inverse) -> None:
    pad, pk, _ = write_two_dirs(tmp_path)
    a = MultDataset(_mult_cfg(pad, train_inverse))
    if train_inverse:
        b = MultDataset(_mult_cfg(pk, train_inverse))
    else:
        with _no_materialising():
            b = MultDataset(_mult_cfg(pk, train_inverse))
    for name in ("in_tok", "counts", "pdgid_in_idx", "passed"):
        assert torch.equal(getattr(a.events, name), getattr(b.events, name)), name
    if train_inverse:
        assert all(torch.equal(x, y) for x, y in zip(a.events.inverse, b.events.inverse, strict=True))
    assert b.events.counts.dtype == torch.int16 and b[[0, 1]].counts.dtype == torch.int64   # batched as targets


def test_split_val_holds_index_tensors_of_random_splits_events() -> None:
    """``split_val`` holds the events ``random_split`` picks, as index tensors: ``random_split`` keeps a Python list,
    16M ints for the Ar cube, which every loader worker ends up copying."""
    ds = torch.arange(1000) * 3
    train, val = split_val(ds, {"val_frac": 0.1, "seed": 3})
    ref = random_split(ds, [900, 100], generator=torch.Generator().manual_seed(3))
    assert isinstance(train.idx, torch.Tensor) and isinstance(val.idx, torch.Tensor)
    assert train.idx.tolist() == ref[0].indices and val.idx.tolist() == ref[1].indices
    assert len(train) == 900 and torch.equal(train[[0, 5]], ds[train.idx[[0, 5]]]) and train[7] == ds[train.idx[7]]


def test_fresh_count_model_reads_the_dataset_once(tmp_path, monkeypatch) -> None:
    """Resolving a fresh config reads the dataset for its largest counts, which size the count heads and each species'
    range; ``setup`` must reuse that dataset, not read the file again."""
    _, pk, _ = write_two_dirs(tmp_path)
    built, init = [], MultDataset.__init__
    monkeypatch.setattr(MultDataset, "__init__", lambda self, c: (built.append(1), init(self, c))[1])
    model = MultModelLtng({"mm_conf": {"h_dim": 16, "n_layers": 1, "n_heads": 2},
                      "dl_conf": {"lds_args": {"data": str(pk)}, "bs": 2, "num_workers": 0}})
    model.setup("fit")
    assert len(built) == 1 and len(model._train_ds) + len(model._val_ds) == 6
    counts = model._train_ds.ds.events.counts
    assert model.rc.n_counts == int(counts.max()) + 1
    assert model.rc.count_max == counts.amax(0).tolist() and model.rc.sample_tail == 1e-3


def test_training_step_identical(tmp_path) -> None:
    pad, pk, _ = write_two_dirs(tmp_path)
    losses = []
    for d in (pad, pk):
        cfg = _tiny_config({"max_seq_l": 10, "ntypes": len(PACKED_COND) + 3}, cond_scalars=PACKED_COND)
        cfg["config"]["dl_conf"]["lds_args"]["data"] = str(d)
        torch.manual_seed(0)
        model = LEGOLtng(cfg)
        with _no_materialising():
            model.setup()
            batch = model.on_before_batch_transfer(next(iter(model.train_dataloader())), 0)
        model.on_fit_start()
        model.train()
        torch.manual_seed(1)
        losses.append(model._step(batch, 0))
    assert torch.isfinite(losses[0]) and torch.equal(losses[0], losses[1])
