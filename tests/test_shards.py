"""A sharded dataset (meta.json ``shards``; files ``data_packed_00.pt`` ...) trains on shard ``epoch % shards`` in each
epoch, one shard in memory at a time."""

import json
import weakref
from dataclasses import replace
from types import SimpleNamespace

import lightning as ltng
import torch

from legofmt.data.load.packed import PackedData, load_dataset
from legofmt.main.modules import LEGOLtng
from test_helpers import _tiny_config, packed_prep, write_two_dirs


def _write_shards(tmp_path, n=2):
    """Splits ``write_two_dirs``' packed file into ``n`` shards; returns both directories and the shards' events."""
    _, pk, _ = write_two_dirs(tmp_path)
    whole = PackedData.from_dict(torch.load(pk / "data_packed.pt", weights_only=False))
    d = tmp_path / "sharded"
    d.mkdir()
    parts = torch.arange(len(whole)).chunk(n)
    for k, idx in enumerate(parts):
        torch.save(whole.select(idx).to_dict(), d / f"data_packed_{k:02d}.pt")
    meta = json.loads((pk / "meta.json").read_text())
    (d / "meta.json").write_text(json.dumps({**meta, "shards": n}))
    return d, pk, parts


def test_a_shard_loads_its_events(tmp_path) -> None:
    d, pk, parts = _write_shards(tmp_path)
    whole = load_dataset(str(pk), prep=packed_prep())
    for k, idx in enumerate(parts):
        a, b = load_dataset(str(d), prep=packed_prep(), shard=k), whole.select(idx)
        # equal_nan: pad_e0 is NaN at full length
        assert all(torch.allclose(getattr(a, f), getattr(b, f), rtol=0, atol=0, equal_nan=True)
                   for f in ("prefix", "tokens", "offsets", "pad_e0"))


def _tiny_model(d, **model_args):
    cfg = _tiny_config(model_args=model_args)
    cfg["config"]["dl_conf"]["lds_args"]["data"] = str(d)
    cfg["config"].setdefault("additional", {})["data_meta"] = json.loads((d / "meta.json").read_text())   # as resolved
    cfg["config"]["model_conf"]["model_args"]["max_seq_l"] = 10   # prepped_padded's L with 4 conditioning scalars
    return LEGOLtng(cfg)


def test_each_epoch_trains_on_its_shard(tmp_path) -> None:
    d, _, parts = _write_shards(tmp_path)
    model = _tiny_model(d)
    seen = []
    model.on_train_epoch_start = lambda: seen.append((model.current_epoch, model._shard))
    trainer = ltng.Trainer(max_epochs=4, accelerator="cpu", reload_dataloaders_every_n_epochs=1, logger=False,
                           enable_checkpointing=False, limit_val_batches=0, enable_progress_bar=False,
                           enable_model_summary=False)
    trainer.fit(model)
    assert seen == [(0, 0), (1, 1), (2, 0), (3, 1)]


def test_a_sharded_loader_does_not_keep_its_workers(tmp_path) -> None:
    d, pk, _ = _write_shards(tmp_path)
    for data, persistent in ((d, False), (pk, True)):   # made anew every epoch, where persisting is unstable (#91252)
        model = _tiny_model(data)
        model.rc = replace(model.rc, num_workers=2)
        model.setup()
        assert model._make_loader(model._train_ds, shuffle=True).persistent_workers is persistent


def test_the_last_shard_has_left_when_the_next_is_read(tmp_path) -> None:
    """Lightning holds the old loaders until the new ones are made; they no longer hold the events."""
    d, _, _ = _write_shards(tmp_path)
    model   = _tiny_model(d)
    loaders = model.train_dataloader(), model.val_dataloader()
    events  = weakref.ref(model._train_ds.ds)
    model._trainer = SimpleNamespace(current_epoch=1)
    model.setup()
    assert loaders and events() is None


def test_conditioning_is_standardised_by_the_first_shard_only(tmp_path) -> None:
    d, _, parts = _write_shards(tmp_path)
    model = _tiny_model(d, cond_pool=True)
    pool, seen = model.model.vf.cond_pool, []
    standardise = pool.standardise_by
    pool.standardise_by = lambda values: (seen.append(len(values)), standardise(values))   # both shards: one Density
    model.setup()
    model._trainer = SimpleNamespace(current_epoch=1)   # the next epoch: its shard
    model.setup()
    assert model._shard == 1 and len(model._train_ds) + len(model._val_ds) == len(parts[1])
    assert seen == [len(parts[0])]
