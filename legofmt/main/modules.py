"""``LEGOLtng``: a ``Flow`` that trains, as a LightningModule.

```
Flow                             cfm/flow.py           the model: the field, the base, the frame, the solvers
TrainStep                        main/train_step.py    the loss, the training and the validation step
Trainable                        trainable.py          the optimizer and the data loaders
```

This file holds the learned loss weights, the data, and what a Lightning checkpoint adds. The flow's own checkpoint,
which ``Flow`` loads, is written by ``main/checkpoint.py``.
"""

import warnings
from dataclasses import replace

import lightning as ltng
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

from legofmt.base.assignment import require_lap
from legofmt.base.nn_fit import pretrain_base_if_needed
from legofmt.cfm.flow import Flow
from legofmt.cfm.loss import cell_names
from legofmt.cfm.path_sampler import ProductPathSampler
from legofmt.compat import split_no_decay_group
from legofmt.data.load.loader import AUTO_MIN_BATCHES, LengthBucketBatchSampler, ShuffledBatchSampler, split_val
from legofmt.data.load.packed import PackedData, load_dataset, without
from legofmt.data.write.norm import DataPrep
from legofmt.legacy.train_step import init_reflow, refresh_teacher
from legofmt.main.checkpoint import flow_checkpoint, load_loss_weights  # noqa: F401  flow_checkpoint: temporary, for scripts/
from legofmt.main.train_step import TrainStep
from legofmt.main.val_metrics import TestSetMetrics
from legofmt.numerics import ceil_div
from legofmt.trainable import Trainable


class LEGOLtng(TrainStep, Trainable, Flow, ltng.LightningModule):
    """Trains the flow: a ``Flow`` with a run's data, loss, optimizer, validation and checkpoints, for Lightning.

    Args:
        full_config: ``{"config": ..., "state_dict": ...}`` as a checkpoint stores it, or the config alone.
    """

    def __init__(self, full_config: dict) -> None:
        super().__init__(full_config)
        rc = self.rc
        self.ps = ProductPathSampler(rc.manifold)
        self._train_ds = self._val_ds = self._shard = None    # setup loads them
        self.test_set: TestSetMetrics | None = None           # and this one with val_conf.val_data

        # learned loss weights: one log-variance lv_c per loss cell (cfm/loss.py), one for the flow-map term. The
        # config's max_loss_weight* are floors of lv_c: -6 holds the weight exp(-lv_c) at or below exp(6)
        self.lv = self.lv_flow = None
        if rc.learned_loss_weights:
            cells = cell_names(rc)
            floor = [rc.max_loss_weight_edep if c == "edep" else rc.max_loss_weight for c in cells]
            self.lv = nn.Parameter(torch.zeros(len(cells)))
            self.register_buffer("lv_floor", self.lv.new_tensor(floor), persistent=False)
            if rc.psd_fac > 0:
                self.lv_flow = nn.Parameter(torch.zeros(1))
        if rc.state_dict is not None:   # a trained network; a new one starts at 0, whatever its config holds
            load_loss_weights(self, rc.config)

        self._init_optimizer(self._trained_params())
        init_reflow(self)   # legacy: the reflow teacher

    # ---- data --------------------------------------------------------------------------------------------------------

    def setup(self, stage: str | None = None) -> None:
        """Loads the dataset, splits off the validation events, and fits the base head if it is not frozen yet.

        A sharded dataset (meta.json ``shards``) trains on shard ``epoch % shards`` in each epoch: the loaders call
        this, and it loads the epoch's shard if that is another one than before (scripts/train.py reloads the loaders
        every epoch). With ``val_conf.val_data`` the run validates on that ``test_set``; the split's validation events
        stay out of the training all the same.

        Used for giving a training run its events and a prior fitted to them (Lightning, ``scripts/train_edep_ae.py``).
        """
        epoch = self._trainer.current_epoch if self._trainer else 0
        shard = epoch % self.rc.shards if self.rc.shards else None
        if self._train_ds is not None and shard == self._shard:
            return
        prep = DataPrep(self.rc.config)
        self._load_train_val(prep, shard)
        self._load_test_set(prep)
        pretrain_base_if_needed(self)

    def train_dataloader(self) -> DataLoader:
        """Returns the loader of the training batches; of a sharded dataset, those of this epoch's shard.

        A wrapper around ``Trainable.train_dataloader`` that loads the shard first (``setup``).

        Used for training on a dataset of which only a part fits into memory (Lightning).
        """
        self.setup()   # a sharded dataset: this epoch's shard
        return super().train_dataloader()

    def val_dataloader(self) -> DataLoader:
        """Returns the loader of the ``test_set``, or of the split's validation events if the run has no test set.

        Used for validating the flow on events it was not trained on (Lightning).
        """
        self.setup()   # a sharded dataset: this epoch's shard
        if self.test_set is not None:   # it samples its batches itself: every check goes on after the last one's
            return self._make_loader(self.test_set.events, batch_sampler=self.test_set)
        return self._make_loader(self._val_ds)

    def on_before_batch_transfer(self, batch, dataloader_idx: int):
        """Cuts the batch to its length bucket before it is moved to the device.

        That counts its events' lengths, which the step then reads without a GPU sync (``DataStruct.lengths``).

        Used for faster training, with less data to move and no waiting for the GPU (Lightning).
        """
        if self.rc.len_buckets is not None:
            batch = batch.cut_to_bucket(self.rc.len_buckets)
            if self.device.type == "cuda":
                batch = batch.pin_memory()
        return batch

    def on_fit_start(self) -> None:
        """Checks that the OT coupling's solver is installed, and puts the field in training mode.

        Generating leaves the field in eval mode.

        Used for training the flow as configured, even if it has generated events before (Lightning).
        """
        if self.rc.ot_coupling: require_lap()
        if self.reflow_teacher is not None: self.reflow_teacher.to(self.device)   # legacy: reflow
        self.model.train()
        super().on_fit_start()

    def on_train_epoch_end(self) -> None:
        refresh_teacher(self)   # legacy: self-reflow

    # ---- checkpoints -------------------------------------------------------------------------------------------------

    def on_save_checkpoint(self, checkpoint: dict) -> None:
        """Stores the config too: ``scripts/ckpt_to_pt.py`` makes the flow's checkpoint from this one alone.

        Used for making a usable flow from any checkpoint of a run, finished or not (Lightning).
        """
        checkpoint["legofmt_config"] = self.rc.config

    def on_load_checkpoint(self, checkpoint: dict) -> None:
        """Resumes the epoch where the checkpoint left it (``Trainable``), and the trained weights, not their average.

        A ``run.ema_decay`` run's checkpoint holds the average as ``state_dict`` and the trained weights as
        ``current_model_state``; Lightning would load the average into a run without an EMA (a cooldown branch, say).

        Used for continuing a stopped run with the right events and weights (Lightning).
        """
        super().on_load_checkpoint(checkpoint)
        split_no_decay_group(checkpoint, self.opt, self._opt_params)   # legacy: saved without the no-decay group
        holds_average = "current_model_state" in checkpoint
        if holds_average and not _averages_weights(self.trainer):
            checkpoint["state_dict"] = checkpoint["current_model_state"]

    # ---- plumbing ----------------------------------------------------------------------------------------------------

    def _load_train_val(self, prep: DataPrep, shard: int | None) -> None:
        """Loads the training dataset, or its ``shard``, and splits off the validation events. Part of ``setup``."""
        for view in (self._train_ds, self._val_ds):   # the previous shard leaves this process before the next is read,
            if view is not None: view.ds = None       # though Lightning's old loaders still hold the two views
        events = load_dataset(**self.rc.dl_conf["lds_args"], prep=prep, shard=shard)
        has_exact_ids = events.pdgid is not None   # int32; the tokens' float32 channel rounds those of the nuclei
        if has_exact_ids:                          # so the batches name a species by its index, as GenerateOut's do
            self.rc = replace(self.rc, pdgid_is_idx=True)
        self._set_buckets_and_species(events)
        self._set_cond_pool_mean_std(events)
        events = without(events, passthrough=self.rc.exclude_passthrough, absorbed=self.rc.exclude_absorbed)
        self._train_ds, self._val_ds = split_val(events, self.rc.val_conf)
        self._shard = shard

    def _load_test_set(self, prep: DataPrep) -> None:
        """Loads ``val_conf.val_data`` as the ``test_set``, once, if the run has one. Part of ``setup``."""
        path = self.rc.val_conf.get("val_data")
        if path and self.test_set is None:
            events = load_dataset(path, prep=prep)
            self._set_buckets_and_species(events)
            self.test_set = TestSetMetrics(path, without(events, passthrough=True), self.rc.bs)

    def _set_buckets_and_species(self, events: PackedData) -> None:
        """Sets the length buckets of ``events``; with ``rc.pdgid_is_idx`` turns its PDG ids into species indices.

        Shared by ``_load_train_val`` and ``_load_test_set``.
        """
        events.len_buckets = self.rc.len_buckets
        if self.rc.pdgid_is_idx:
            species = self.convert_pdgids(events.pdgids.long())
            events.tokens[:, 7] = species.float()

    def _set_cond_pool_mean_std(self, events: PackedData) -> None:
        """Sets the mean and std by which a fresh ``cond_pool`` standardises the conditioning scalars, from ``events``.

        A pool that has them already, from the first shard or from the checkpoint the run started from, keeps them.

        Part of ``_load_train_val``.
        """
        pool = self.model.vf.cond_pool
        if pool is not None and not pool.is_standardised:
            scalars = [events.cond(name) for name in self.rc.cond_scalars]
            pool.standardise_by(torch.stack(scalars, dim=-1))

    def _no_decay(self) -> list:
        """Returns the learned loss weights and the step gain, which weight decay would pull toward 0.

        This model's part of ``Trainable._init_optimizer``.
        """
        return [p for n, p in self.named_parameters() if n.split(".")[-1] in ("lv", "lv_flow", "step_gain")]

    def _trained_params(self) -> list:
        """Returns the optimizer's parameters, in order: the field's, a fresh base head's, the loss weights.

        The optimizer never moves the head, which ``setup`` fits and freezes; the head stays in the list because the
        optimizer states of existing checkpoints count it.

        Part of ``__init__``.
        """
        base_head    = self.base_head.parameters() if hasattr(self, "base_head") else ()
        loss_weights = (self.lv, self.lv_flow)
        return [
            *self.model.parameters(),
            *(p for p in base_head if p.requires_grad),
            *(lv for lv in loss_weights if lv is not None),
        ]

    def _batch_sampler(self) -> ShuffledBatchSampler:
        """Returns the sampler of the training batches, each of one length bucket with ``len_mode`` group or pack.

        Overrides ``Trainable._batch_sampler``.
        """
        rc = self.rc
        if rc.len_buckets is None or rc.len_mode == "split":
            return super()._batch_sampler()
        lengths    = self._train_ds.lengths
        packs_rows = rc.len_mode == "pack"
        auto       = rc.dl_conf.get("len_buckets") == "auto"
        if packs_rows:
            _warn_unpacked(lengths, len_pack=rc.len_buckets[0])
        return LengthBucketBatchSampler(
            lengths, rc.len_buckets, rc.bs,
            max_tokens=rc.len_max_tokens,
            min_batches=AUTO_MIN_BATCHES if auto else 0,
            seq_delta=self.model.vf.seq_delta if packs_rows else None,
            **self._sampler_args(),
        )

    def _make_loader(self, dataset, **kwargs) -> DataLoader:
        """Wraps ``Trainable._make_loader``: the workers persist unless every epoch makes the loader anew (shards).

        Used for stable runs on a sharded dataset, which gets new loaders every epoch (e.g. ``train_dataloader``).
        """
        return super()._make_loader(dataset, persistent=self._shard is None, **kwargs)

    # temporary: scripts/train.py compiles ``_sample_prior`` by its old name
    _draw_prior = property(lambda self: self._sample_prior, lambda self, f: setattr(self, "_sample_prior", f))


def _averages_weights(trainer) -> bool:
    """Returns whether the run keeps an average of its weights (``run.ema_decay``).

    Part of ``LEGOLtng.on_load_checkpoint``.
    """
    from lightning.pytorch.callbacks import WeightAveraging   # Lightning >= 2.6, as a checkpoint with an average
    return any(isinstance(callback, WeightAveraging) for callback in trainer.callbacks)


def _warn_unpacked(lengths: Tensor, len_pack: int) -> None:
    """Warns if more than 1 % of the training events are longer than ``len_pack`` tokens, which are not packed.

    Part of ``LEGOLtng._batch_sampler``.
    """
    long  = lengths > len_pack
    share = long.float().mean()
    if share > 0.01:
        n_99   = ceil_div(99 * len(lengths), 100)
        len_99 = int(lengths.kthvalue(n_99).values)   # 99 % of the events are not longer
        warnings.warn(f"dl_conf.len_pack={len_pack} leaves {share:.1%} of the training events "
                      f"({lengths[long].sum() / lengths.sum():.1%} of their tokens) unpacked: they train in "
                      f"length-bucket batches as in len_mode group. len_pack {len_99} packs 99 %.", stacklevel=2)
