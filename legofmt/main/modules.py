"""``LEGOLtng``: a ``Flow`` that trains, as a LightningModule.

```
Flow                           cfm/flow.py           the model: the field, the base, the frame, the solvers
TrainStep                      main/train_step.py    the loss and the training step
Legacy*, ScheduleFreeSwitch    legacy/               superseded paths, each reached by one dispatch line
```

This file holds the learned loss weights, the data, the optimizer and the Lightning hooks. ``flow_checkpoint`` turns
the module's weights (its own, or a Lightning checkpoint's) into the flow's checkpoint, which ``Flow`` loads.
"""

import copy
import json
import warnings
from dataclasses import replace
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

import lightning as ltng

from legofmt.base.ot_coupling import require_lap
from legofmt.compat import split_no_decay_group
from legofmt.legacy.base_nn import LegacyBaseDist
from legofmt.legacy.optimizers import ScheduleFreeSwitch, opt_is_schedulefree
from legofmt.legacy.train_step import LegacyTrainStep

from legofmt.cfm.flow import Flow

from legofmt.main.train_step import TrainStep

from legofmt.data.load.packed import load_dataset, without
from legofmt.data.load.loader import (
    AUTO_MIN_BATCHES, LengthBucketBatchSampler, event_lengths, loader_seed, make_loader, smallest_bucket, split_val,
)
from legofmt.data.write.norm import DataPrep

from legofmt.cfm.path_sampler import ProductPathSampler

from legofmt.optimizers import build_optimizer

from legofmt.main.val_metrics import ShowerValMetrics


class LEGOLtng(TrainStep, LegacyTrainStep, LegacyBaseDist, ScheduleFreeSwitch, Flow, ltng.LightningModule):
    """Trains the flow: a ``Flow`` with a run's data, loss, optimizer, validation and checkpoints, for Lightning.

    Args:
        full_config: ``{"config": ..., "state_dict": ...}`` as a checkpoint stores it, or the config alone.
    """

    def __init__(self, full_config: dict) -> None:
        super().__init__(full_config)
        rc = self.rc
        self.val_metrics = ShowerValMetrics()
        self._val_batches, self._val_cursor = None, 0   # val_conf.val_data: its batches, rotated after every check
        self._resumed_at = (0, 0)                       # the epoch a resumed run starts in, its batches already seen
        self.ps          = ProductPathSampler(rc.manifold)

        # learned loss weights: one log-variance per loss cell (train_step.loss_cells), one for the flow-map term
        if rc.learned_loss_weights:
            self.lv = nn.Parameter(torch.zeros(3 + int(rc.edep_cell) + int(rc.n_lat > 0)))
            self.register_buffer("lv_floor", self._lv_floor(rc), persistent=False)
            if rc.psd_fac > 0:
                self.lv_flow = nn.Parameter(torch.zeros(1))

        self._opt_params = self._trained_params(getattr(self, "base_head", None))
        self.opt, self._lr_sched = build_optimizer(self._opt_params, self._opt_conf(rc.opt_conf))
        self._opt_is_sf = opt_is_schedulefree(self.opt)  # read by lego_eval

        self._init_reflow()   # legacy: the reflow teacher

    # ---- Lightning: data --------------------------------------------------------------------------------------------

    def setup(self, stage: str | None = None) -> None:
        """Loads the dataset once, splits off the validation events, and pretrains the base head if it is not frozen.

        A sharded dataset (meta.json ``shards``) trains on shard ``epoch % shards`` in each epoch: its shard is loaded
        again when the epoch's shard changes (the loaders call this; scripts/train.py reloads them every epoch).
        With ``val_conf.val_data`` the run validates on that test set's scored events instead (``val_metrics``), loaded
        once; the split still leaves training.
        """
        n = self.rc.config["additional"].get("data_meta", {}).get("shards")
        shard = (self._trainer.current_epoch if getattr(self, "_trainer", None) else 0) % n if n else None
        first = getattr(self, "_val_ds", None) is None
        if not first and shard == self._shard:
            return
        self._shard, self._train_ds, self._val_ds = shard, None, None   # the previous shard goes before the next is read
        prep = DataPrep(self.rc.config)
        full = load_dataset(**self.rc.dl_conf["lds_args"], shard=shard, prep=prep)
        full.len_buckets = self.rc.len_buckets   # a packed dataset pads each batch only up to its bucket
        if getattr(full, "pdgid", None) is not None:   # exact PDG ids (nuclei too): to vocabulary indices, once
            full.tokens[:, 7] = self.convert_pdgids(full.pdgid.long()).float()
            self.rc = replace(self.rc, pdgid_is_idx=True)   # as GenerateOut's batches
        pool = self.model.vf.cond_pool
        # a fresh field with ``cond_pool`` standardises its conditioning scalars by this dataset's (first shard's) mean and std
        if pool is not None and self.rc.state_dict is None and first:
            pool.standardise_by(torch.stack([full.cond(name) for name in self.rc.cond_scalars], dim=-1))
        passthrough = self.rc.config.get("model_conf", {}).get("exclude_passthrough", False)
        if passthrough or self.rc.exclude_absorbed:   # events the flow does not train on
            full = without(full, passthrough=passthrough, absorbed=self.rc.exclude_absorbed)
        self._train_ds, self._val_ds = split_val(full, self.rc.val_conf)
        val_data = self.rc.val_conf.get("val_data")
        if val_data and first:   # validate on this test set instead, its scored events (val_metrics, ``val_data``)
            test = load_dataset(val_data, prep=prep)
            test.len_buckets = self.rc.len_buckets
            if self.rc.pdgid_is_idx:
                test.tokens[:, 7] = self.convert_pdgids(test.pdgid.long()).float()
            self._val_test    = without(test, passthrough=True)
            n, bs = len(self._val_test), self.rc.dl_conf.get("bs", 2**12)
            self._val_batches = list(torch.arange(n).tensor_split(-(-n // bs)))   # no lone last event: its metrics are NaN
            self.val_metrics  = ShowerValMetrics(json.loads(Path(val_data, "meta.json").read_text()), prep,
                                                 load_dataset(val_data).edep)   # E_dep [MeV]: the token is capped
        if val_data:
            self._val_ds = self._val_test
        self._pretrain_base_if_needed()

    def train_dataloader(self) -> DataLoader:
        """Returns the training loader; ``len_mode: group`` and ``pack`` batch events of one length bucket together."""
        self.setup()   # a sharded dataset: this epoch's shard
        if self.rc.len_buckets is None or self.rc.len_mode == "split":
            return self._make_loader(self._train_ds, shuffle=True)
        return self._make_loader(self._train_ds, shuffle=True, batch_sampler=self._bucket_sampler())

    def val_dataloader(self) -> DataLoader:
        self.setup()   # a sharded dataset: this epoch's shard
        return self._make_loader(self._val_ds, shuffle=False, batch_sampler=self._val_batches)

    def on_before_batch_transfer(self, batch, dataloader_idx: int):
        """Cuts the batch to its length bucket before it is moved to the device.

        The events' lengths are kept on the CPU (``_cpu_lengths``): ``_len_pieces`` reads them there, without a GPU
        sync.
        """
        if self.rc.len_buckets is not None:
            self._cpu_lengths = batch.am.full.sum(1)
            batch = batch.trim(int(smallest_bucket(self._cpu_lengths.max(), self.rc.len_buckets)))
            if self.device.type == "cuda":
                batch = batch.pin_memory()
        return batch

    # ---- Lightning: optimizer ---------------------------------------------------------------------------------------

    def configure_optimizers(self):
        """Returns the optimizer, its schedule rebuilt on the trainer's exact step count."""
        if self._lr_sched is not None:  # the trainer's exact count, not scripts/train.py's dataset_size estimate
            self.rc.opt_conf["scheduler"]["total_steps"] = int(self.trainer.estimated_stepping_batches)
            self.opt, self._lr_sched = build_optimizer(self._opt_params, self._opt_conf(self.rc.opt_conf))
        if self._lr_sched is None:
            return self.opt
        return {"optimizer": self.opt, "lr_scheduler": self._lr_sched}

    @torch.no_grad()
    def on_fit_start(self) -> None:
        if self.rc.ot_coupling: require_lap()
        if self.reflow_teacher is not None: self.reflow_teacher.to(self.device)   # legacy: reflow
        self.model.train()
        self._opt_train()   # legacy: schedule-free

    # ---- Lightning: checkpoints -------------------------------------------------------------------------------------

    def on_save_checkpoint(self, checkpoint: dict) -> None:
        """Stores the config in every Lightning checkpoint, so that one turns into the flow's checkpoint by itself
        (``flow_checkpoint``, ``scripts/ckpt_to_pt.py``)."""
        checkpoint["legofmt_config"] = self.rc.config

    def on_load_checkpoint(self, checkpoint: dict) -> None:
        """Resumes the epoch where the checkpoint left it, and the trained weights rather than their average.

        Lightning restores its counters only: the sampler (``_bucket_sampler``) leaves out the batches seen. A
        ``run.ema_decay`` run's checkpoint holds the average as ``state_dict`` and the trained weights as
        ``current_model_state``; Lightning would load the average into a run without an EMA (a cooldown branch, say).
        """
        split_no_decay_group(checkpoint, self.opt, self._opt_params)   # legacy: from before the no-decay group
        if "loops" in checkpoint:
            loop = checkpoint["loops"]["fit_loop"]
            started, batch = loop["epoch_progress"]["current"]["ready"], loop["epoch_loop.batch_progress"]
            self._resumed_at = (started, 0) if batch["is_last_batch"] else (started - 1, batch["current"]["ready"])
        if "current_model_state" not in checkpoint:
            return
        from lightning.pytorch.callbacks import WeightAveraging   # Lightning >= 2.6, as such a checkpoint
        if not any(isinstance(cb, WeightAveraging) for cb in self.trainer.callbacks):
            checkpoint["state_dict"] = checkpoint["current_model_state"]

    # ---- plumbing ---------------------------------------------------------------------------------------------------

    def _lv_floor(self, rc) -> Tensor:
        """Returns the floor of each loss cell's log-variance ``lv_c``, which caps its weight ``exp(-lv_c)``.

        ``max_loss_weight`` for every cell but E_dep's, which has ``max_loss_weight_edep``.
        """
        floor = torch.full_like(self.lv, rc.max_loss_weight).detach()
        if rc.edep_cell:
            floor[3] = rc.max_loss_weight_edep
        return floor

    def _opt_conf(self, opt_conf: dict) -> dict:
        """Returns ``opt_conf`` with ``lv``, ``lv_flow`` and ``step_gain`` excluded from weight decay, which would pull
        the learned loss weights and the step gain toward 0 (``opt: muon`` only)."""
        if opt_conf["opt"] != "muon":
            return opt_conf
        names = ("lv", "lv_flow", "step_gain")
        return {**opt_conf, "no_decay": [p for n, p in self.named_parameters() if n.split(".")[-1] in names]}

    def _trained_params(self, head: nn.Module | None) -> list:
        """Returns the parameters the optimizer trains, in order: the field's, the base head's, the loss weights."""
        params = list(self.model.parameters())
        if head is not None:
            params += [p for p in head.parameters() if p.requires_grad]
        if self.rc.learned_loss_weights:
            params += [self.lv]
            if self.rc.psd_fac > 0:
                params += [self.lv_flow]
        return params

    def _bucket_sampler(self) -> LengthBucketBatchSampler:
        """Returns the sampler that batches the training events of one length bucket together, per DDP rank.

        In pack mode it warns when more than 1 % of the events are longer than the pack bucket: they are not packed.
        """
        t, lengths, pack = self._trainer, event_lengths(self._train_ds), self.rc.len_mode == "pack"
        L = self.rc.len_buckets[0]
        long = lengths > L
        if pack and long.float().mean() > 0.01:
            fit = int(lengths.kthvalue(-(-99 * len(lengths) // 100)).values)   # 99 % of the events are this long or less
            warnings.warn(f"dl_conf.len_pack={L} leaves {long.float().mean():.1%} of the training events "
                          f"({lengths[long].sum() / lengths.sum():.1%} of their tokens) unpacked: they train in "
                          f"length-bucket batches as in len_mode group. len_pack {fit} packs 99 %.", stacklevel=2)
        return LengthBucketBatchSampler(
            lengths, self.rc.len_buckets, self.rc.dl_conf.get("bs", 2**12),
            seed=loader_seed(self.rc.dl_conf),
            rank=t.global_rank if t is not None else 0, world_size=t.world_size if t is not None else 1,
            max_tokens=self.rc.len_max_tokens,
            min_batches=AUTO_MIN_BATCHES if self.rc.dl_conf.get("len_buckets") == "auto" else 0,
            pack_delta=self.model.vf.seq_delta if pack else None,
            start=self._resumed_at,
        )

    def _make_loader(self, dataset, *, shuffle: bool, bs: int | None = None, batch_sampler=None) -> DataLoader:
        """Constructs the DataLoader (``make_loader``) with ``dl_conf``'s batch size, workers and seed; a sharded
        dataset's loaders are made anew every epoch, so their workers do not persist."""
        return make_loader(dataset, bs=bs if bs is not None else self.rc.dl_conf.get("bs", 2**12), shuffle=shuffle,
                           num_workers=self.rc.dl_conf.get("num_workers", 4), batch_sampler=batch_sampler,
                           seed=loader_seed(self.rc.dl_conf), persistent=getattr(self, "_shard", None) is None)


def flow_checkpoint(state: dict, config: dict) -> dict:
    """Returns the flow's checkpoint ``{"state_dict", "config"}``, as ``LEGOLtng(...)`` and ``GenerateOut`` load it,
    from a ``LEGOLtng`` state dict: the module's own, or a Lightning checkpoint's.

    ```
    state_dict                       the field's weights: state's model.vf.* (through the compile wrapper)
    config.base_conf.base_head       state's base_head.*: the frozen head lives on the module, not on the field
    config.model_conf.loss_weights   state's lv, lv_flow: the learned loss weights, which resume_from restores
    ```

    The tensors are moved to the CPU; ``config`` is copied.
    """
    state  = {k.replace("_orig_mod.", ""): v.detach().cpu() for k, v in state.items()}
    config = copy.deepcopy(config)
    head   = {k.removeprefix("base_head."): v for k, v in state.items() if k.startswith("base_head.")}
    if head:
        config["base_conf"]["base_head"] = head
    weights = {k: state[k] for k in ("lv", "lv_flow") if k in state}
    if weights:
        config["model_conf"]["loss_weights"] = weights
    return {"state_dict": {k.removeprefix("model.vf."): v for k, v in state.items() if k.startswith("model.vf.")},
            "config": config}
