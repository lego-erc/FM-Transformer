"""``LEGOLtng``: the Riemannian flow-matching LightningModule.

The model is one class put together from mixins, one file each:

```
TrainStep                      main/train_step.py    the loss and the training step
BaseDist                       base/interface.py     the base (the distribution of x_0) and the base head
Solvers                        cfm/solvers.py        ODE solving, the likelihood, forward
Legacy*, ScheduleFreeSwitch    legacy/               superseded paths, each reached by one dispatch line
```

This file builds the parts, and holds the Lightning hooks and the token maps the mixins share:

```
convert_pdgids                 raw pdgid -> vocabulary index
species_idx                    the same, for tokens that may already hold indices
_enter_frame, _leave_frame     into and out of the frame the flow works in: the canonical frame of the cube or
                               cuboid (_canon_dirs) and the zoomed polar angle (_zoom_dirs)
```

``flow_checkpoint`` turns the module's weights (its own, or a Lightning checkpoint's) into the flow's checkpoint.

The config is checked where it is resolved (``legofmt/config.py``).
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
from legofmt.base.interface import BaseDist, build_base_head
from legofmt.base.gen_base import GenerateBase
from legofmt.compat import split_no_decay_group
from legofmt.legacy.base_nn import LegacyBaseDist
from legofmt.legacy.edep_token import LegacyEdepToken
from legofmt.legacy.optimizers import ScheduleFreeSwitch, opt_is_schedulefree
from legofmt.legacy.train_step import LegacyTrainStep

from legofmt.cfm.cfm_trafo_x import CFMTrafo_x
from legofmt.cfm.edep_ae import build_edep_ae
from legofmt.cfm.project_model import ProjectModel
from legofmt.cfm.solvers import Solvers

from legofmt.main.train_step import TrainStep

from legofmt.data.load.packed import load_dataset, without
from legofmt.data.load.loader import (
    AUTO_MIN_BATCHES, LengthBucketBatchSampler, event_lengths, loader_seed, make_loader, smallest_bucket, split_val,
)
from legofmt.data.struct import DataStruct, _F, vocab_index, with_dirs
from legofmt.data.write.norm import DataPrep, EnergyZoom

from legofmt.cfm.path_sampler import ProductPathSampler
from legofmt.geometry.geom_trafos import AngleZoom, zoom_polar
from legofmt.geometry.raytracing_proj import CubeTrace
from legofmt.geometry.symmetry_projections import canon_symmetry

from legofmt.config import resolve_legoltng_config
from legofmt.optimizers import build_optimizer

from legofmt.main.val_metrics import ShowerValMetrics
from legofmt.rng import SYM_FLOW, randint_like


class LEGOLtng(TrainStep, LegacyTrainStep, LegacyEdepToken, LegacyBaseDist, BaseDist, Solvers, ScheduleFreeSwitch,
               ltng.LightningModule):
    """The flow: the field, its base, the training step and the solvers.

    Args:
        full_config: ``{"config": ..., "state_dict": ...}`` as a checkpoint stores it, or the config alone.
    """

    def __init__(self, full_config: dict) -> None:
        super().__init__()
        self.rc = rc = resolve_legoltng_config(full_config)

        # token types: one per prefix token, one for the incoming token, one shared by every outgoing slot
        types_embd = torch.arange(rc.max_seq_l, dtype=torch.int64).clamp(max=rc.n_prefix + 1).unsqueeze(0)
        self.register_buffer("pdgids_template", rc.pdgids_template)
        self.register_buffer("types_embd", types_embd)
        self.register_buffer("cuboid_unit", CubeTrace(rc.config["model_conf"].get("cuboid_dim")).cuboid_dim,
                             persistent=False)

        # the parts; reordering them changes the initial weights a seed gives
        self.model       = self._build_model(rc)
        self.gen_base    = GenerateBase(rc.config)
        self.sym         = canon_symmetry() if rc.canon_sym else None
        self.val_metrics = ShowerValMetrics()
        self._val_batches, self._val_cursor = None, 0   # val_conf.val_data: its batches, rotated after every check
        self._resumed_at = (0, 0)                       # the epoch a resumed run starts in, its batches already seen
        self.ps          = ProductPathSampler(rc.manifold)
        # the frozen per-layer E_dep autoencoder: its K latents are one token of the field (model_args.lat_dim);
        # solve leaves the generated latents in _edep_latents
        self.edep_ae       = build_edep_ae(rc.edep_ae) if rc.edep_ae else None
        self._edep_dp      = DataPrep(rc.config) if rc.edep_ae else None   # E_dep and its layers: scales -> MeV
        self._edep_latents = None
        head = build_base_head(rc, self.gen_base)
        if head is not None:
            self.base_head = head

        # learned loss weights: one log-variance per loss cell (train_step.loss_cells), one for the flow-map term
        if rc.learned_loss_weights:
            self.lv = nn.Parameter(torch.zeros(3 + int(rc.edep_cell) + int(rc.n_lat > 0)))
            self.register_buffer("lv_floor", self._lv_floor(rc), persistent=False)
            if rc.psd_fac > 0:
                self.lv_flow = nn.Parameter(torch.zeros(1))

        self._opt_params = self._trained_params(head)
        self.opt, self._lr_sched = build_optimizer(self._opt_params, self._opt_conf(rc.opt_conf))
        self._opt_is_sf = opt_is_schedulefree(self.opt)  # read by lego_eval

        if rc.state_dict is not None:
            self.model.vf.load_state_dict(rc.state_dict, strict=False)
        self._init_reflow()   # legacy: the reflow teacher

    def _build_model(self, rc) -> nn.Module:
        """Constructs the field between its two projections (``ProjectModel``); ``LEGOLtngDirect`` overrides this.

        With ``model_args.energy_feats`` it sets the field's energy scale: ``ln(max_energy / cutoff)``, and per pair of
        species indices ``margin(pid_in, pid_out) / cutoff`` (index 0, the padding, keeps 0), and the energy zoom the
        field undoes before it reads the energy (``energy_zoom``).
        """
        vf = CFMTrafo_x(**rc.model_args)
        if vf.energy is not None:
            dp, pid = DataPrep(rc.config), rc.pdgids_template.double()
            vf.energy_lrange.fill_(dp.pen.log_range)
            vf.energy_margin[1:, 1:] = (dp.out_margin_mev(pid[:, None], pid[None, :]) / dp.pen.cutoff).float()
            vf.energy_zoom = EnergyZoom(rc.energy_zoom, rc.energy_zoom_mag, rc.zoom_fn) if rc.energy_zoom else None
        return ProjectModel(vf, rc.manifold, energy_border=rc.energy_border)

    # ---- token maps the mixins share ------------------------------------------------------------------------------

    @torch.no_grad()
    def convert_pdgids(self, pdgids: Tensor) -> Tensor:
        """Maps raw pdgids to vocabulary indices: 1-based positions in ``pdgids_template``, 0 for unknown or padding.

        NaN, 0 and every pdgid that is not in ``pdgids_template`` map to 0.
        """
        pos, known = vocab_index(self.pdgids_template.to(pdgids.device), pdgids.contiguous())
        unknown = (pdgids == 0) | ~known   # NaN is never known
        return torch.where(unknown, 0, pos + 1)

    def species_idx(self, pdgids: Tensor) -> Tensor:
        """Returns the tokens' vocabulary indices.

        ``convert_pdgids`` of raw pdgids, or ``pdgids`` itself where the tokens already hold indices
        (``rc.pdgid_is_idx``, which ``GenerateOut`` sets for its batches).
        """
        return pdgids.long() if self.rc.pdgid_is_idx else self.convert_pdgids(pdgids)

    def _enter_frame(self, ds_t: DataStruct, zoom: bool = False, aug: bool = False, rng=None,
                     stream: int = SYM_FLOW) -> tuple[DataStruct, tuple]:
        """Returns the batch in the frame the flow works in, and the frame, for ``_leave_frame``.

        ```
        canon_sym     every forward event in the canonical frame of its cube or cuboid (``_canon_dirs``); aug: a
                      random symmetry g of the canonical face on top
        dir_zoom      the outgoing polar angles zoomed about the incoming direction (only with zoom)
        energy_zoom   the outgoing energies zoomed at their E_in end (only with zoom)
        ```

        Args:
            ds_t:   the batch.
            zoom:   zoom the outgoing directions and energies too. Training zooms its targets; generation does not,
                because the flow generates them zoomed.
            aug:    sample ``g`` (``sym_aug``).
            rng:    keys ``g`` on the event (``legofmt.rng.EventRNG``), or None.
            stream: the draw site's id (``legofmt.rng``), which a keyed ``g`` uses.

        Returns:
            ``(ds_t, (face, g, fwd))``: the batch in the frame (without its ``edep_layers`` once it is rotated or
            zoomed); (B,), ``pick_map`` of each event's incoming position (None without ``canon_sym``); (B,), each
            event's ``g`` in 0..7 (None without ``aug``); (B,), the forward events.
        """
        fwd = ds_t.m.fwd
        face = g = None
        if self.sym is not None:
            face = self.sym.pick_map(ds_t.f.in_pos)
            g    = randint_like(8, face, rng, stream) if aug else None
            ds_t = DataStruct(self._canon_dirs(ds_t.f.full, face, fwd, g=g), ds_t.m.full, ds_t.am.full)
        if zoom and self.rc.dir_zoom:
            ds_t = DataStruct(self._zoom_dirs(ds_t.f.full, ds_t.am.full, ds_t.m.fwd, pdgids=ds_t.f.pdgids),
                              ds_t.m.full, ds_t.am.full)
        if zoom and self.rc.energy_zoom:
            ds_t = DataStruct(self._zoom_energy(ds_t.f.full, ds_t.am.full, ds_t.m.fwd), ds_t.m.full, ds_t.am.full)
        return ds_t, (face, g, fwd)

    def _leave_frame(self, x: Tensor, ds_t: DataStruct, frame: tuple) -> Tensor:
        """Returns the tokens ``x`` (B, L, 7 or 8) out of the flow's frame: ``energy_zoom`` and ``dir_zoom`` undone,
        then ``canon_sym``.

        ``ds_t`` and ``frame`` as ``_enter_frame`` returned them.
        """
        face, g, fwd = frame
        if self.rc.energy_zoom:
            x = self._zoom_energy(x, ds_t.am.full, fwd, inverse=True)
        if self.rc.dir_zoom:
            x = self._zoom_dirs(x, ds_t.am.full, fwd, inverse=True, pdgids=ds_t.f.pdgids)
        return x if face is None else self._canon_dirs(x, face, fwd, inverse=True, g=g)

    def _canon_dirs(self, x: Tensor, face: Tensor, fwd: Tensor, inverse: bool = False,
                    g: Tensor | None = None) -> Tensor:
        """Rotates the momentum and position directions onto the canonical cube face (``canon_sym``), or back.

        Only the incoming and outgoing tokens of forward events are rotated. A cuboid's Size token has its three
        numbers swapped like the axes (``CuboidSymmetry``).

        Args:
            x:       (B, L, 7 or 8), the tokens, with or without the pdgid channel.
            face:    (B,), ``pick_map`` of each event's incoming position.
            fwd:     (B,), the forward events.
            inverse: rotate back from the canonical frame.
            g:       (B,), each event's symmetry of the canonical face, in 0..7 (``sym_aug``), or None.

        Returns:
            The rotated tokens.
        """
        rot = self.sym.uncanonicalize if inverse else self.sym.canonicalize
        mom, pos = rot(torch.stack((_F(x).mom, _F(x).pos), dim=-2), face, g).unbind(-2)
        particles = torch.arange(x.shape[-2], device=x.device) >= self.rc.n_prefix
        x = with_dirs(x, particles & fwd.unsqueeze(1), mom, pos)
        if self.sym.cuboid:
            size = _F(x).cond("Size")
            size.copy_(torch.where(fwd.unsqueeze(1), self.sym.permute_size(size, face, g, inverse), size))
        return x

    def _zoom_energy(self, x: Tensor, am: Tensor, fwd: Tensor, inverse: bool = False) -> Tensor:
        """Zooms each outgoing energy ``u`` at its E_in end, ``u = 0`` (``energy_zoom``), or back.

        ``norm.EnergyZoom`` with ``u_s = energy_zoom``, ``m = energy_zoom_mag`` and ``fn = zoom_fn``: its ``fwd``, or its
        ``inv`` back.
        Only the real outgoing tokens of forward events change; the arguments are ``_zoom_dirs``'s.
        """
        zoom     = EnergyZoom(self.rc.energy_zoom, self.rc.energy_zoom_mag, self.rc.zoom_fn)
        u        = (zoom.inv if inverse else zoom.fwd)(x[..., :1])
        outgoing = am & (torch.arange(x.shape[-2], device=x.device) > self.rc.n_prefix) & fwd.unsqueeze(1)
        return torch.where(outgoing.unsqueeze(-1), torch.cat((u, x[..., 1:]), dim=-1), x)

    def _zoom_dirs(self, x: Tensor, am: Tensor, fwd: Tensor, inverse: bool = False,
                   pdgids: Tensor | None = None) -> Tensor:
        """Zooms each outgoing momentum's polar angle about the incoming direction (``dir_zoom``), or back.

        Only the real outgoing tokens of forward events change; with ``dir_zoom_nucleons_max`` only in events with
        at most that many outgoing nucleons.

        Args:
            x:       (B, L, 7 or 8), the tokens, with or without the pdgid channel.
            am:      (B, L), the real tokens (the attention mask).
            fwd:     (B,), the forward events.
            inverse: zoom back.
            pdgids:  (B, L, 1), the tokens' species, for the nucleon count (``dir_zoom_nucleons_max``).

        Returns:
            The zoomed tokens.
        """
        zoom     = AngleZoom(self.rc.dir_zoom, self.rc.dir_zoom_mix, self.rc.dir_zoom_mag, self.rc.zoom_fn)
        zoomed   = zoom_polar(_F(x).mom, _F(x).in_p[..., 1:4], zoom.inv if inverse else zoom.fwd)
        outgoing = am & (torch.arange(x.shape[-2], device=x.device) > self.rc.n_prefix)
        if self.rc.dir_zoom_nucleons_max is not None:
            fwd = fwd & (self._n_nucleons(pdgids, outgoing) <= self.rc.dir_zoom_nucleons_max)
        return with_dirs(x, outgoing & fwd.unsqueeze(1), mom=zoomed)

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

    def _n_nucleons(self, pdgids: Tensor, tokens: Tensor) -> Tensor:
        """Returns each event's number of protons and neutrons among ``tokens`` (B, L); ``pdgids`` (B, L, 1)."""
        nucleons = torch.tensor([2112.0, 2212.0], device=pdgids.device)
        if self.rc.pdgid_is_idx:
            nucleons = self.convert_pdgids(nucleons).to(pdgids.dtype)
        return (tokens & torch.isin(pdgids[..., 0], nucleons)).sum(-1)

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
