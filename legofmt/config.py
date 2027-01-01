"""Config resolution: a config dict (the YAML's), or a checkpoint dict, -> a ``Resolved*Config``.

```
migrate    older keys, and a checkpoint's older weights, take today's form (compat.py)
complete   fresh training: the dataset's meta.json fills in what the config leaves out
load       a flow's: the files that the config names (base head, E_dep autoencoder) are read into it
build      sets the token layout for the whole process (struct.set_layout), derives the remaining fields
check      the rules it must keep (config_checks.py); a multiplicity config's before its dataset is read
```

The classes are the tables of the options: a field with a default is a config key, carried as it is, and the default is
the value that an absent key takes. The ``Resolved*Config`` also hold derived fields, without a default, whose comments
name the source. A key that only one module reads has its default there: the energy scales' (``data/scales.py``), the
base's (``base/``), those of ``val_conf`` and ``opt_conf``.

Both entry points (``resolve_legoltng_config``, ``resolve_mult_config``) work on a deep copy of the dict they are
handed; ``config`` in the result is that copy as resolved, which is what a checkpoint stores.
"""

from __future__ import annotations

import copy
import json
import math
from dataclasses import MISSING, dataclass, fields
from pathlib import Path
from typing import Any

import torch

from legofmt.compat import (
    XT_VERSION, apply_legacy_projection_in_out, canon_sym_off_unless_cube, drop_n_prefix,
    migrate_legacy_mult_heads, migrate_loss_weight_keys, migrate_psd_keys, qk_norm_scale_compat, rename_ntokens,
)
from legofmt.config_checks import check_fits_dataset, check_flow, check_mult, require
from legofmt.data.load.counts import MultDataset
from legofmt.data.struct import cond_scalars, layout_of, n_cond, n_prefix, set_layout
from legofmt.geometry.product_manifold import ProductManifold, build_manifold
from legofmt.legacy.dataset import edep_excess_from_data


@dataclass(frozen=True, kw_only=True)
class ResolvedLEGOConfig:
    """A flow config, resolved: the options of ``dl_conf`` and ``model_conf``, and what ``_build_flow`` derives."""

    # ---- dl_conf: the batches ----------------------------------------------------------------------------------------
    bs: int = 4096                             # the events of a batch
    num_workers: int = 4                       # the processes that load the batches
    len_mode: str = "split"                    # how training uses len_buckets (cfm/bucketing.py): split, group or pack
    len_split: int = 8                         # split: the pieces a batch is cut into
    len_max_tokens: int | None = None          # group and pack, in place of bs: a batch of bucket length b takes
                                               # len_max_tokens // b events, a packed one nearly fills that many slots
    len_pack: int = 64                         # pack: the events of at most this many tokens share rows of that length

    # ---- model_conf: t, the coupling, the events, the base head ------------------------------------------------------
    t_dist: str = "sd3"                        # how t is sampled (cfm/path_sampler.py): sd3, or sm_norm (legacy)
    t_dist_scale: float = 1.4                  # its scale s; sd3 with s = 0: uniform
    t_dist_shift: float = 1.0                  # k: t -> t ** (1/k), toward 1 for k > 1, toward 0 for k < 1
    ot_coupling: bool | str = False            # pairs the base's samples with the data (base/ot_coupling.py): False,
                                               # "exact" (true) or "sinkhorn", which is faster on large events
    exclude_passthrough: bool = False          # pass-through events are left out: the multiplicity model samples them
    exclude_absorbed: bool = False             # absorbed events (no outgoing particle) are left out, and generation
                                               # gives them their E_dep without the flow (main/generate.py)
    pdgid_is_idx: bool = False                 # the batches hold species indices, not PDG ids
    base_pretrain_batches: int = 300           # the base head is fitted first (base/nn_fit.py), on this many batches
    base_pretrain_bs: int | None = None        # of this many events; None: bs

    # ---- model_conf: the loss (cfm/loss.py) --------------------------------------------------------------------------
    learned_loss_weights: bool = False         # a learned log-variance lv per loss cell: exp(-lv) L + lv
    max_loss_weight: float = -6.0              # the floor of lv: a cell's weight exp(-lv) <= exp(-max_loss_weight)
    edep_cell: bool = False                    # the E_dep token has a loss cell of its own

    # ---- model_conf: the flow map's self-distillation (cfm/flow_map.py) ----------------------------------------------
    psd_fac: float = 0.0                       # its weight; 0: off
    psd_long_n_steps: int = 1                  # it teaches the steps d = 1/long, 1/(2 long), ..., 1/short, the rungs;
    psd_short_n_steps: int = 128               # both are powers of 2
    psd_method: str = "rk4"                    # how the teacher of the shortest d solves the velocity field over it:
    psd_steps: int = 2                         # this cfm/ode.py method, in this many steps
    psd_cell_weights: bool = False             # its error per loss cell, weighted as the velocity loss weights them
    psd_every: int = 1                         # only every n-th training step has it
    psd_unlock: float = 0.0                    # the share of the run over which the longer d join, one by one; 0: all
                                               # from the start
    psd_frac: float = 0.0                      # the share of a batch's events that takes it in the velocity loss's
                                               # forward (train_step._joint_step); 0: in a forward of its own

    # ---- model_conf: the energies ------------------------------------------------------------------------------------
    edep_whiten: bool = False                  # the E_dep token in units of the base head's per-event prior
                                               # (base/edep_whiten.py); off: legacy.edep_token
    edep_whiten_max_sig: float | None = None   # legacy: caps that unit [logit], for a finer MeV grid
    edep_whiten_feed: bool = False             # legacy: writes each event's (mu, log unit) onto the E_dep token's
                                               # direction and position channels
    energy_border: bool = False                # the network sees the generated outgoing energy held in [0, 1], and an
                                               # energy outside moves straight to the border (cfm/project_model.py)
    overflow_delta: float = 0.0                # legacy: the exact zeros of a target moved to -overflow_delta

    # ---- model_conf: the frame the flow works in (cfm/frame.py) ------------------------------------------------------
    canon_sym: bool = False                    # canonical frame: every event's incoming position on the +x face
    sym_aug: bool = False                      # on top, a random symmetry of that face
    dir_zoom: float | None = None              # theta_s of the outgoing directions' polar zoom [rad]; None: off
    dir_zoom_mix: float = 0.0                  # the linear share of that zoom; 0: pure log
    dir_zoom_mag: float | None = None          # the local zoom instead: m-fold at 0, ~1 beyond ~3 sqrt(m) theta_s
    dir_zoom_nucleons_max: int | None = None   # events with more outgoing nucleons (nuclear interactions) stay unzoomed
    energy_zoom: float | None = None           # u_s of the outgoing energies' local zoom at their cap (u = 0)
    energy_zoom_mag: float | None = None       # its magnification m at u = 0
    zoom_fn: str = "atan"                      # the function of both local zooms: "atan", or "sinh", whose inverse is
                                               # in closed form (geometry/zoom.py)

    # ---- model_conf: reflow, legacy (legacy/reflow.py) ---------------------------------------------------------------
    reflow_path: str | None = None             # the teacher's checkpoint; what it generates from x_0 is the target
    reflow_every: int = 1                      # on every n-th training step
    reflow_start_epoch: int = 0                # from this epoch on the teacher is the student itself, as the last epoch
                                               # left it; 0: never

    # ---- derived -----------------------------------------------------------------------------------------------------
    max_seq_l: int                     # model_args.max_seq_l; fresh: at least meta.json ntokens
    pdgids_template: torch.Tensor      # model_conf.pdgids; fresh: meta.json particles, sorted
    manifold: ProductManifold          # build_manifold(model_conf.manifold)
    model_args: dict[str, Any]         # model_conf.model_args, completed
    cond_scalars: tuple[str, ...]      # the names in model_conf.cond_scalars, token by token (an entry is a name or a
                                       # list of names); fresh: else meta.json's
    n_prefix: int                      # the number of prefix tokens: the conditioning tokens and E_dep
    max_loss_weight_flow: float        # model_conf key, default max_loss_weight: the floor of the flow-map term's lv
    max_loss_weight_edep: float        # model_conf key, default max_loss_weight: the floor of the E_dep cell's lv
    edep_whiten_global: tuple[float, float] | None  # model_conf key; legacy.edep_token: (c, s), one map
                                                    # y = (logit u - c) / s for every event
    mask_conf: dict                    # model_conf key, default {}
    inverse_events: bool               # mask_conf.p_forward < 1 (0.5 when a mask_conf leaves it out): some events
                                       # generate the incoming particle (legacy)
    max_energy: float                  # model_conf.max_energy; fresh: else meta.json
    cutoff_mev: float                  # dl_conf.lds_args.cutoff_mev; fresh: meta.json first
    amp_dtype: torch.dtype | None      # additional.precision: bf16* -> bfloat16, 16* -> float16, else None
    len_buckets: tuple[int, ...] | None  # dl_conf.len_buckets as lengths (resolve_len_buckets): training cuts each
                                       # batch or piece to its bucket's length; in pack mode the first is len_pack
    shards: int | None                 # meta.json's: the files the dataset is split into; None: one file
    reflow_kwargs: dict                # model_conf key, default {}
    edep_ae: dict | None               # model_conf.edep_ae, loaded: {"config", "state_dict"} of the frozen per-layer
                                       # E_dep autoencoder
    n_lat: int                         # its latent width K; the flow carries the latent as one extra token (0: off)
    base_conf: dict                    # default {}
    dl_conf: dict
    opt_conf: dict
    odeint_conf: dict                  # default {}; read through solve_options
    val_conf: dict                     # default {}
    config: dict                       # the whole config, as resolved
    state_dict: dict | None            # the checkpoint's; None: fresh training

    @property
    def base_head_lik(self) -> bool:
        """The base head is fitted by likelihood (``base_conf.base_head_lik``); else legacy (``legacy/base_nn.py``).

        Used for starting every flow, old or new, from its own kind of prior (e.g. ``build_base_head``).
        """
        return self.base_conf.get("base_head_lik", False)

    @property
    def edep_is_legacy(self) -> bool:
        """The E_dep token is not whitened, or whitened with a legacy option (``legacy/edep_token.py``).

        Used for getting the right deposit from old flows, which carry it in another unit (``BaseDist``).
        """
        return (not self.edep_whiten or self.edep_whiten_max_sig is not None or self.edep_whiten_global is not None
                or self.edep_whiten_feed)

    @property
    def solve_options(self) -> SolveOptions:
        """``odeint_conf`` with its defaults, read anew every time: lego_eval changes the dict of a built model.

        Used for generating with other solver settings without building the flow again (e.g. ``Solvers``).
        """
        return SolveOptions(**_option_values(SolveOptions, {"amp": self.amp_dtype, **self.odeint_conf}))


@dataclass(frozen=True, kw_only=True)
class SolveOptions:
    """``odeint_conf``: how generation solves the flow (cfm/solvers.py)."""

    method: str = "midpoint"                 # euler, midpoint or rk4 (cfm/ode.py); any other: an ODESolver's (legacy)
    step_size: float = 0.04                  # round(1 / step_size) equal steps
    time_grid: Any = None                    # an explicit grid from 0 to 1 instead, used as given
    amp: Any = None                          # the autocast precision ("bf16", "32"); absent: the training's

    len_buckets: Any = "auto"                # the lengths that the events are solved at, in groups
                                             # (bucketing.group_events); None: the whole batch at its length
    len_mode: str | None = None              # "pack": the events of at most len_pack tokens share rows of that many
    len_pack: int = 64                       # slots (cfm/packing.py)
    split_size: int | None = None            # the most rows solved at once; None: no limit

    fwd_compile: bool = False                # compile the field on the first call
    compile_dynamic: bool = True             # as one graph for every shape; False: a graph per shape
    compile_buckets: list | None = None      # the row counts that a group is filled up to: few shapes to compile

    sym_rand: bool = False                   # with canon_sym: a random symmetry of the face, as sym_aug
    filter_pdgid: Any = None                 # the outgoing PDG ids to keep; GenerateOut's couple_in_out_pdgids sets it
    return_timesteps: bool = False           # return the state at every grid point (Flow alone, not GenerateOut)
    return_base: bool = False                # return the base's sample, without a solve
    energy_balance: bool = False             # legacy/generate.py
    exit_consistency: bool = False           # legacy/generate.py


@dataclass(frozen=True, kw_only=True)
class ResolvedMultConfig:
    """A multiplicity config, resolved: the options of ``dl_conf`` and ``mm_conf``, and what ``_build_mult`` derives."""

    # ---- dl_conf -----------------------------------------------------------------------------------------------------
    bs: int = 4096                     # the events of a batch; also under mm_conf (legacy)
    num_workers: int = 4               # the processes that load the batches

    # ---- mm_conf -----------------------------------------------------------------------------------------------------
    kind: str = "ar"                   # ar (MultModel) | count_flow (CountFlow)
    event_types: int = 64              # count_flow: the components of the counts' joint distribution
    steps: int = 1                     # count_flow: the sampler's steps; any number for one trained model
    h_dim: int = 512                   # the trunk: its width,
    n_layers: int = 6                  # its layers
    n_heads: int = 8                   # and its attention heads
    dropout: float = 0.1               # its dropout. Never set model_args.layer_dropout: stochastic depth breaks DDP
    use_abs_pos_emb: bool = True       # ar: a learned embedding per species; model_args.rotary_pos_emb replaces it
    post_emb_norm: bool = True         # ar: a LayerNorm between the embeddings and the trunk
    canon_sym: bool = False            # as the flow's: every incoming position on the +x face
    sym_aug: bool = False              # on top, a random symmetry of that face
    train_inverse: bool = False        # legacy: also train InvModel, the incoming species from the outgoing set
    count_max: list | None = None      # each species' largest count in the training data: the count head's classes
                                       # above it are masked. Fresh: from the dataset; None: no mask
    sample_tail: float = 0.0           # ar: at sampling, each species' least likely counts that together hold at most
                                       # this probability are never sampled. Fresh: 1e-3; 0: off
    passthrough_head: bool = False     # the pass-through flag: the event keeps its incoming particle and nothing else
    passthrough_pdgids: tuple = (22, 2112, 130, 310, 12, -12, 14, -14, 3122)   # the incoming species that the head
                                       # covers: the neutrals
    passthrough_on: str = "in_embd"    # what the head of MultModel reads: trunk (its first output) | in_embd (legacy)
    passthrough_depth: int = 0         # the head's residual blocks (legacy)

    # ---- derived -----------------------------------------------------------------------------------------------------
    n_ptypes: int                      # len(ptypes)
    n_counts: int                      # the size of a count head, the counts 0 .. n_counts - 1: mm_conf.max_count;
                                       # fresh: else the data's largest count + 1
    n_ptypes_in: int                   # len(ptypes_in)
    ptypes: torch.Tensor               # mm_conf.ptypes, sorted; fresh: else meta.json particles
    ptypes_in: torch.Tensor            # mm_conf.ptypes_in, sorted; fresh: else meta.json particles_in
    cond_scalars: tuple[str, ...]      # the names in mm_conf.cond_scalars, token by token; fresh: else meta.json's
    n_cond: int                        # the number of conditioning values: a cuboid's Size holds three
    in_dim: int                        # n_cond + 7: the incoming particle's energy, momentum (3) and position (3)
    pos_scale: torch.Tensor            # mm_conf.pos_scale (default 50.0) as float32: half-width(s) d of
                                       # geom_trafos.on_cuboid, 0-dim (a cube) or per axis (3,)
    model_args: dict[str, Any]         # mm_conf key, default {}
    passthrough_dim: int               # mm_conf key, default h_dim: the width of the pass-through head
    dl_conf: dict
    mm_conf: dict
    opt_conf: dict | None              # top-level opt_conf, else mm_conf.opt_conf (legacy)
    val_conf: dict                     # default {}
    config: dict                       # the whole config, as resolved
    state_dict: dict | None            # the checkpoint's; None: fresh training
    data: Any                          # the MultDataset, when resolving read it for the count heads; else None
    inv_model_args: dict[str, Any]     # mm_conf keys, InvModel's (legacy); default: the key without inv_
    inv_h_dim: int
    inv_n_layers: int
    inv_n_heads: int


# ---- the flow --------------------------------------------------------------------------------------------------------

def resolve_legoltng_config(full_config: dict) -> ResolvedLEGOConfig:
    """Resolves a flow's config, or a flow's checkpoint ``{"config", "state_dict"}``.

    Used for building a flow from a short config or an old checkpoint alike (``Flow``, ``scripts/preflight.py``).
    """
    config, state_dict = _config_and_weights(full_config)
    _migrate_flow(config, state_dict)
    if state_dict is None:
        _complete_flow(config)
    _make_self_contained(config)
    rc = _build_flow(config, state_dict)
    check_flow(rc)
    return rc


def _migrate_flow(config: dict, state_dict: dict | None) -> None:
    """Brings an older config or checkpoint to today's form, in place.

    Its keys get today's names, its ``model_args`` what its older weights need, and weights without a ``step_gain`` one.

    Part of ``resolve_legoltng_config``.
    """
    model_conf, model_args = config["model_conf"], config["model_conf"]["model_args"]
    migrate_loss_weight_keys(model_conf)
    migrate_psd_keys(model_conf)
    rename_ntokens(model_args)
    drop_n_prefix(model_args)
    if state_dict is not None:
        apply_legacy_projection_in_out(model_args, state_dict)
        qk_norm_scale_compat(model_args, config["additional"])
    if state_dict and model_args.get("step_cond"):   # saved before the gain: at 0 the field ignores d
        state_dict.setdefault("step_gain", torch.zeros(1))


def _complete_flow(config: dict) -> None:
    """Fills in from the dataset what a config for fresh training leaves out; in place.

    Part of ``resolve_legoltng_config``, for a config without a checkpoint's weights.

    Raises:
        ValueError: the config does not fit the dataset (``check_fits_dataset``).
        KeyError: neither the config nor meta.json has ``max_energy``, or ``cutoff_mev``.
    """
    meta       = _read_meta(config)   # and its cutoff_mev into lds_args
    model_conf = config["model_conf"]
    model_args = model_conf["model_args"]
    lds_args   = config["dl_conf"]["lds_args"]

    _fill(model_conf, _conf_from_meta(meta))
    check_fits_dataset(model_conf, meta)
    model_conf["pdgids"]  = torch.tensor(meta["particles"], dtype=torch.int64).sort().values
    model_args["npdgids"] = len(model_conf["pdgids"]) + 1   # + 1: index 0 is padding
    ntypes = len(model_conf["cond_scalars"]) + 3   # one per conditioning token, E_dep, the incoming, the outgoing
    _fill(model_args, {"ntypes": ntypes})
    model_args["max_seq_l"] = max(model_args.get("max_seq_l") or 0, meta["ntokens"])   # room for the longest event

    for key, value in (("max_energy", model_conf.get("max_energy")), ("cutoff_mev", lds_args["cutoff_mev"])):
        if value is None:
            raise KeyError(f"{key} is missing from {lds_args['data']}/meta.json and from the config "
                           "(model_conf.max_energy, dl_conf.lds_args.cutoff_mev)")
    if "edep_excess_max_mev" not in meta: edep_excess_from_data(config)   # legacy: a dataset without the key


def _make_self_contained(config: dict) -> None:
    """Reads the files that a flow's config names into it, so that the saved flow holds them; in place.

    Also turns ``canon_sym`` off for a non-cube ``cuboid_dim``, writes out ``geom_encoder``'s repeated layers, sets the
    width of the latent token and records the x-transformers version.

    Part of ``resolve_legoltng_config``.
    """
    model_conf = config["model_conf"]
    model_args = model_conf["model_args"]
    canon_sym_off_unless_cube(model_conf)
    _load_named_files(config)
    _repeat_geom_layers(model_args.get("geom_encoder"))
    if model_conf.get("edep_ae"):   # the width of the network's latent token (CFMTrafo_x)
        model_args.setdefault("lat_dim", model_conf["edep_ae"]["config"]["K"])
    config["additional"]["x_transformers_version"] = str(XT_VERSION)


def _build_flow(config: dict, state_dict: dict | None) -> ResolvedLEGOConfig:
    """Builds the ``ResolvedLEGOConfig`` of a complete config, and sets the token layout for the whole process.

    Part of ``resolve_legoltng_config``.
    """
    model_conf, dl_conf, additional = config["model_conf"], config["dl_conf"], config["additional"]
    model_args = model_conf["model_args"]
    set_layout(*layout_of(model_conf))

    options = _option_values(ResolvedLEGOConfig, dl_conf | model_conf)
    if options["ot_coupling"] is True:
        options["ot_coupling"] = "exact"
    whiten_global = model_conf.get("edep_whiten_global")
    mask_conf     = model_conf.get("mask_conf") or {}
    edep_ae       = model_conf.get("edep_ae")
    n_lat         = edep_ae["config"]["K"] if edep_ae else 0

    return ResolvedLEGOConfig(
        **options,
        max_seq_l=model_args["max_seq_l"],
        pdgids_template=model_conf["pdgids"].contiguous(),
        manifold=build_manifold(model_conf["manifold"]),
        model_args=model_args,
        cond_scalars=cond_scalars(),
        n_prefix=n_prefix(),
        max_loss_weight_flow=model_conf.get("max_loss_weight_flow", options["max_loss_weight"]),
        max_loss_weight_edep=model_conf.get("max_loss_weight_edep", options["max_loss_weight"]),
        edep_whiten_global=None if whiten_global is None else tuple(whiten_global),
        mask_conf=mask_conf,
        inverse_events=bool(mask_conf) and mask_conf.get("p_forward", 0.5) < 1,
        max_energy=model_conf["max_energy"],
        cutoff_mev=dl_conf["lds_args"]["cutoff_mev"],
        amp_dtype=amp_dtype(additional.get("precision")),
        len_buckets=_training_buckets(dl_conf.get("len_buckets"), model_args["max_seq_l"], options),
        shards=additional.get("data_meta", {}).get("shards"),
        reflow_kwargs=model_conf.get("reflow_kwargs", {}),
        edep_ae=edep_ae,
        n_lat=n_lat,
        base_conf=config.get("base_conf") or {},
        dl_conf=dl_conf,
        opt_conf=config["opt_conf"],
        odeint_conf=config.get("odeint_conf", {}),
        val_conf=config.get("val_conf", {}),
        config=config,
        state_dict=state_dict,
    )


# ---- the multiplicity model ------------------------------------------------------------------------------------------

def resolve_mult_config(full_config: dict) -> ResolvedMultConfig:
    """Resolves a multiplicity model's config, or its checkpoint ``{"config", "state_dict"}``.

    Used for building a multiplicity model from a short config or an old checkpoint alike (e.g. ``MultModelBase``).
    """
    config, state_dict = _config_and_weights(full_config)
    check_mult(config["mm_conf"])
    if state_dict is None:
        data = _complete_mult(config)
    else:
        data, state_dict = None, _migrate_mult(config, state_dict)
    return _build_mult(config, state_dict, data)


def _complete_mult(config: dict) -> MultDataset | None:
    """Fills in from the dataset what a config for fresh training leaves out; in place.

    Returns what ``_fill_count_limits`` does: the dataset if it had to be read, or None.

    Part of ``resolve_mult_config``, for a config without a checkpoint's weights.

    Raises:
        ValueError: the config does not fit the dataset (``check_fits_dataset``), or it has two batch sizes.
    """
    meta      = _read_meta(config)   # and its cutoff_mev into lds_args
    from_meta = _conf_from_meta(meta)
    mm_conf, dl_conf = config["mm_conf"], config["dl_conf"]
    _fill(mm_conf, {k: from_meta[k] for k in ("cond_scalars", "cond_dims", "max_energy") if k in from_meta})
    check_fits_dataset(mm_conf, meta)
    if "bs" in mm_conf and "bs" in dl_conf:
        require(mm_conf["bs"] == dl_conf["bs"],
                f"mm_conf.bs={mm_conf['bs']} != dl_conf.bs={dl_conf['bs']}: set dl_conf.bs alone")

    set_layout(*layout_of(mm_conf))
    _fill(mm_conf, {
        "max_out_particles": meta["ntokens"] - (n_prefix() + 1),
        "ptypes": meta["particles"],
        "ptypes_in": meta["particles_in"],
        "sample_tail": 1e-3,
    })
    for key in ("ptypes", "ptypes_in"):   # sorted, as vocab_index needs them
        mm_conf[key] = torch.as_tensor(mm_conf[key]).sort().values
    return _fill_count_limits(config)


def _fill_count_limits(config: dict) -> MultDataset | None:
    """Fills in ``max_count`` and ``count_max``, read off the dataset's events; in place.

    ```
    max_count   one number: the size of a count head, the largest count of any species + 1
    count_max   a list: each species' own largest count
    ```

    Returns the dataset, which training then uses, or None: the config has both.

    Part of ``_complete_mult``.
    """
    mm_conf = config["mm_conf"]
    if "max_count" in mm_conf and "count_max" in mm_conf:
        return None
    data   = MultDataset(config)   # it reads the tokens by the layout set above
    counts = data.events.counts    # (N, n_ptypes)
    _fill(mm_conf, {
        "max_count": int(counts.max()) + 1,
        "count_max": counts.amax(0).tolist(),
    })
    return data


def _migrate_mult(config: dict, state_dict: dict) -> dict:
    """Updates an older checkpoint's config, in place, and returns its state dict in today's layout.

    Part of ``resolve_mult_config``, for a checkpoint.
    """
    mm_conf = config["mm_conf"]
    config.setdefault("dl_conf", {})
    mm_conf.setdefault("max_count", mm_conf.get("max_out_particles"))
    model_args     = mm_conf.get("model_args", {})
    inv_model_args = mm_conf.get("inv_model_args", model_args)
    qk_norm_scale_compat(model_args, config["additional"])
    if inv_model_args is not model_args:   # if they are one dict, its scale is cubed by now
        qk_norm_scale_compat(inv_model_args, config["additional"])
    return migrate_legacy_mult_heads(state_dict, n_ptypes=len(mm_conf["ptypes"]))


def _build_mult(config: dict, state_dict: dict | None, data: MultDataset | None) -> ResolvedMultConfig:
    """Builds the ``ResolvedMultConfig`` of a complete config, and sets the token layout for the whole process.

    Part of ``resolve_mult_config``.
    """
    mm_conf, dl_conf = config["mm_conf"], config["dl_conf"]
    config["additional"]["x_transformers_version"] = str(XT_VERSION)
    set_layout(*layout_of(mm_conf))

    options    = _option_values(ResolvedMultConfig, dl_conf | mm_conf)
    ptypes     = torch.as_tensor(mm_conf["ptypes"])
    ptypes_in  = torch.as_tensor(mm_conf["ptypes_in"])
    model_args = mm_conf.get("model_args", {})
    n_counts   = mm_conf["max_count"]   # the size of a count head: the counts 0 .. n_counts - 1
    if not options["count_max"]:        # an old checkpoint: each of them is allowed for every species
        options["count_max"] = [n_counts - 1] * len(ptypes)

    return ResolvedMultConfig(
        **options,
        n_ptypes=len(ptypes),
        n_counts=n_counts,
        n_ptypes_in=len(ptypes_in),
        ptypes=ptypes.contiguous(),
        ptypes_in=ptypes_in.contiguous(),
        cond_scalars=cond_scalars(),
        n_cond=n_cond(),
        in_dim=n_cond() + 7,   # and the incoming particle: energy, momentum (3), position (3)
        pos_scale=torch.as_tensor(mm_conf.get("pos_scale", 50.0), dtype=torch.float32),
        model_args=model_args,
        passthrough_dim=mm_conf.get("passthrough_dim", options["h_dim"]),
        dl_conf=dl_conf,
        mm_conf=mm_conf,
        opt_conf=config.get("opt_conf", mm_conf.get("opt_conf")),
        val_conf=config.get("val_conf", {}),
        config=config,
        state_dict=state_dict,
        data=data,
        inv_model_args=mm_conf.get("inv_model_args", model_args),
        inv_h_dim=mm_conf.get("inv_h_dim", options["h_dim"]),
        inv_n_layers=mm_conf.get("inv_n_layers", options["n_layers"]),
        inv_n_heads=mm_conf.get("inv_n_heads", options["n_heads"]),
    )


# ---- the values an option may name -----------------------------------------------------------------------------------

def resolve_len_buckets(spec, max_seq_l: int) -> tuple[int, ...] | None:
    """Returns the ascending bucket lengths a ``len_buckets`` spec names, ``max_seq_l`` the last; None: no buckets.

    A list is taken as given, without its lengths of ``max_seq_l`` or more. ``"auto"`` is four lengths per octave
    from 8 on (8, 10, 12, 14, 16, 20, ...): an event of 7 tokens or more is padded by less than a quarter of its
    length.

    Used for saving the time that padding costs in training and generation (e.g. ``_training_buckets``).
    """
    if spec is None:
        return None
    if spec == "auto":
        n_octaves = max_seq_l.bit_length() - 3   # from 8 on
        spec      = [length * 2 ** octave for octave in range(n_octaves) for length in (8, 10, 12, 14)]
    shorter = {int(length) for length in spec if int(length) < max_seq_l}
    return (*sorted(shorter), max_seq_l)


def scale_batch(cfg: dict) -> None:
    """Turns a flow config written for one GPU into the run on all of ``run.devices``, in place.

    ``run.batch_scale`` is the total batch in one-GPU batches: k, by default the number of GPUs; false changes nothing.
        bs, len_max_tokens                       * k / GPUs
        lr, adamw_lr                             * sqrt(k)
        max_steps, ckpt_every_n_steps, schedule  / f,   f = 12 k / (k + 11)
        ema_decay                                ** f
        epochs                                   * k / f, rounded up
    Every step key is in one-GPU steps, but a checkpoint's name has the real step: a cooldown branch from ``step=b``
    sets ``cooldown_start: b * f``.
    Tested at k = 4 (f = 3.2) with a cooldown over half the run; other k are not thoroughly tested, and 8 lost quality.
    """
    run, config = cfg["run"], cfg["config"]
    additional  = config.setdefault("additional", {})
    gpus = (len(run["devices"]) if isinstance(run["devices"], list) else run["devices"]) * run.get("nodes", 1)
    k    = run.get("batch_scale")
    k    = gpus if k is None else k
    if run["train_model"] != "fm" or k is False or k == gpus == 1:
        return
    dl, opt = config["dl_conf"], config["opt_conf"]
    sched   = opt.get("scheduler") or {}
    if sched.get("cooldown_start") and not run.get("max_steps"):
        raise ValueError("a schedule with cooldown_start on several GPUs needs run.max_steps")   # epochs are rounded
    f = 12 * k / (k + 11)
    additional.update(batch_scale=k, batch_split=[gpus, run.get("accumulate_grad_batches", 1)])
    dl["bs"] = max(1, int(dl["bs"] * k / gpus))
    if dl.get("len_max_tokens"):
        dl["len_max_tokens"] = int(dl["len_max_tokens"] * k / gpus)
    for key in ("lr", "adamw_lr"):
        opt[key] *= k ** 0.5
    if sched.get("cls") in ("warmup_constant", "warmup_linear"):
        sched.setdefault("warmup_steps", 2000)   # their default, scaled with the rest
    for d, keys in ((run, ("max_steps", "ckpt_every_n_steps")),
                    (sched, ("warmup_steps", "cooldown_start", "cooldown_steps"))):
        for key in keys:
            if d.get(key):
                d[key] = max(1, round(d[key] / f))
    if run.get("ema_decay"):
        run["ema_decay"] **= f
    run["epochs"] = math.ceil(run["epochs"] * (k + 11) / 12)


def amp_dtype(precision) -> torch.dtype | None:
    """Returns the autocast dtype of a Lightning ``precision`` (``bf16*``, ``16*``) or a torch dtype; None: fp32.

    Used for generating in the precision of the training unless another is asked for (``Solvers``, ``_build_flow``).
    """
    if isinstance(precision, torch.dtype):
        return None if precision is torch.float32 else precision
    name = str(precision).strip().lower()
    if name.startswith("bf16"):
        return torch.bfloat16
    if name.startswith("16"):
        return torch.float16
    return None


# ---- plumbing --------------------------------------------------------------------------------------------------------

def _config_and_weights(full_config: dict) -> tuple[dict, dict | None]:
    """Returns a deep copy of a checkpoint dict or a bare config, as (config, state_dict or None).

    Shared by ``resolve_legoltng_config`` and ``resolve_mult_config``.
    """
    full   = copy.deepcopy(full_config)
    config = full.get("config", full)
    config.setdefault("additional", {})
    return config, full.get("state_dict")


def _option_values(cls, conf: dict) -> dict:
    """Returns every option of the dataclass ``cls`` (its fields with a default): ``conf``'s value, else the default.

    Shared by ``_build_flow``, ``_build_mult`` and ``ResolvedLEGOConfig.solve_options``.
    """
    options = [f for f in fields(cls) if f.default is not MISSING]
    return {f.name: conf.get(f.name, f.default) for f in options}


def _fill(conf: dict, defaults: dict) -> None:
    """Gives ``conf`` the keys of ``defaults`` that it lacks; in place.

    Shared by ``_complete_flow``, ``_complete_mult`` and ``_fill_count_limits``.
    """
    for key, value in defaults.items():
        conf.setdefault(key, value)


def _training_buckets(spec, max_seq_l: int, options: dict) -> tuple[int, ...] | None:
    """Returns the bucket lengths of training; in pack mode the first is ``len_pack``, the length of a packed row.

    A wrapper around ``resolve_len_buckets``, which does not know the pack mode. Part of ``_build_flow``.
    """
    buckets = resolve_len_buckets(spec, max_seq_l)
    if buckets is None or options["len_mode"] != "pack":
        return buckets
    len_pack = min(options["len_pack"], max_seq_l)
    return (len_pack, *(length for length in buckets if length > len_pack))


def _read_meta(config: dict) -> dict:
    """Reads the dataset's meta.json (``dl_conf.lds_args.data``) and keeps it in ``additional.data_meta``.

    Its ``cutoff_mev`` goes into ``lds_args``; the config's own stands only where the file has none.

    Shared by ``_complete_flow`` and ``_complete_mult``.

    Raises:
        ValueError: ``dl_conf.lds_args.data`` is missing, or a ``.pt`` file.
    """
    lds_args = config.get("dl_conf", {}).get("lds_args", {})
    folder   = lds_args.get("data")
    require(folder is not None and not str(folder).endswith(".pt"),
            f"fresh training needs dl_conf.lds_args.data, a dataset directory with a meta.json, got {folder}")
    meta = json.loads(Path(folder, "meta.json").read_text())
    config["additional"]["data_meta"] = meta
    lds_args["cutoff_mev"] = meta.get("cutoff_mev", lds_args.get("cutoff_mev"))
    return meta


def _conf_from_meta(meta: dict) -> dict:
    """Returns the ``model_conf`` keys that a dataset brings, from its meta.json.

    Shared by ``_complete_flow`` and ``_complete_mult``.
    """
    spec, dims = layout_of(meta)
    conf = {"cond_scalars": tuple(spec), "cond_dims": dims or {}}   # {"Size": 3}: Size holds a cuboid's three edges
    conf |= {k: meta[k] for k in ("max_energy", "energy_kin", "cuboid_dim") if k in meta}
    if "edep_excess_max_mev" in meta:   # the largest E_dep - E_in [MeV] per incoming species: the margins of E_dep
        conf["edep_excess_mev"] = _by_pdgid(meta["edep_excess_max_mev"])
    if "out_excess_max_mev" in meta:    # the largest E_out - E_in [MeV] per pair of species: the margins of E_out
        conf["out_excess_mev"] = _by_pdgid(meta["out_excess_max_mev"])
    return conf


def _by_pdgid(table: dict) -> dict:
    """Converts a table per species from JSON, whose keys are strings, to ``{pdgid: value}``; nested tables too.

    Part of ``_conf_from_meta``.
    """
    by_pdgid = {}
    for key, value in table.items():
        pid = int(float(key))
        by_pdgid[pid] = _by_pdgid(value) if isinstance(value, dict) else float(value)
    return by_pdgid


def _load_named_files(config: dict) -> None:
    """Replaces the files that a config names by what they hold, so that the saved flow carries it; in place.

    ``base_conf.base_head``: a head's state dict, or a flow checkpoint whose config carries one.
    ``model_conf.edep_ae``: ``{path: ...}``, the output of ``scripts/train_edep_ae.py``: ``{"config", "state_dict"}``.

    Part of ``_make_self_contained``.
    """
    base_conf = config.get("base_conf") or {}
    base_head = base_conf.get("base_head")
    if isinstance(base_head, str):
        saved   = torch.load(base_head, map_location="cpu", weights_only=False)
        is_flow = "config" in saved
        base_conf["base_head"] = saved["config"]["base_conf"]["base_head"] if is_flow else saved
    edep_ae = config["model_conf"].get("edep_ae")
    if edep_ae is not None and "state_dict" not in edep_ae:
        saved = torch.load(edep_ae["path"], map_location="cpu", weights_only=False)
        config["model_conf"]["edep_ae"] = {**saved, **edep_ae}


def _repeat_geom_layers(geom: dict | None) -> None:
    """Replaces ``model_args.geom_encoder``'s ``repeat`` by that many copies of its ``layers``; in place.

    Part of ``_make_self_contained``.
    """
    if geom is None:
        return
    layers = [[float(v) for v in row] for row in geom.get("layers") or []]
    geom["layers"] = layers * int(geom.pop("repeat", 1))
