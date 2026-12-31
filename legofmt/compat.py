"""Adapters for older checkpoints, configs and dataset files, and the patches to x-transformers.

Kept in one file so that the support for older artefacts is visible in one place: when one is dropped, delete its
entry here and its call sites. The model code of options that left the recipe is in ``legofmt/legacy/``.

```
1. state_dict migrations   applied once, at load: an older checkpoint's keys and shapes -> the current layout
2. runtime switches        change how a loaded model runs, on every forward, for as long as it is loaded
3. format deprecations     older spellings of config keys, and dataset files in an older format
```

Covered by ``tests/test_compat.py`` and ``tests/test_xt_compat.py``.
"""

import types
import warnings
from importlib.metadata import version as _dist_version

import torch
from packaging.version import Version
from torch import nn
from x_transformers import x_transformers as xt
from x_transformers.attend import Attend

from legofmt.data.struct import _F


# ---- 1. state_dict migrations ----------------------------------------------------------------------------------------

def apply_legacy_projection_in_out(model_args: dict, state_dict: dict) -> None:
    """Sets ``model_args.dim_in_out = h_dim`` for a checkpoint that holds ``vf.project_in`` linears; in place.

    With ``dim_in_out`` set, the network is built with ``project_in`` / ``project_out`` (``legacy/cfm_trafo_x.py``), so
    ``load_state_dict`` finds them.

    Used for running old checkpoints that have an extra layer before and after the encoder (``_migrate_flow``).
    """
    if any(k.startswith("vf.project_in.") for k in state_dict):
        model_args["dim_in_out"] = model_args["h_dim"]


def migrate_legacy_mult_heads(state_dict: dict, n_ptypes: int) -> dict:
    """Returns a multiplicity checkpoint's state_dict with its per-position layers merged into the current tables.

    An older checkpoint holds ``n_ptypes`` linears ``proj_out_.{i}`` and ``n_ptypes - 1`` embeddings ``embd_in_.{i}``,
    one per outgoing species ``i``. They become ``proj_out_w`` (n_ptypes, h_dim, n_counts), ``proj_out_b`` (n_ptypes,
    n_counts) and the one table ``embd_in_.weight``, the per-species embeddings concatenated. A current state_dict is
    returned as it is.

    Used for loading the weights of old multiplicity models, which store them in another form (``_migrate_mult``).
    """
    has_legacy_proj = "proj_out_.0.weight" in state_dict
    has_legacy_embd = "embd_in_.0.weight" in state_dict
    if not (has_legacy_proj or has_legacy_embd):
        return state_dict

    out = {k: v for k, v in state_dict.items() if not k.startswith(("proj_out_.", "embd_in_."))}
    if has_legacy_proj:
        weights = [state_dict[f"proj_out_.{i}.weight"].mT.contiguous() for i in range(n_ptypes)]
        biases  = [state_dict[f"proj_out_.{i}.bias"] for i in range(n_ptypes)]
        out["proj_out_w"] = torch.stack(weights)
        out["proj_out_b"] = torch.stack(biases)
    if has_legacy_embd:
        embeddings = [state_dict[f"embd_in_.{i}.weight"] for i in range(n_ptypes - 1)]
        out["embd_in_.weight"] = torch.cat(embeddings)
    return out


# ``CFMTrafo_x`` parameter and buffer names in older checkpoints -> current names.
LEGACY_PARAM_NAMES: dict[str, str] = {
    "l_mask_":       "cond_w_mask",
    "b_mask_":       "cond_bi_mask",
    "bo_mask_":      "cond_bo_mask",
    "l_types_":      "cond_w_types",
    "b_types_":      "cond_bi_types",
    "bo_types_":     "cond_bo_types",
    "l_pdgids_":     "cond_w_pdgids",
    "b_pdgids_":     "cond_bi_pdgids",
    "bo_pdgids_":    "cond_bo_pdgids",
    "energy_lrange": "energy.log_range",
    "energy_margin": "energy.margin",
}


def rename_legacy_params(state_dict, prefix, *_) -> None:
    """Renames an older checkpoint's ``CFMTrafo_x`` parameters in ``state_dict`` (``LEGACY_PARAM_NAMES``); in place.

    A ``load_state_dict`` pre-hook: ``prefix`` is the module's key prefix. Warns when it renames a key.

    Used for loading the weights of old flows, which store them under other names (``CFMTrafo_x``).
    """
    renames = {prefix + old: prefix + new for old, new in LEGACY_PARAM_NAMES.items() if prefix + old in state_dict}
    if not renames:
        return
    for old, new in renames.items():
        state_dict[new] = state_dict.pop(old)
    old, new = next(iter(renames.items()))
    warnings.warn(f"Remapping legacy CFMTrafo_x keys (e.g. {old!r} -> {new!r}); re-save to silence.",
                  DeprecationWarning, stacklevel=4)


def split_no_decay_group(checkpoint: dict, opt, params: list) -> None:
    """Adds the group without weight decay to the optimizer state of a flow checkpoint saved without it; in place.

    ```
    the checkpoint   Muon, AdamW                        written before ``muon_factory`` took ``no_decay``
    the run          Muon, AdamW, AdamW without decay   the last one: ``lv``, ``lv_flow`` and ``step_gain``
    ```

    Its parameters leave the AdamW group; they keep their moments and that group's schedule. ``opt`` is the run's
    optimizer and ``params`` its parameters in the order it was given them (``_opt_params``). Any other checkpoint or
    run is left as it is.

    Used for resuming a run that was started with an older version of the code (``LEGOLtng.on_load_checkpoint``).
    """
    stored = [state["param_groups"] for state in checkpoint.get("optimizer_states", ())]
    old    = [groups for groups in stored if len(groups) == 2]
    if not old or len(opt.param_groups) != 3:
        return

    # the old AdamW group held every parameter of fewer than 2 dimensions, in the order of params
    exempt_ids = {id(p) for p in opt.param_groups[2]["params"]}
    is_exempt  = [id(p) in exempt_ids for p in params if p.dim() < 2]
    for groups in old:
        muon, adamw = groups
        decayed   = [i for i, exempt in zip(adamw["params"], is_exempt) if not exempt]
        undecayed = [i for i, exempt in zip(adamw["params"], is_exempt) if exempt]
        groups[:] = [muon, {**adamw, "params": decayed}, {**adamw, "params": undecayed, "weight_decay": 0.0}]
    for schedule in checkpoint.get("lr_schedulers", ()):
        for state in (schedule, *schedule.get("_schedulers", ())):   # SequentialLR: its schedules' too
            _repeat_adamw_lr(state)


def _repeat_adamw_lr(state: dict) -> None:
    """Gives the third parameter group the AdamW group's learning rates in a schedule's ``state``; in place.

    Part of ``split_no_decay_group``.
    """
    for key in {"base_lrs", "_last_lr"} & state.keys():   # one learning rate per group
        muon_lr, adamw_lr = state[key]
        state[key] = [muon_lr, adamw_lr, adamw_lr]


# ---- 2. runtime switches: they act for as long as the model is loaded ------------------------------------------------

# x-transformers before 2.25.5 applied ``attn_qk_norm_scale`` to q, to k and as the kernel's scale, so the attention
# logits were scale**3 cos(theta); later ones apply it once. A checkpoint records the library it was trained with, so an
# old one keeps its effective scale under a newer library.
XT_VERSION       = Version(_dist_version("x-transformers"))
XT_QK_NORM_FIX   = Version("2.25.5")
XT_QK_NORM_SCALE = 10   # the library's default


def qk_norm_scale_compat(model_args: dict, additional: dict) -> None:
    """Cubes ``model_args.attn_qk_norm_scale`` for a checkpoint trained before x-transformers 2.25.5; in place.

    Only with ``attn_qk_norm`` and an installed x-transformers of 2.25.5 or later.

    Used for running old checkpoints correctly under a newer x-transformers (``_migrate_flow``, ``_migrate_mult``).

    Args:
        model_args: the transformer's arguments (the flow's, or the multiplicity model's).
        additional: the config's ``additional`` section; its ``x_transformers_version`` is the version the checkpoint
            was trained with (absent: before 2.25.5).

    Raises:
        RuntimeError: a checkpoint trained with 2.25.5 or later meets an older installed x-transformers.
    """
    if not model_args.get("attn_qk_norm"):
        return
    trained_with = additional.get("x_transformers_version")
    old_ckpt     = trained_with is None or Version(trained_with) < XT_QK_NORM_FIX
    old_xt       = XT_VERSION < XT_QK_NORM_FIX
    if old_ckpt == old_xt:   # both use the scale alike
        return
    if old_xt:
        raise RuntimeError(f"checkpoint trained with x-transformers {trained_with} (single qk_norm scale) cannot be "
                           f"loaded by {XT_VERSION}; use x-transformers >= {XT_QK_NORM_FIX}.")
    scale = model_args.get("attn_qk_norm_scale", XT_QK_NORM_SCALE)
    model_args["attn_qk_norm_scale"] = scale ** 3


# In bf16, rounding the unit vectors q and k shifts cos(theta) by ~2**-8, so the logits by ~qk_norm_scale / 256:
# negligible at the library default 10, but O(1) at the effective scale 1000 of a pre-2.25.5 checkpoint (relative
# error 0.27 in bf16, 0.03 with fp32 attention). Only those checkpoints get the fp32 kernel.
FP32_ATTN_QK_SCALE = 100


def fp32_attention_if_needed(module: nn.Module, model_args: dict) -> None:
    """Makes every ``Attend`` of ``module`` run in fp32 even under autocast, where bf16 would blur its logits.

    That is with ``attn_qk_norm`` and a scale above ``FP32_ATTN_QK_SCALE``.

    Used for keeping old checkpoints accurate when they run in 16-bit precision (e.g. ``CFMTrafo_x``).
    """
    scale = model_args.get("attn_qk_norm_scale", XT_QK_NORM_SCALE)
    if not (model_args.get("attn_qk_norm") and scale > FP32_ATTN_QK_SCALE):
        return

    def in_fp32(attend):
        def forward(q, k, v, *args, **kwargs):
            with torch.autocast(q.device.type, enabled=False):
                return attend(q.float(), k.float(), v.float(), *args, **kwargs)
        return forward

    for m in module.modules():
        if isinstance(m, Attend):
            m.forward = in_fp32(m.forward)


def dynamic_shape_attention() -> None:
    """Patches x-transformers, so that one compiled graph (``dynamic=True``) serves every batch size and length.

    x-transformers masks ``Attention``'s output with ``einx.where('b n, b n d, -> b n d', mask, out, 0.)``, and einx
    traces per concrete shape, so dynamo specialises both dims and compiles one graph per bucket shape. The patch
    replaces that one pattern by the equivalent ``torch.where``. It acts on the whole process; a second call does
    nothing.

    Used for not waiting for a new compile whenever the batch size or length changes (``compiled``).
    """
    einx = xt.einx
    if getattr(einx, "_legofmt_where", False):
        return

    def where(pattern, mask, out, val):
        if pattern != "b n, b n d, -> b n d":
            return einx.where(pattern, mask, out, val)
        return torch.where(mask.unsqueeze(-1), out, val)

    functions = {name: getattr(einx, name) for name in dir(einx) if not name.startswith("_")}
    xt.einx   = types.SimpleNamespace(**functions | {"where": where, "_legofmt_where": True})


# ---- 3. format deprecations ------------------------------------------------------------------------------------------

def dataset_already_normalised(f: torch.Tensor, max_energy: float) -> bool:
    """Returns whether a dataset file already stores its incoming energy and E_dep on the model scale.

    Older files were normalised when they were written, and must not be normalised again. Such a file has every
    incoming energy in [0, 1]; a file in MeV is taken to have incoming energies above 1 MeV. With ``max_energy <= 1``
    the two cannot be told apart, and the file is taken to be in MeV. A file found normalised gives a
    DeprecationWarning.

    Used for loading older datasets with the right energies (``DataPrep.norm_e``).

    Args:
        f:          the dataset's tokens, as ``DataPrep.norm_e`` gets them.
        max_energy: the model's energy ceiling [MeV].
    """
    largest_in_energy = _F(f).in_cc[..., 0].max().item()
    normalised        = largest_in_energy <= 1.0 < max_energy
    if normalised:
        warnings.warn("dataset already carries the energy normalisation; skipping norm_e. Regenerate it to store MeV "
                      "and decouple it from max_energy.", DeprecationWarning, stacklevel=4)
    return normalised


def rename_ntokens(model_args: dict) -> None:
    """Renames ``model_args.ntokens``, as older checkpoints spell it, to ``max_seq_l``; in place.

    Used for building old flows with as many tokens as they were trained with (``_migrate_flow``).
    """
    if "ntokens" in model_args:
        model_args["max_seq_l"] = model_args.pop("ntokens")


def drop_n_prefix(model_args: dict) -> None:
    """Removes ``n_prefix`` from ``geom_encoder`` and ``energy_feats``, where older checkpoints store it; in place.

    The network reads it off the token layout (``struct.n_prefix``).

    Used for loading old flows whose configs hold an option that no longer exists (``_migrate_flow``).
    """
    for option in ("geom_encoder", "energy_feats"):
        (model_args.get(option) or {}).pop("n_prefix", None)


# Older configs name the learned loss weights ``uncert_*`` and hold one ``lv`` per (t-bin, loss cell). Such an ``lv`` of
# ``bins * n_cells`` entries is reduced to one per loss cell by the mean of its variances ``exp(lv)``, because a
# converged Kendall cell sits at ``lv = log(L)``.
_LOSS_WEIGHT_KEYS = {
    "uncert_weighting": "learned_loss_weights",
    "uncert_min": "max_loss_weight",
    "uncert_min_flow": "max_loss_weight_flow",
    "uncert_lv": "loss_weights",
}


def migrate_loss_weight_keys(model_conf: dict) -> dict:
    """Renames an older ``model_conf``'s ``uncert_*`` keys and reduces a saved ``lv`` with t-bins to one per loss cell.

    Changes ``model_conf`` in place and returns it.

    Used for training with the loss weights of an older config or checkpoint (``_migrate_flow``, ``load_loss_weights``).
    """
    _rename(model_conf, _LOSS_WEIGHT_KEYS)
    model_conf.pop("uncert_bins", None)
    weights = model_conf.get("loss_weights") or {}
    if "lv" in weights:
        n_cells = 3 + bool(model_conf.get("edep_cell")) + (model_conf.get("edep_ae") is not None)   # loss.cell_names
        weights["lv"] = _without_t_bins(weights["lv"], n_cells)
    return model_conf


def _without_t_bins(lv: torch.Tensor, n_cells: int) -> torch.Tensor:
    """Returns the log-variances ``lv`` with one per loss cell: those of several t-bins are averaged as variances.

    Part of ``migrate_loss_weight_keys``.
    """
    if lv.numel() <= n_cells:
        return lv
    variance = torch.exp(lv.reshape(-1, n_cells))   # (t-bins, cells)
    return torch.log(variance.mean(0))


# Older configs name the flow map's self-distillation ``one_step_euler_*``, and give its shortest step as the number of
# rungs, ``sections`` (d = 1, ..., 2**-(sections - 1)), where ``psd_short_n_steps`` is the shortest rung's step count.
_PSD_KEYS = {"one_step_euler_fac": "psd_fac", "one_step_euler_every": "psd_every",
             "one_step_euler_unlock": "psd_unlock", "one_step_euler_frac": "psd_frac"}


def migrate_psd_keys(model_conf: dict) -> dict:
    """Converts an older ``model_conf``'s ``one_step_euler_*`` keys to ``psd_*``, in place, and returns it.

    Used for training the flow map as older configs ask for it (``_migrate_flow``).
    """
    _rename(model_conf, _PSD_KEYS)
    if "one_step_euler_sections" in model_conf:
        model_conf.setdefault("psd_short_n_steps", 2 ** (model_conf.pop("one_step_euler_sections") - 1))
    return model_conf


def canon_sym_off_unless_cube(model_conf: dict) -> None:
    """Turns ``canon_sym`` off in ``model_conf``, with a warning, for a non-cube ``cuboid_dim``; in place.

    Used for not mistaking one face of a cuboid for another of a different size (``_make_self_contained``).
    """
    cuboid_dim = model_conf.get("cuboid_dim")
    is_cube    = not cuboid_dim or len(set(cuboid_dim)) == 1
    if model_conf.get("canon_sym") and not is_cube:
        warnings.warn("canon_sym rotates every face onto +x, and the fixed edges of a non-cube cuboid_dim cannot be "
                      "swapped like the axes (a three-edge Size can): canon_sym turned off", UserWarning, stacklevel=4)
        model_conf["canon_sym"] = False


def edep_margin_of(conf: dict) -> tuple:
    """Returns ``conf``'s ``(edep_margin, edep_margin_species)``, also read under their older names ``edep_wall*``.

    Unset: ``(False, None)``.

    Used for getting the right deposits from old checkpoints as well as new ones (e.g. ``EnergyScales``).
    """
    margin  = conf.get("edep_margin", conf.get("edep_wall", False))
    species = conf.get("edep_margin_species", conf.get("edep_wall_species"))
    return margin, species


# ---- plumbing --------------------------------------------------------------------------------------------------------

def _rename(conf: dict, names: dict[str, str]) -> None:
    """Renames ``conf``'s keys, ``{old: new}``, in place; where it holds both, the new key's value stays.

    Shared by ``migrate_loss_weight_keys`` and ``migrate_psd_keys``.
    """
    for old, new in names.items():
        if old in conf:
            conf.setdefault(new, conf.pop(old))


# ---- temporary: old names that files still use until they change too -------------------------------------------------

def legacy_param_rename(state_dict, prefix, *_) -> None:
    """``rename_legacy_params``, but the two energy buffers keep their old names, as in the network until it changes."""
    kept = {k: state_dict.pop(k) for k in (prefix + "energy_lrange", prefix + "energy_margin") if k in state_dict}
    rename_legacy_params(state_dict, prefix)
    state_dict.update(kept)


def needs_fp32_attention(model_args: dict) -> bool:
    """Returns whether a model needs fp32 attention: ``attn_qk_norm`` with a scale above ``FP32_ATTN_QK_SCALE``."""
    return bool(model_args.get("attn_qk_norm")) and model_args.get("attn_qk_norm_scale", 10) > FP32_ATTN_QK_SCALE


def fp32_attention(module: nn.Module) -> None:
    """Makes every ``Attend`` of ``module`` run in fp32 even under autocast (see ``needs_fp32_attention``)."""
    def _wrap(fwd):
        def forward(q, k, v, *args, **kwargs):
            with torch.autocast(q.device.type, enabled=False):
                return fwd(q.float(), k.float(), v.float(), *args, **kwargs)
        return forward

    for m in module.modules():
        if isinstance(m, Attend):
            m.forward = _wrap(m.forward)
