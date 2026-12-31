"""The rules a config must keep, one ``require(rule, message)`` each.

```
check_fits_dataset     a fresh model_conf or mm_conf, against its dataset's meta.json
check_flow             a flow's resolved config                      (legofmt.config calls it for every flow)
check_mult             a multiplicity model's mm_conf                (and this for every multiplicity model)
check_mult_fits_flow   a multiplicity model, against the flow it samples the counts for
```
"""

import warnings

from legofmt.data.struct import layout_of, prefix_widths, size_is_cuboid


def require(ok, message: str) -> None:
    """Raises a ``ValueError`` with ``message`` unless ``ok``.

    Used for stopping a wrong config early, with a message that says why (e.g. ``check_flow``).
    """
    if not ok:
        raise ValueError(message)


def check_fits_dataset(conf: dict, meta: dict) -> None:
    """Checks that a fresh ``model_conf`` or ``mm_conf`` names the conditioning scalars and the energies of its dataset.

    Used for not training a model that mistakes one condition or energy for another (``_complete_flow``,
    ``_complete_mult``).

    Raises:
        ValueError: the scalars are others, in another order, or of other dimensions; or ``max_energy`` is lower.
    """
    spec, dims           = layout_of(conf)
    data_spec, data_dims = layout_of(meta)
    if meta.get("cond_scalars"):
        require(tuple(spec) == tuple(data_spec), f"cond_scalars={tuple(spec)} != dataset layout {tuple(data_spec)}")
    require((dims or {}) == (data_dims or {}), f"cond_dims={dims} != the dataset's {data_dims}")
    ours, theirs = conf.get("max_energy") or 0, meta.get("max_energy", 0)
    require(ours >= theirs, f"max_energy={ours} is below the dataset's {theirs}: every event above it would be trained "
                            "as one of max_energy")


# ---- the flow --------------------------------------------------------------------------------------------------------

def check_flow(rc) -> None:
    """Checks a flow's config, resolved (``ResolvedLEGOConfig``).

    Used for not training or running a flow whose options contradict each other (``resolve_legoltng_config``).

    Raises:
        ValueError: at the first rule it breaks.
    """
    require(rc.ot_coupling in (False, "exact", "sinkhorn"),
            f"ot_coupling must be false, true / exact or sinkhorn, got {rc.ot_coupling!r}.")
    require(rc.t_dist in ("sd3", "sm_norm"), f"t_dist must be sd3 or sm_norm, got {rc.t_dist!r}.")
    require(rc.t_dist_shift > 0,
            f"t_dist_shift must be > 0 (t -> t^(1/k) leaves [0, 1] otherwise), got {rc.t_dist_shift}.")
    if rc.psd_fac > 0 and not rc.state_dict:   # a loaded checkpoint is not trained
        _check_flow_map(rc)
    if rc.base_head_lik:
        _check_base_head(rc)
    require(rc.len_buckets is not None or rc.len_mode == "split",
            f"dl_conf.len_mode {rc.len_mode} does nothing without dl_conf.len_buckets, e.g. auto.")
    if rc.len_buckets is not None:
        _check_lengths(rc)
    if rc.edep_ae is not None:
        _check_edep_ae(rc)
    _check_energies(rc)
    _check_zooms(rc)
    _check_shape(rc)
    if rc.model_args.get("geom_encoder") is not None:
        _check_geom_encoder(rc)
    if rc.model_args.get("energy_feats") is not None:
        _check_energy_feats(rc)
    if rc.model_args.get("cond_pool"):
        _check_cond_pool(rc)


def _check_flow_map(rc) -> None:
    """Checks the options of the flow map's self-distillation (``psd_*``). Part of ``check_flow``."""
    n_long, n_short = rc.psd_long_n_steps, rc.psd_short_n_steps   # the longer the step, the fewer of them
    require(rc.model_args.get("step_cond"),
            "psd_fac > 0 requires model_args.step_cond=True; without it the network never sees the step size and the "
            "loss collapses to a curvature penalty on the velocity field.")
    require(0 < n_long <= n_short and n_long.bit_count() == n_short.bit_count() == 1,
            f"psd_long_n_steps and psd_short_n_steps must be powers of 2 with long <= short, got {n_long} and "
            f"{n_short}.")
    require(rc.psd_method in ("euler", "midpoint", "rk4") and rc.psd_steps >= 1,
            f"psd_method must be euler, midpoint or rk4 in psd_steps >= 1 steps, got {rc.psd_method} in "
            f"{rc.psd_steps}.")
    require(0.0 <= rc.psd_unlock <= 1.0, f"psd_unlock must be in [0, 1], got {rc.psd_unlock}.")
    require(0.0 <= rc.psd_frac < 1.0, f"psd_frac must be in [0, 1), got {rc.psd_frac}.")
    if rc.psd_frac > 0:
        require(rc.psd_every == 1, "psd_frac puts flow-map events into every step's forward: psd_every must be 1, got "
                                   f"{rc.psd_every}.")


# All must be on: ``tanh_theta`` samples the angles as the likelihood has them, the others switch on in the legacy head
# what the head fitted by likelihood always does.
_LIK_FLAGS = ("tanh_theta", "base_head_nout", "ang_shape", "ang_nout", "ang_species")


def _check_base_head(rc) -> None:
    """Checks the options of a base head fitted by likelihood (``base_head_lik``). Part of ``check_flow``."""
    conf    = rc.base_conf
    scalars = set(rc.cond_scalars)
    hidden  = conf.get("base_head_hidden")
    missing = [k for k in _LIK_FLAGS if not conf.get(k)]
    require(not missing and conf.get("scale_dist") == "sm_norm",
            f"base_head_lik needs scale_dist sm_norm and {_LIK_FLAGS}; got scale_dist "
            f"{conf.get('scale_dist')!r}, missing {missing}.")
    require(conf.get("base_head") is not None or rc.base_pretrain_batches > 0,
            "base_head_lik needs base_pretrain_batches > 0 or a saved base_conf.base_head.")
    require("Size" in scalars and ("X0" in scalars or {"Z", "A"} <= scalars),
            f"base_head needs the Size and X0 (or Z and A) conditioning scalars; got cond_scalars={rc.cond_scalars}.")
    require(hidden is None or len(hidden) == 2, f"base_head_lik needs base_head_hidden [trunk, group], got {hidden}.")


def _check_lengths(rc) -> None:
    """Checks how training batches events by length (``dl_conf.len_*``). Part of ``check_flow``."""
    require(rc.len_mode in ("split", "group", "pack"),
            f"dl_conf.len_mode must be 'split', 'group' or 'pack', got {rc.len_mode!r}.")
    if rc.len_mode == "split":
        require(rc.bs % rc.len_split == 0, f"dl_conf.len_split={rc.len_split} must divide dl_conf.bs={rc.bs}.")
    if rc.len_mode == "pack":
        require(rc.len_max_tokens is not None, "dl_conf.len_mode pack needs len_max_tokens, a batch's slots.")
        require(rc.model_args.get("geom_encoder") is None and rc.model_args.get("time_cond", True),
                "dl_conf.len_mode pack goes with neither geom_encoder nor time_cond: false (legacy).")


def _check_edep_ae(rc) -> None:
    """Checks a flow that carries the latent of a per-layer E_dep autoencoder (``edep_ae``). Part of ``check_flow``."""
    require(not rc.exclude_absorbed,
            "model_conf.exclude_absorbed skips the flow for absorbed events, but an edep_ae samples the E_dep layers "
            "from the latents the flow generates.")
    # split and pack lay the events out anew, and what they run does not carry the latent token
    keeps_layout = rc.len_buckets is None or rc.len_mode == "group"
    require(keeps_layout and not _reflows(rc) and not rc.inverse_events,
            "model_conf.edep_ae does not support training len_buckets in split or pack mode, reflow or inverse-mask "
            "events (mask_conf.p_forward < 1) yet.")


def _check_energies(rc) -> None:
    """Checks the options on the outgoing energies and on absorbed events. Part of ``check_flow``."""
    require(rc.overflow_delta >= 0, f"overflow_delta must be >= 0, got {rc.overflow_delta}.")
    if rc.energy_border:
        require(rc.overflow_delta == 0,
                "energy_border holds the outgoing energy in [0, 1], but overflow_delta puts targets at "
                f"{-rc.overflow_delta}, outside it: set overflow_delta to 0.")
    if rc.exclude_absorbed and (rc.cutoff_mev or 0.0) > 1.0:   # at a 0.1 MeV cutoff E_dep = E_in holds to ~0.1 MeV
        warnings.warn(f"model_conf.exclude_absorbed gives an absorbed event E_dep = E_in (+ 2 m_e for an e+), but at "
                      f"cutoff_mev={rc.cutoff_mev} the particles that escape below the cutoff are missing from its "
                      "deposit: a median 7 MeV at 10 MeV (Ar/Cu bricks)", UserWarning, stacklevel=2)


def _check_zooms(rc) -> None:
    """Checks the zooms of the outgoing directions and energies (``geometry/zoom.py``). Part of ``check_flow``."""
    require(rc.dir_zoom is None or rc.dir_zoom > 0, f"dir_zoom must be > 0 (rad) or absent, got {rc.dir_zoom}.")
    require(0.0 <= rc.dir_zoom_mix < 1.0, f"dir_zoom_mix must be in [0, 1), got {rc.dir_zoom_mix}.")
    if rc.dir_zoom_mag is not None:
        require(rc.dir_zoom_mag > 1 and rc.dir_zoom_mix == 0.0,
                f"dir_zoom_mag (the local zoom) must be > 1 and goes without dir_zoom_mix, got {rc.dir_zoom_mag} with "
                f"dir_zoom_mix {rc.dir_zoom_mix}.")
        require(rc.dir_zoom, f"dir_zoom_mag {rc.dir_zoom_mag} does nothing without dir_zoom.")
    n_max = rc.dir_zoom_nucleons_max
    require(n_max is None or (isinstance(n_max, int) and n_max >= 0),
            f"dir_zoom_nucleons_max must be an int >= 0 or absent, got {n_max}.")
    if rc.energy_zoom is not None or rc.energy_zoom_mag is not None:
        require((rc.energy_zoom or 0) > 0 and (rc.energy_zoom_mag or 0) > 1,
                f"energy_zoom (> 0) and energy_zoom_mag (> 1) go together, got {rc.energy_zoom} and "
                f"{rc.energy_zoom_mag}.")
    require(rc.zoom_fn in ("atan", "sinh"), f"zoom_fn must be atan or sinh, got {rc.zoom_fn}.")
    if rc.zoom_fn == "sinh":
        require(rc.dir_zoom_mag or rc.energy_zoom_mag, "zoom_fn sinh needs dir_zoom_mag or energy_zoom_mag.")


def _check_shape(rc) -> None:
    """Checks that a cuboid's shape is given once. Part of ``check_flow``."""
    cuboid_dim = rc.config["model_conf"].get("cuboid_dim")
    require(not (size_is_cuboid() and cuboid_dim),
            f"a cuboid's Size (cond_dims) and cuboid_dim={cuboid_dim} both give the shape: drop cuboid_dim (legacy).")


def _check_geom_encoder(rc) -> None:
    """Checks the layers that ``model_args.geom_encoder`` encodes. Part of ``check_flow``."""
    layers = rc.model_args["geom_encoder"]["layers"]
    require(layers and all(len(row) == 4 and min(row) > 0 for row in layers),
            "model_args.geom_encoder.layers must be rows of positive [thickness mm, density, Z, A].")


def _check_energy_feats(rc) -> None:
    """Checks the energies' Fourier features (``model_args.energy_feats``). Part of ``check_flow``."""
    require(rc.model_args["energy_feats"].get("n_freq", 2) >= 2,
            "model_args.energy_feats.n_freq must be >= 2 (frequencies 1 .. f_max).")


def _check_cond_pool(rc) -> None:
    """Checks the pooling of the conditioning tokens (``model_args.cond_pool``). Part of ``check_flow``."""
    args, model_conf = rc.model_args, rc.config["model_conf"]
    require(max(prefix_widths()) == 1,
            "model_args.cond_pool pools one value per conditioning token; a token holds several here "
            f"(cond_scalars {model_conf.get('cond_scalars')}, cond_dims {model_conf.get('cond_dims')}).")
    require(args.get("geom_encoder") is None and args.get("time_cond", True) and not _reflows(rc),
            "model_args.cond_pool does not go with geom_encoder (both stand in for the cond-scalar tokens), nor with "
            "time_cond: false (its forward does not pool) or reflow (legacy).")


def _reflows(rc) -> bool:
    """Returns whether a run reflows (legacy). Shared by ``_check_edep_ae`` and ``_check_cond_pool``."""
    return bool(rc.reflow_path) or rc.reflow_start_epoch > 0


# ---- the multiplicity model ------------------------------------------------------------------------------------------

def check_mult(mm_conf: dict) -> None:
    """Checks the names that an ``mm_conf`` picks, fresh or saved: ``kind`` and ``passthrough_on``.

    Used for not loading the weights of one kind of model into another (``resolve_mult_config``).

    Raises:
        ValueError: the package has none of that name.
    """
    kind = mm_conf.get("kind", "ar")
    require(kind in ("ar", "count_flow"), f"mm_conf.kind must be ar or count_flow, got {kind!r}")
    reads = mm_conf.get("passthrough_on", "in_embd")
    require(reads in ("trunk", "in_embd"), f"mm_conf.passthrough_on must be trunk or in_embd, got {reads!r}")


def check_mult_fits_flow(mult, flow) -> None:
    """Checks that a multiplicity model can sample the counts of a flow's events.

    Warns when the two cutoffs differ, when the multiplicity model counts a species that the flow does not know, and
    when the flow has never seen a pass-through event, but the multiplicity model has no ``passthrough_head`` to sample
    them.

    Used for not generating wrong events with two models that do not belong together (``GenerateOut``).

    Args:
        mult: the multiplicity model's config, resolved (``ResolvedMultConfig``).
        flow: the flow's (``ResolvedLEGOConfig``).

    Raises:
        ValueError: the multiplicity model's conditioning scalars are not the first of the flow's, in order, or have
            other dimensions.
    """
    names     = mult.cond_scalars
    mult_dims = mult.mm_conf.get("cond_dims") or {}
    flow_dims = flow.config["model_conf"].get("cond_dims") or {}
    require(names == flow.cond_scalars[:len(names)],
            f"mult cond_scalars {names} is not a prefix of the flow's {flow.cond_scalars}; cond carries only the "
            "flow's scalars.")
    require(all(mult_dims.get(name, 1) == flow_dims.get(name, 1) for name in names),
            f"mult cond_dims {mult_dims} != flow {flow_dims}: a cube's multiplicity model cannot read a cuboid's Size")
    cutoff = mult.dl_conf.get("lds_args", {}).get("cutoff_mev")
    if cutoff is not None and cutoff != flow.cutoff_mev:
        warnings.warn(f"mult cutoff_mev {cutoff} != flow {flow.cutoff_mev}: "
                      "the two energy scales disagree and mult_e_scale assumes they do not", stacklevel=3)
    unknown = set(mult.ptypes.tolist()) - set(flow.pdgids_template.tolist())
    if unknown:
        warnings.warn(f"the flow does not know the multiplicity model's species {sorted(unknown)}: the generated "
                      "events lack these particles", stacklevel=3)
    if flow.exclude_passthrough and not mult.passthrough_head:
        warnings.warn("the flow was trained without pass-through events (exclude_passthrough), but the multiplicity "
                      "model has no passthrough_head: the flow will generate them", stacklevel=3)
