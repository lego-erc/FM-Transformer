"""``GenerateOut``: a multiplicity checkpoint and a flow checkpoint put together into a generator.

One call, in the order it runs:

```
cond      [*cond_scalars, mom * E_MeV (3), pos (3), pdgid] per incoming particle, as given, a name with several
          values (a cuboid's Size: its 3 edges) in as many columns;
          [*cond_scalars, e, dir (3), pos (3), pdgid] on the model's scales: the position ray-traced onto the cube,
          the energy split off the momentum (_model_cond); after the scalars it is the incoming token. A cuboid's
          axes are relabelled first, its edges longest first, as DataPrep stores it; the output is relabelled back
counts    the multiplicity model samples the pass-through flag and the counts per species (sample_counts); a
          given gt_mult takes the counts' place, and then no event is a pass-through (gen_batch)
slots     n_s = c_s, scaled by max_particles / C and rounded at random when C = sum_s c_s > max_particles (fit_counts);
          the slots fill species by species (slot_species)
tokens    [prefix, incoming, slot_1 .. slot_max_particles], the prefix being the conditioning scalar tokens and the
          E_dep token (struct.py): each slot a copy of the incoming token with its species index, 0 when empty
          (build_batch)
flow      LEGOLtng.forward flows the base to the outgoing particles and E_dep; pass-through events skip it, and with
          model_conf.exclude_absorbed so do absorbed events (no outgoing particle)
output    the species stay vocabulary indices (pdgids_of: the PDG ids); the E_dep token capped at
          norm_edep_layer(E_in + excess(species)) (DataPrep.clamp_edep);
          an absorbed event's E_dep = E_in, + 2 m_e for an e+ (absorbed_deposit); an exit point just
          across an edge from the face its momentum leaves through mirrored onto that face (CubeTrace.exit_across_edge);
          with model_conf.edep_ae the E_dep layers [MeV], left in self.edep_layers
```

The momentum in ``cond`` must be energy-scaled, not unit-norm, or the event is conditioned on a ~1 MeV particle. The
output stays on the model's scales; ``physical=True`` returns it instead as a dict of named quantities in MeV and mm
(``DataPrep.decode``), which needs no knowledge of the scales or of the token layout.
``gen_model_w_g4_args`` takes Geant4-shaped arguments instead. The energy balance and exit consistency
(``odeint_conf``) and ``GenerateIn``, the reverse direction, are :mod:`legofmt.legacy.generate`.
"""

import warnings
from dataclasses import replace

import torch
import torch.nn.functional as F

from legofmt.cfm.project_model import is_compiled
from legofmt.compat import dynamic_shape_attention
from legofmt.data.write.norm import DataPrep
from legofmt.data.struct import (_F, _M, cond_dim, cond_positions, loss_mask, set_layout, species_values,
                                 vocab_index)
from legofmt.geometry.geom_trafos import permute_axes
from legofmt.geometry.raytracing_proj import CubeTrace
from legofmt.legacy.generate import balance_passthrough, close_balance, generate_in
from legofmt.main.modules import LEGOLtng
from legofmt.multiplicity.count_flow import mult_model
from legofmt.rng import REFILL, rng_on, rng_sub, uniform_like

# an absorbed e+ annihilates at rest, and its two photons' 2 m_e [MeV] are deposited too
_REST_DEPOSIT_MEV = {-11: 1.022}


def absorbed_deposit(e_in: torch.Tensor, pid_in: torch.Tensor) -> torch.Tensor:
    """Returns the E_dep [MeV] of absorbed events (no outgoing particle): ``E_in``, plus 2 m_e for an e+.

    ``e_in`` [MeV] and ``pid_in`` (raw pdgids) are (B,).
    """
    rest, _ = species_values(_REST_DEPOSIT_MEV, pid_in, e_in)
    return e_in + rest


def finish_flow(sols: torch.Tensor, e_in: torch.Tensor, pid_in: torch.Tensor, absorbed: torch.Tensor,
                dp: DataPrep) -> None:
    """Applies the output steps (module docstring) to the flow's tokens ``sols``, in place, but the E_dep layers.

    The E_dep token is capped (``DataPrep.clamp_edep``), an absorbed event deposits ``absorbed_deposit``, and an exit
    point just across an edge is mirrored onto the face its momentum leaves through. The validation metrics run it too
    (``val_metrics``, ``val_data``), so that they score the events ``GenerateOut`` makes.

    Args:
        sols:     (B, L, 8), the generated tokens on the model's scales.
        e_in:     (B,), the incoming energy [MeV].
        pid_in:   (B,), the incoming raw pdgid.
        absorbed: (B,), the absorbed events (no outgoing particle) the flow skipped.
        dp:       the flow's ``DataPrep``.
    """
    out = _F(sols)
    out.edep.copy_(dp.clamp_edep(out.edep, e_in, pid_in))
    e_absorbed = dp.norm_edep_margin(absorbed_deposit(e_in, pid_in), e_in, pid_in).to(out.edep)
    out.edep.copy_(torch.where(absorbed, e_absorbed, out.edep))   # an absorbed event deposits everything
    out.out_pos.copy_(dp.ppa.exit_across_edge(out.out_mom, out.out_pos))   # no exit point across an edge


def fit_counts(counts: torch.Tensor, max_particles: int, rng=None) -> torch.Tensor:
    """Fits each event's per-species counts into ``max_particles`` slots, every species in proportion.

    ```
    n_s = floor(r F_s + u) - floor(r F_{s-1} + u),   F_s = c_1 + ... + c_s,   r = M / C,   u ~ U(0, 1)
    ```

    for the events with ``C = F_S > M = max_particles``; the others keep their counts. ``n_s`` is ``r c_s`` rounded up
    or down, on average ``r c_s`` exactly, and the ``n_s`` sum to M (systematic sampling).

    Args:
        counts:        (B, S), the sampled counts.
        max_particles: the slots per event.
        rng:           keys ``u`` on the event (``legofmt.rng.EventRNG``), or None.

    Returns:
        (B, S), the fitted counts.
    """
    over = counts.sum(-1) > max_particles
    if not over.any():
        return counts
    filled = counts[over].cumsum(-1).double()                                   # F
    ratio  = max_particles / filled[:, -1]                                      # r
    u      = uniform_like(ratio, rng_sub(rng, over), REFILL)
    edges  = torch.floor(filled * ratio.unsqueeze(-1) + u.unsqueeze(-1)).long()
    fitted = counts.clone()
    fitted[over] = edges.diff(dim=-1, prepend=torch.zeros_like(edges[:, :1]))
    return fitted


def slot_species(counts: torch.Tensor, max_particles: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns which slots hold a particle and each slot's species: the slots fill species by species.

    Args:
        counts:        (B, S), the fitted counts.
        max_particles: the slots per event.

    Returns:
        ``(occupied, species)``, both (B, max_particles). Slot j's species, an index into the S species, is the
        number of cumulative counts ``<= j``; on an empty slot it means nothing.
    """
    slots    = torch.arange(max_particles, device=counts.device)
    occupied = slots < counts.sum(-1, keepdim=True)
    bounds   = counts.cumsum(-1)[..., :-1].contiguous()
    return occupied, torch.searchsorted(bounds, slots.expand(len(counts), -1).contiguous(), right=True)


def mult_energy_scale(mult_conf: dict, rc) -> float:
    """Checks a multiplicity config against the flow's, and returns the factor between their energy scalars.

    ```
    scale = log(max_energy / cutoff) / log(mm_max_energy / cutoff)       1 when the two max_energy agree
    ```

    The flow's energy scalar times ``scale`` is the same energy on the multiplicity model's scale. Warns when the two
    ``cutoff_mev`` differ: the factor assumes one cutoff.

    Args:
        mult_conf: the multiplicity checkpoint, ``{"config": ..., "state_dict": ...}``.
        rc:        the flow's resolved config.

    Raises:
        ValueError: the multiplicity model's ``cond_scalars`` are not the first of the flow's, in order, or differ in
            their ``cond_dims``.
    """
    mm = mult_conf["config"]["mm_conf"]
    mm_cond = [n for e in mm.get("cond_scalars") or () for n in ([e] if isinstance(e, str) else e)]   # the names
    if mm_cond and tuple(mm_cond) != tuple(rc.cond_scalars)[:len(mm_cond)]:
        raise ValueError(f"mult cond_scalars {tuple(mm_cond)} is not a prefix of the flow's "
                         f"{tuple(rc.cond_scalars)}; cond carries only the flow's scalars.")
    mm_dims, dims = mm.get("cond_dims") or {}, rc.config["model_conf"].get("cond_dims") or {}
    if any(mm_dims.get(n, 1) != dims.get(n, 1) for n in mm_cond):
        raise ValueError(f"mult cond_dims {mm_dims} != flow {dims}: a cube's count model cannot read a cuboid's Size")
    mm_cut = mult_conf["config"]["dl_conf"]["lds_args"].get("cutoff_mev")
    if mm_cut is not None and mm_cut != rc.cutoff_mev:
        warnings.warn(f"mult cutoff_mev {mm_cut} != flow {rc.cutoff_mev}: "
                      "the two energy scales disagree and mult_e_scale assumes they do not", stacklevel=3)
    mm_max = mm.get("max_energy")
    if not mm_max or mm_max == rc.max_energy:
        return 1.0
    cut = rc.cutoff_mev
    return (torch.log(torch.tensor(rc.max_energy / cut)) / torch.log(torch.tensor(mm_max / cut))).item()


class GenerateOut(torch.nn.Module):
    """The generator: incoming particles in, outgoing particles and E_dep out.

    Args:
        flow_conf_path:       the path of the flow checkpoint.
        mult_conf_path:       the path of the multiplicity checkpoint.
        device:               where both models run.
        couple_in_out_pdgids: keep only the outgoing particles whose species is one of the multiplicity model's
            incoming species ``ptypes_in``; the others come back NaN with pdgid 0 (``odeint_conf.filter_pdgid``).
    """

    flow_cls = LEGOLtng
    cond_pid_is_idx = False   # True: ``cond``'s pdgid column holds vocabulary indices (float32 merges d and t)

    def __init__(self, flow_conf_path: str, mult_conf_path: str, device="cpu", couple_in_out_pdgids=False):
        super().__init__()
        # the flow; it reads species as vocabulary indices from here on
        flow_conf  = torch.load(flow_conf_path, map_location=device, weights_only=False)
        self.model = self.flow_cls(flow_conf).to(device)
        self.model.rc = rc = replace(self.model.rc, pdgid_is_idx=True)
        mc = flow_conf["config"]["model_conf"]
        self.cond_names = tuple(rc.cond_scalars)   # the names of the conditioning values, token by token
        cols            = [n for n in self.cond_names for _ in range(cond_dim(n))]   # each column's name in cond
        self.n_cond     = len(cols)                 # a cuboid's Size has 3
        # a cuboid's Size: the columns of its 3 edges; None for a cube
        self.size_cols  = [i for i, n in enumerate(cols) if n == "Size"] if cond_dim("Size") == 3 else None
        self.n_prefix   = rc.n_prefix
        self.max_seq_l  = mc["model_args"]["max_seq_l"]
        self.pdgids     = mc["pdgids"].to(device)

        # the multiplicity model; its conditioning scalars are the first of the flow's, its energy scalar is rescaled
        mult_conf     = torch.load(mult_conf_path, map_location=device, weights_only=False)
        self.gen_mult = mult_model(mult_conf).to(device).eval()   # in training mode its dropout enters the samples
        mm = mult_conf["config"]["mm_conf"]
        self._compile_mult(mm)
        self.pdgid_in     = mm["ptypes_in"].to(device)
        self.ptypes       = mm["ptypes"].to(device)
        # per species of the flow: its column in the sampled counts, and whether the multiplicity model counts it
        self.ptype_idx, self.ptype_in_mask = vocab_index(self.ptypes, self.pdgids)
        self.n_mult_cond  = self.gen_mult.proj_in_.in_features - 7   # its conditioning values, the flow's first
        self.mult_e_scale = mult_energy_scale(mult_conf, rc)

        set_layout(mc.get("cond_scalars", ("Density",)), mc.get("cond_dims"))   # the flow's again: the mult set its own
        if couple_in_out_pdgids:
            rc.odeint_conf["filter_pdgid"] = self.pdgid_in

        # the flow's DataPrep: the E_dep scales (dp), the energy scalars (pen), the incoming position's ray trace
        # (proj_ray)
        self.dp         = DataPrep(flow_conf)
        self.pen        = self.dp.pen
        self.proj_ray   = self.dp.ppa
        # cuboid_dim is kept apart from proj_ray: for a model trained without the ray trace, callers stub proj_ray
        self.cuboid_dim = self.proj_ray.cuboid_dim

    def __call__(self, cond: torch.Tensor, prepped: bool = False, passthrough: bool = True, rng=None,
                 gt_mult: torch.Tensor | None = None, physical: bool = False):
        """Generates the outgoing particles and E_dep of a batch of incoming particles.

        Args:
            cond:        (B, n_cond + 7), ``[*cond_scalars, mom * E_MeV (3), pos (3), pdgid]``; the momentum must be
                energy-scaled. With ``cond_pid_is_idx`` the pdgid column holds the species' vocabulary index.
            prepped:     ``cond`` is on the model's scales already, (B, n_cond + 8) (``_model_cond``): no ray trace
                and no energy split.
            passthrough: False: no event is sampled as a pass-through. For a caller that sampled the pass-through
                flag itself (``passthrough_prob``) and generates the interacting events.
            rng:         makes every random draw a function of the event's key: independent of the batch, and shared by
                two models run on the same keys (``legofmt.rng.EventRNG``, one unique key per event).
            gt_mult:     (B, S), each event's counts per species of the multiplicity model's ``ptypes``, e.g. the
                data's: the flow generates them, and the multiplicity model is not sampled (``gen_batch``). None: the
                sampled counts.
            physical:    return the events as named quantities in MeV and mm instead of the tokens.

        Returns:
            ``(sols, mask, attn_mask)``: the tokens (B, L, 8) on the model's scales, the species index in the last
            channel (``pdgids_of``: its PDG id);
            the loss mask (B, L), 1 on the generated tokens; the attention mask (B, L), True on the real tokens.
            With ``model_conf.edep_ae`` the E_dep layers [MeV] are left in ``self.edep_layers`` (None without).

            With ``physical``, a dict (``DataPrep.decode``), N the outgoing slots:

            ```
            E_dep          (B,)          MeV, deposited in the volume
            E_dep_layers   (B, n_layers) MeV, only with model_conf.edep_ae
            passthrough    (B,)          the incoming particle crossed without interacting
            E_in           (B,)          MeV;  pdgid_in (B,): its PDG id;  each conditioning value by name, as given
            mask           (B, N)        True on a real outgoing particle
            pdgid          (B, N)        int64 PDG id, 0 on the other slots
            E_kin          (B, N)        MeV, kinetic; NaN on the other slots, like the two below
            direction      (B, N, 3)     the unit momentum direction
            position       (B, N, 3)     mm, the exit point on the surface, the volume centred at 0
            ```

        Raises:
            ValueError: ``rng`` does not hold one key per event, ``gt_mult`` is not (B, S), or ``physical`` without
                ``Size`` among the conditioning values.
        """
        rng       = rng_on(rng, cond)
        raw, cond = cond, self._model_cond(cond, prepped)
        cond_fm, mask, attn_mask = self.gen_batch(cond, passthrough=passthrough, rng=rng, gt_mult=gt_mult)
        e_in, pid_in = self._incoming_energy_pid(cond)

        pt_mask  = mask.sum(-1) == 0                                             # nothing to generate
        pt_mask  = balance_passthrough(self, pt_mask, attn_mask, e_in, pid_in)   # legacy: energy_balance
        absorbed = self.model.rc.exclude_absorbed & ~_M(attn_mask).out_p.any(-1) & ~pt_mask   # no outgoing particle
        sols, mask, attn_mask = self._flow(cond_fm, mask, attn_mask, pt_mask | absorbed, rng)

        finish_flow(sols, e_in, pid_in, absorbed, self.dp)
        close_balance(self, sols, e_in, pid_in)   # legacy: energy_balance, exit_consistency
        self.edep_layers = self._edep_layers(sols, pt_mask, e_in, pid_in, rng)
        if self.size_cols is not None and not prepped:   # a cuboid: back on the caller's axes (_model_cond's order)
            back = raw[:, self.size_cols].argsort(dim=-1, descending=True, stable=True).argsort(dim=-1)
            size, dirs = _F(sols).cond("Size"), sols[:, self.n_prefix:, 1:7]   # its edges, its particles' directions
            size.copy_(permute_axes(size, back))
            dirs.copy_(permute_axes(dirs, back))
        if physical:
            out = self.dp.decode(sols, attn_mask, pid_in, self.pdgids_of(_F(sols).out_pid))
            layers = {} if self.edep_layers is None else {"E_dep_layers": self.edep_layers}
            return {**out, **layers, "passthrough": pt_mask}
        return sols, mask, attn_mask

    def _model_cond(self, cond: torch.Tensor, prepped: bool) -> torch.Tensor:
        """Returns ``cond`` on the model's scales (module docstring); a ``prepped`` one is only copied.

        A cuboid's axes are relabelled first, so that its edges run longest first: the frame ``DataPrep`` stores
        every cuboid in, and a ``prepped`` cond is in already. ``__call__`` relabels the output back.
        """
        if prepped:
            return cond.clone()
        if self.size_cols is not None:
            order = cond[:, self.size_cols].argsort(dim=-1, descending=True, stable=True)
            cond  = cond.clone()
            cond[:, self.size_cols] = permute_axes(cond[:, self.size_cols], order)
            cond[:, self.n_cond:-1] = permute_axes(cond[:, self.n_cond:-1], order)   # the momentum and the position
        scalars, mom, pos, pid = cond.split((self.n_cond, 3, 3, 1), dim=-1)
        pos     = self._on_cube(mom, pos, scalars)
        dir_, e = self.pen.to_scalar(mom)
        return torch.cat((scalars, e, dir_, pos, pid), dim=-1)

    def _edep_layers(self, sols, pt_mask, e_in, pid_in, rng):
        """Returns the E_dep layers [MeV], (B, n_layers); None without an edep_ae.

        The edep_ae samples them from the latents the flow generated (``model._edep_latents``) and the event's total
        E_dep. A pass-through event deposits nothing.
        """
        ae = self.model.edep_ae
        if ae is None:
            return None
        layers, run = sols.new_zeros(sols.shape[0], ae.n_layers), ~pt_mask
        if run.any():
            edep_mev    = self.dp.denorm_edep_margin(_F(sols).edep[run].float(), e_in[run].float(), pid_in[run])
            layers[run] = ae.sample(self.model._edep_latents, edep_mev, rng=rng_sub(rng, run))
        return layers

    # ---- the multiplicity model -------------------------------------------------------------------------------------

    def gen_batch(self, cond: torch.Tensor, passthrough: bool = True, rng=None, gt_mult: torch.Tensor | None = None):
        """Builds the flow's padded ``(cond_fm, mask, attn_mask)`` from the sampled counts, or from a given ``gt_mult``.

        ``gt_mult`` is (B, S), each event's counts per species of the multiplicity model's ``ptypes``. It takes the
        place of the sample, so that the flow is evaluated without the multiplicity model: no event is a
        pass-through then, whatever ``passthrough`` says.

        Raises:
            ValueError: ``gt_mult`` is not (B, S).
        """
        if gt_mult is None:
            pt_mask, counts = self.sample_counts(cond, passthrough, rng=rng)
        else:
            pt_mask, counts = self._given_counts(cond, gt_mult)
        return self.build_batch(cond, pt_mask, counts, rng=rng)

    def sample_counts(self, cond: torch.Tensor, passthrough: bool = True,
                      rng=None) -> tuple[torch.Tensor, torch.Tensor]:
        """Samples the multiplicity model for ``cond``, (B, n_cond + 8), on the model's scales.

        Returns:
            ``(pt_mask, counts)``: (B,), the pass-through flags (all False with ``passthrough=False``); (B, S), the
            counts per species of the multiplicity model's ``ptypes``, as ``MultModel.forward`` returns and
            ``MultModel.log_prob`` scores them.
        """
        mult_in, pdgid_in_idx = self._mult_in(cond)
        if passthrough:
            pt_mask = self.gen_mult.sample_passthrough(mult_in, pdgid_in_idx, rng=rng)
        else:   # the interacting branch: nothing passes through
            pt_mask = torch.zeros(len(cond), dtype=torch.bool, device=cond.device)
        counts = self.gen_mult((mult_in, None, pdgid_in_idx), pt_mask=pt_mask, rng=rng)
        return pt_mask, counts

    def passthrough_prob(self, cond: torch.Tensor, prepped: bool = False) -> torch.Tensor:
        """Returns each event's probability, (B,), that the incoming particle passes through unchanged.

        The pass-through flag is sampled with this probability; it is 0 for a species the pass-through head does not
        cover. ``cond`` and ``prepped`` as for ``__call__``.
        """
        return self.gen_mult.passthrough_prob(*self._mult_in(self._model_cond(cond, prepped)))

    def _mult_in(self, cond: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns the multiplicity model's input for ``cond`` and the incoming species' index into ``ptypes_in``.

        The input, (B, n_mult_cond + 7), is the multiplicity model's conditioning scalars and the incoming token without
        its pdgid; the energy scalar is rescaled to the multiplicity model's ``max_energy`` (``mult_e_scale``).

        Raises:
            ValueError: an incoming species the multiplicity model was not trained on.
        """
        scalars, e, dirs, pid = cond.split((self.n_cond, 1, 6, 1), dim=-1)
        pid = pid[:, 0].long()
        pdgid_in_idx = self._mult_species(self.pdgids_of(pid) if self.cond_pid_is_idx else pid)
        if self.mult_e_scale != 1.0:
            e = (e * self.mult_e_scale).clamp(0.0, 1.0)
        return torch.cat((scalars[:, :self.n_mult_cond], e, dirs), dim=-1), pdgid_in_idx

    # ---- the flow's tokens ------------------------------------------------------------------------------------------

    def build_batch(self, cond: torch.Tensor, pt_mask: torch.Tensor, counts: torch.Tensor, rng=None):
        """Builds the flow's padded tokens for the sampled counts (module docstring: slots, tokens).

        ``mask`` is 1 on the generated tokens (E_dep and the occupied slots); ``attn_mask`` is True on the prefix, the
        incoming token and the occupied slots. A pass-through event generates nothing and deposits nothing, and its
        slots hold the outgoing energy 0, which stands for the full incoming energy.

        Args:
            cond:    (B, n_cond + 8), ``cond`` on the model's scales.
            pt_mask: (B,), the pass-through events.
            counts:  (B, S), the counts per species of the multiplicity model's ``ptypes`` (``sample_counts``).
            rng:     keys ``fit_counts``' refill on the event (``legofmt.rng.EventRNG``), or None.

        Returns:
            ``(cond_fm, mask, attn_mask)``: the tokens (B, max_seq_l, 8) and the two masks (B, max_seq_l).
        """
        n_slots = self.max_seq_l - (self.n_prefix + 1)
        counts  = fit_counts(counts[:, self.ptype_idx] * self.ptype_in_mask, n_slots, rng)   # per species of the flow
        occupied, species = slot_species(counts, n_slots)

        tok = _F(self._tokens(cond, n_slots))   # [prefix, incoming, a copy of the incoming token per slot]
        tok.out_pid.copy_(occupied * (species + 1))                        # 0: an empty slot
        attn_mask = F.pad(occupied, (self.n_prefix + 1, 0), value=True)   # the prefix, the incoming, occupied slots
        mask      = loss_mask(attn_mask, self.n_prefix)                    # E_dep and the occupied slots

        tok.edep.masked_fill_(pt_mask, 0.0)                      # a pass-through event deposits nothing,
        tok.out_energy.masked_fill_(pt_mask.unsqueeze(1), 0.0)   # its slots hold the full incoming energy (0),
        mask.masked_fill_(pt_mask.unsqueeze(1), 0)               # and nothing is generated
        return tok.full, mask, attn_mask

    # ---- Geant4-shaped arguments ------------------------------------------------------------------------------------

    def gen_model_w_g4_args(self, n, pos, mom, energy, density, size, pdgids, Z=None, A=None, passthrough=True,
                            rng=None, gt_mult=None, physical=False, **scalars):
        """Generates events from Geant4-shaped arguments.

        Each argument has 1 or B rows. Row b is generated ``n`` times: ``B * n`` events, ordered by row
        (``repeat_interleave``).

        Args:
            n:           the events per row.
            pos:         (1 or B, 3), the incoming position.
            mom:         (1 or B, 3), the incoming direction; its length is ignored.
            energy:      (1 or B,), the incoming energy [MeV].
            density:     (1 or B,), the conditioning scalar ``Density``.
            size:        (1 or B,), the conditioning scalar ``Size``, a cube's edge; (1 or B, 3) a cuboid's edges.
                A cuboid model takes a cube's edge as three equal ones; a cube model takes three edges only when
                they are equal.
            pdgids:      (1 or B,), the incoming species; vocabulary indices with ``cond_pid_is_idx``.
            Z, A:        (1 or B,), the conditioning scalars ``Z`` and ``A``; None unless the checkpoint's
                ``cond_scalars`` name them.
            passthrough: as in ``__call__``.
            rng:         as in ``__call__``, with ``B * n`` keys in the events' order.
            gt_mult:     as in ``__call__``, with ``B * n`` rows in the events' order.
            physical:    as in ``__call__``: the dict of named quantities in MeV and mm, in place of the one below.
            scalars:     (1 or B,) each, any other conditioning scalar by name, e.g. the material descriptors
                ``ZoverA``, ``X0``, ``LambdaI``, ``wH`` of pyg4lego's NIST materials.

        Returns:
            ``{per_event, per_particle, per_voxel}`` on the model's scales:

            ```
            per_event      E_dep, and each conditioning scalar by its name, (B * n,) each
            per_particle   Incoming (B * n, 1, 8) and Outgoing (B * n, n_slots, 8), the tokens
            per_voxel      E_dep, empty: (B * n, 0, 4)
            per_slab       E_dep (B * n, n_layers), the E_dep layers (only with model_conf.edep_ae)
            ```

            ``per_event["E_dep"]`` is the normalised token, not MeV, and always on the ``norm_edep_layer`` scale,
            which callers decode with ``edep_log_min`` (a ``model_conf.edep_margin`` token is re-encoded on it here);
            the E_dep layers are on the same scale. The outgoing energy decodes to MeV with ``dp.denorm_out_energy``
            and the event's incoming energy and pdgid.
        """
        cond = self._g4_cond(n, pos, mom, energy, density, size, pdgids, Z, A, scalars)
        if physical:
            return self(cond, passthrough=passthrough, rng=rng, gt_mult=gt_mult, physical=True)
        sols, _, _ = self(cond, passthrough=passthrough, rng=rng, gt_mult=gt_mult)
        s = _F(sols)
        e_in = self.dp.pen.from_scalar(s.in_mom, s.in_energy).norm(dim=-1)
        out = {
            "per_event": {"E_dep": self.dp.edep_margin_to_layer(s.edep, e_in, self.pdgids_of(s.in_pid)),
                          **{k: s.cond(k) for k in self.cond_names}},
            "per_particle": {"Incoming": s.in_p, "Outgoing": s.out_p},
            "per_voxel": {"E_dep": sols.new_empty(sols.shape[0], 0, 4)},
        }
        if self.edep_layers is not None:  # the slab geometry's own group, on the layer scale like E_dep
            out["per_slab"] = {"E_dep": self.dp.norm_edep_layer(self.edep_layers)}
        return out

    def passthrough_prob_w_g4_args(self, n, pos, mom, energy, density, size, pdgids, Z=None, A=None, **scalars):
        """Returns ``passthrough_prob`` for the arguments of ``gen_model_w_g4_args``."""
        return self.passthrough_prob(self._g4_cond(n, pos, mom, energy, density, size, pdgids, Z, A, scalars))

    # ---- plumbing ---------------------------------------------------------------------------------------------------

    def _compile_mult(self, mm: dict) -> None:
        """Compiles the multiplicity model's trunk when ``mm_conf.fwd_compile`` asks for it.

        With ``dynamic=True``: the autoregressive decode grows its KV cache at every slot, so a static graph recompiles
        per slot until the recompile limit sends it to eager (115 ms per 8192 events, against 68 ms for the dynamic
        graph); the count flow's batches change their size.
        """
        if mm.get("fwd_compile", False) and not is_compiled(self.gen_mult.model):
            dynamic_shape_attention()
            self.gen_mult.model = torch.compile(self.gen_mult.model, dynamic=True)

    def _incoming_energy_pid(self, cond: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns the incoming particle's energy [MeV] and pdgid, (B,) each, from ``cond`` on the model's scales."""
        _, e, dir_, _, pid = cond.split((self.n_cond, 1, 3, 3, 1), dim=-1)
        pid = pid[:, 0].long()
        return self.pen.from_scalar(dir_, e).norm(dim=-1), (self.pdgids_of(pid) if self.cond_pid_is_idx else pid)

    def _on_cube(self, mom: torch.Tensor, pos: torch.Tensor, scalars: torch.Tensor) -> torch.Tensor:
        """Returns the incoming position ray-traced onto the cuboid along ``mom``, as the direction of x / d.

        ``d``: ``cuboid_dim``'s edge ratios, or those of each event's own cuboid, its Size among the ``scalars``
        (B, n_cond).
        """
        cc = torch.cat((mom, pos), dim=-1)
        if self.size_cols is None:
            return F.normalize(self.proj_ray(cc)[..., 3:] / self.cuboid_dim.to(pos), dim=-1)
        cuboid = CubeTrace(scalars[:, self.size_cols])
        return F.normalize(cuboid(cc)[..., 3:] / cuboid.cuboid_dim, dim=-1)

    def _mult_species(self, pdgid_in: torch.Tensor) -> torch.Tensor:
        """Returns the incoming species' index into the multiplicity model's ``ptypes_in``.

        Raises:
            ValueError: a species that is not in ``ptypes_in``.
        """
        pdgid_in_idx, known = vocab_index(self.pdgid_in, pdgid_in)
        if not known.all():
            raise ValueError(f"incoming pdgid(s) not in the mult model's ptypes_in={self.pdgid_in.tolist()}")
        return pdgid_in_idx

    def _given_counts(self, cond: torch.Tensor, gt_mult: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns ``(pt_mask, counts)`` as ``sample_counts`` does, for the given counts: no pass-through event.

        Raises:
            ValueError: ``gt_mult`` is not (B, S), a row per event and a column per species of ``ptypes``.
        """
        if gt_mult.shape != (len(cond), len(self.ptypes)):
            raise ValueError(f"gt_mult needs a row per event and a column per species of ptypes="
                             f"{self.ptypes.tolist()}: {(len(cond), len(self.ptypes))}, got {tuple(gt_mult.shape)}")
        return torch.zeros(len(cond), dtype=torch.bool, device=cond.device), gt_mult.to(cond.device).long()

    def _flow(self, cond_fm, mask, attn_mask, skip, rng):
        """Runs the flow on the events that need it; an event in ``skip`` (B,) keeps its tokens as built.

        The events skipped are the pass-through events, and with ``model_conf.exclude_absorbed`` the absorbed ones.

        Returns:
            ``(sols, mask, attn_mask)``, as ``LEGOLtng.forward`` returns them.
        """
        if skip.all():
            return cond_fm.clone(), mask, attn_mask
        if not skip.any():
            return self.model((cond_fm, mask, attn_mask), rng=rng)
        keep = ~skip
        sub, _, _ = self.model((cond_fm[keep], mask[keep], attn_mask[keep]), rng=rng_sub(rng, keep))
        sols = cond_fm.clone()
        sols[keep] = sub.to(sols.dtype)
        return sols, mask, attn_mask

    def pdgids_of(self, idx: torch.Tensor) -> torch.Tensor:
        """Returns the PDG ids (int64, exact: nuclei too) of the species indices ``idx``, 0 for none."""
        return F.pad(self.pdgids, (1, 0))[idx.long()]

    def _tokens(self, cond: torch.Tensor, n_slots: int) -> torch.Tensor:
        """Returns the tokens before the slots get their species, (B, n_prefix + 1 + n_slots, 8).

        The prefix: the (1, 1, 1) filler in the directions of every prefix token, then each conditioning value in its
        token's channel (``struct.cond_positions``: channel 0, a token that holds several from there on), the E_dep
        token's channel 0 still 0. Then the incoming token, its pdgid a vocabulary index, and a copy of it in every
        slot.
        """
        scalars, incoming = cond[:, :self.n_cond], cond[:, self.n_cond:].clone()
        if not self.cond_pid_is_idx:
            idx, known = vocab_index(self.pdgids, incoming[:, -1].long())   # a nucleus rounded to float32 is unknown
            if not known.all():
                raise ValueError(f"incoming pdgid(s) not in the flow's pdgids={self.pdgids.tolist()}; a nucleus "
                                 "needs cond_pid_is_idx (float32 merges d and t)")
            incoming[:, -1] = idx + 1
        tok = F.pad(incoming.unsqueeze(1).expand(-1, 1 + n_slots, -1), (0, 0, self.n_prefix, 0))
        _F(tok).non_p[..., 1:-1] = 1
        slots, chans = cond_positions()
        tok[:, slots, chans] = scalars
        return tok

    def _g4_cond(self, n, pos, mom, energy, density, size, pdgids, Z, A, extra):
        """Builds ``cond``, (B * n, n_cond + 7), from Geant4-shaped arguments of 1 or B rows, each row ``n`` times.

        ``extra``: any other conditioning scalars, by name (``gen_model_w_g4_args``' ``scalars``).
        """
        device = next(self.model.parameters()).device
        pos, mom, energy, density, size, pdgids, Z, A = (
            None if t is None else t.to(device) for t in (pos, mom, energy, density, size, pdgids, Z, A))
        scalars = {"Density": density, "Z": Z, "A": A, "Size": size, **{k: v.to(device) for k, v in extra.items()}}
        scalars = self.dp.sized(scalars)   # Size as the model holds it: a cube's edge or a cuboid's three
        B = self._g4_batch_size(pos, mom, energy, pdgids, size, scalars)

        col = lambda x, w=1: x.reshape(-1, w).expand(B, w).repeat_interleave(n, dim=0)
        mom = F.normalize(mom, dim=-1).reshape(-1, 3).expand(B, 3) * energy.reshape(-1, 1).expand(B, 1)
        cc  = torch.cat((mom, pos.reshape(-1, 3).expand(B, 3)), dim=-1).repeat_interleave(n, dim=0)
        return torch.cat((torch.cat([col(scalars[k], cond_dim(k)) for k in self.cond_names], dim=-1), cc,
                          col(pdgids).to(cc.dtype)),
                         dim=-1)

    def _g4_batch_size(self, pos, mom, energy, pdgids, size, scalars) -> int:
        """Returns the batch size B the Geant4-shaped arguments broadcast to.

        Raises:
            ValueError: a conditioning scalar is missing, an argument has neither 1 nor B rows, or ``size`` has several
                rows while ``Size`` is not a conditioning scalar.
        """
        missing = [k for k in self.cond_names if scalars.get(k) is None]
        if missing:
            raise ValueError(f"gen_model_w_g4_args missing conditioning arrays for {missing}")
        if "Size" not in self.cond_names and size.shape[0] != 1:
            raise ValueError("Multiple sizes not yet supported (size is not a conditioning variable).")
        shapes = {"pos": pos.reshape(-1, 3).shape[0], "mom": mom.reshape(-1, 3).shape[0], "energy": energy.shape[0],
                  "pdgids": pdgids.shape[0],
                  **{k: scalars[k].reshape(-1, cond_dim(k)).shape[0] for k in self.cond_names}}
        B = max(shapes.values())
        wrong = {k: v for k, v in shapes.items() if v not in (1, B)}
        if wrong:
            raise ValueError(f"Each argument must have either size 1 or batch size {B}; got {wrong}")
        return B


class GenerateIn(GenerateOut):
    """The reverse direction: the incoming particle from the outgoing set (legacy, needs ``train_inverse``)."""
    __call__ = generate_in
