"""``GenerateOut``: a multiplicity checkpoint and a flow checkpoint put together into a generator.

``GenerateOut.__call__`` is the list of these steps, and its methods follow in their order:

```
_to_flow_scales       the incoming particles on the flow's scales: the energy split off the momentum, the position
                      moved on to where the straight line leaves the cuboid; a cuboid's axes relabelled, its longest
                      edge first
gen_batch
  sample_counts       the multiplicity model samples whether the particle passes through, and the counts per species
  build_batch         the flow's tokens [prefix, incoming, slot_1 .. slot_n]: a slot per particle, species by species
_run_flow             the flow generates the outgoing particles and E_dep; a pass-through event, and with
                      ``exclude_absorbed`` an absorbed one, keeps its tokens
finish_flow           E_dep held at its cap, an absorbed event's deposit, exit points on the face they leave through
_sample_edep_layers   with ``model_conf.edep_ae``: the deposit per layer [MeV], left in ``edep_layers``
_restore_axes         a cuboid back on the caller's axes
_to_physical          with ``physical=True``: the events as named quantities in MeV and mm (``DataPrep.decode``)
```

Without ``physical`` the output stays on the flow's scales, its species as indices (``pdgids_of``: the PDG ids).
``gen_model_w_g4_args`` takes Geant4-shaped arguments.

Legacy (``legacy/generate.py``): the energy balance and the exit consistency of ``odeint_conf``, and
``GenerateIn``, the reverse direction.
"""

from dataclasses import replace

import torch
import torch.nn.functional as F
from torch import Tensor

from legofmt.cfm.flow import Flow
from legofmt.cfm.project_model import compiled, is_compiled
from legofmt.config_checks import check_mult_fits_flow
from legofmt.data.scales import EnergyScales
from legofmt.data.struct import (_F, _M, cond_columns, cond_dim, loss_mask, n_cond, prefix_tokens, size_is_cuboid,
                                 species_values, vocab_index)
from legofmt.data.write.norm import DataPrep
from legofmt.geometry.geom_trafos import longest_first, permute_axes
from legofmt.geometry.raytracing_proj import CubeTrace, moved_to_exit_face
from legofmt.legacy.generate import add_absorbed, apply_corrections, generate_in
from legofmt.multiplicity.count_flow import build_mult_model
from legofmt.rng import REFILL, rng_on, rng_sub, uniform_like


def fit_counts(counts: Tensor, max_particles: int, rng=None) -> Tensor:
    """Fits each event's per-species counts into ``max_particles`` slots, every species in proportion.

    ```
    running_s = count_1 + ... + count_s                  up to the last species: the event's total
    edge_s    = floor(shrink running_s + u)              shrink = max_particles / total,   u ~ U(0, 1)
    fitted_s  = edge_s - edge_{s-1}
    ```

    for the events with a total above ``max_particles``; the others keep their counts. ``fitted_s`` is ``shrink
    count_s`` rounded up or down, exact on average, and the species sum to ``max_particles`` (systematic sampling).

    Used for generating an event even when it has more particles than the flow can take (``GenerateOut.build_batch``).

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
    running = counts[over].cumsum(-1).double()
    shrink  = max_particles / running[:, -1]
    u       = uniform_like(shrink, rng_sub(rng, over), REFILL)
    edges   = torch.floor(shrink.unsqueeze(-1) * running + u.unsqueeze(-1)).long()

    fitted       = counts.clone()
    fitted[over] = edges.diff(dim=-1, prepend=torch.zeros_like(edges[:, :1]))
    return fitted


def slot_species(counts: Tensor, max_particles: int) -> tuple[Tensor, Tensor]:
    """Returns which slots hold a particle and each slot's species: the slots fill species by species.

    Used for turning the sampled counts into particles for the flow to generate (``GenerateOut.build_batch``).

    Args:
        counts:        (B, S), the fitted counts.
        max_particles: the slots per event.

    Returns:
        ``(occupied, species)``, both (B, max_particles): whether a slot holds a particle, and the index of its species.
        Counts (2, 0, 1) in 4 slots: occupied T T T F, species 0 0 2 and, on the empty slot, an index without meaning.
    """
    slots    = torch.arange(max_particles, device=counts.device)
    occupied = slots < counts.sum(-1, keepdim=True)
    starts   = counts.cumsum(-1)[..., :-1].contiguous()   # the first slot of every species after the first
    species  = torch.searchsorted(starts, slots.expand(len(counts), -1).contiguous(), right=True)   # the starts <= slot
    return occupied, species


# an absorbed e+ annihilates at rest, and its two photons' 2 m_e [MeV] are deposited too
_REST_DEPOSIT_MEV = {-11: 1.022}


def absorbed_deposit(e_in: Tensor, pid_in: Tensor) -> Tensor:
    """Returns the E_dep [MeV] of absorbed events (no outgoing particle): ``E_in``, plus 2 m_e for an e+.

    ``e_in`` [MeV] and ``pid_in`` (PDG ids) are (B,).

    Used for generating absorbed events without the flow, as their deposit is known (``finish_flow``).
    """
    rest, _ = species_values(_REST_DEPOSIT_MEV, pid_in, e_in)
    return e_in + rest


def finish_flow(sols: Tensor, e_in: Tensor, pid_in: Tensor, absorbed: Tensor, scales: EnergyScales) -> None:
    """Corrects the generated tokens in place: E_dep above its cap, absorbed events, exit points on the wrong face.

    The E_dep token is held at its cap (``EnergyScales.clamp_edep``), an absorbed event deposits all of its incoming
    energy (``absorbed_deposit``), and an exit point just across an edge moves onto the face its momentum leaves
    through (``moved_to_exit_face``).

    Used for keeping generated events physically possible (``GenerateOut.__call__``, ``TestSetMetrics.score``).

    Args:
        sols:     (B, L, 8), the generated tokens on the flow's scales.
        e_in:     (B,), the incoming energy [MeV].
        pid_in:   (B,), the incoming PDG id.
        absorbed: (B,), the absorbed events (no outgoing particle); none without ``exclude_absorbed``.
        scales:   the flow's.
    """
    tokens        = _F(sols)
    edep          = scales.clamp_edep(tokens.edep, e_in, pid_in)
    absorbed_edep = scales.norm_edep_margin(absorbed_deposit(e_in, pid_in), e_in, pid_in).to(edep)
    tokens.edep.copy_(torch.where(absorbed, absorbed_edep, edep))
    tokens.out_pos.copy_(moved_to_exit_face(tokens.out_mom, tokens.out_pos))


def mult_energy_scale(mult, flow) -> float:
    """Returns the factor from the flow's energy scalar to the multiplicity model's.

    ```
    scale = log(max_energy / cutoff) / log(mm_max_energy / cutoff)       1 when the two max_energy agree
    ```

    ``mult`` and ``flow`` are the two resolved configs. The flow's cutoff stands for both: ``check_mult_fits_flow``
    warns if they differ.

    Used for combining two models that were trained on different energy scales (``GenerateOut``).
    """
    mult_max = mult.mm_conf.get("max_energy")
    if not mult_max or mult_max == flow.max_energy:
        return 1.0
    flow_range = torch.log(torch.tensor(flow.max_energy / flow.cutoff_mev))
    mult_range = torch.log(torch.tensor(mult_max / flow.cutoff_mev))
    return (flow_range / mult_range).item()


def broadcast_rows(given: dict[str, Tensor], like: Tensor) -> dict[str, Tensor]:
    """Repeats the tensors of ``given`` that have a single row, so that all have B.

    In the dtype of ``like`` and on its device.

    Used for letting a caller give one value for all incoming particles, e.g. the density (``GenerateOut._g4_cond``).

    Raises:
        ValueError: a tensor has neither 1 nor B rows.
    """
    B     = max(map(len, given.values()))
    wrong = {k: len(x) for k, x in given.items() if len(x) not in (1, B)}
    if wrong:
        raise ValueError(f"Each argument must have either size 1 or batch size {B}; got {wrong}")
    return {k: x.to(like).expand(B, -1) for k, x in given.items()}


class GenerateOut(torch.nn.Module):
    """The generator: incoming particles in, outgoing particles and E_dep out.

    A wrapper around the two models: the multiplicity model samples which particles leave, the flow everything else.

    Args:
        flow_conf_path:       the path of the flow checkpoint.
        mult_conf_path:       the path of the multiplicity checkpoint.
        device:               where both models run.
        couple_in_out_pdgids: keep only the outgoing particles whose species is one of the multiplicity model's
            incoming species ``ptypes_in``; the others come back NaN with pdgid 0 (``odeint_conf.filter_pdgid``).
    """

    flow_cls        = Flow    # what the flow checkpoint is loaded into; a subclass may name another
    # True: ``cond``'s pdgid column holds species indices, as float32 rounds the PDG ids of nuclei: the deuteron's and
    # the triton's become the same number
    cond_pid_is_idx = False

    def __init__(self, flow_conf_path: str, mult_conf_path: str, device="cpu", couple_in_out_pdgids=False):
        super().__init__()
        flow_conf = torch.load(flow_conf_path, map_location=device, weights_only=False)
        mult_conf = torch.load(mult_conf_path, map_location=device, weights_only=False)

        # the two models; the flow's tokens hold species indices from here on
        self.model    = self.flow_cls(flow_conf).to(device)
        self.model.rc = rc = replace(self.model.rc, pdgid_is_idx=True)
        self.gen_mult = build_mult_model(mult_conf).to(device).eval()
        self._compile_mult()
        check_mult_fits_flow(self.gen_mult.rc, rc)

        # the species: the flow's vocabulary; the outgoing and the incoming ones of the multiplicity model
        self.pdgids   = self.model.pdgids_template
        self.ptypes   = self.gen_mult.ptypes
        self.pdgid_in = self.gen_mult.ptypes_in   # lego_eval reads them under this name
        # per species of the flow: its column in the sampled counts, and whether the multiplicity model counts it
        self.ptype_idx, self.ptype_in_mask = vocab_index(self.ptypes, self.pdgids)
        if couple_in_out_pdgids:
            rc.odeint_conf["filter_pdgid"] = self.pdgid_in

        # the flow's tokens. Their layout is global (struct.set_layout): the multiplicity model set its own, and
        # DataPrep sets the flow's again
        self.dp         = DataPrep(flow_conf)
        self.pen        = self.dp.pen                # the scale of the incoming energy
        self.proj_ray   = self.dp.cube_trace
        self.cuboid_dim = self.proj_ray.cuboid_dim   # kept here too: callers put a stub without it in proj_ray's place
        self.max_seq_l  = rc.max_seq_l
        self.n_prefix   = rc.n_prefix

        # the conditioning values; the multiplicity model reads the first n_mult_cond, and the energy on its own scale
        self.cond_names   = rc.cond_scalars            # their names, token by token
        self.n_cond       = n_cond()
        self.size_cols    = cond_columns("Size") if size_is_cuboid() else None   # a cuboid's edges; None: a cube
        self.n_mult_cond  = self.gen_mult.rc.n_cond
        self.mult_e_scale = mult_energy_scale(self.gen_mult.rc, rc)

    def __call__(self, cond: Tensor, prepped: bool = False, passthrough: bool = True, rng=None,
                 gt_mult: Tensor | None = None, physical: bool = False):
        """Generates the outgoing particles and E_dep of a batch of incoming particles.

        Used for simulating a particle in a cuboid of material without Geant4 (``gen_model_w_g4_args``, ``lego-macro``).

        Args:
            cond:        (B, n_cond + 7), ``[*cond_scalars, mom * E_MeV (3), pos (3), pdgid]`` per incoming particle, a
                name with several values (a cuboid's Size: its 3 edges) in as many columns. The momentum's length is
                the energy, clamped to ``cutoff_mev`` .. ``max_energy``. ``pos`` is the point of entry [mm], the cuboid
                centred at 0; only its direction is read. With ``cond_pid_is_idx`` the pdgid column holds the species
                index.
            prepped:     ``cond`` is on the flow's scales already, (B, n_cond + 8): ``[*cond_scalars, e, dir (3),
                pos (3), pdgid]``, after the scalars the incoming token (``_to_flow_scales``).
            passthrough: False: no event is sampled as a pass-through. For a caller that sampled the pass-through
                flag itself (``passthrough_prob``) and generates the interacting events.
            rng:         makes every random draw a function of the event's key: independent of the batch, and shared by
                two models run on the same keys (``legofmt.rng.EventRNG``, one unique key per event).
            gt_mult:     (B, S), each event's counts per species of the multiplicity model's ``ptypes``, e.g. the
                data's. They replace the sampled ones: the flow is evaluated without the multiplicity model, and no
                event is a pass-through, whatever ``passthrough`` says.
            physical:    return the events as named quantities in MeV and mm instead of the tokens.

        Returns:
            ``(sols, mask, attn_mask)``:

            ```
            sols           (B, L, 8)     the tokens on the flow's scales, the species index in the last channel
                                         (pdgids_of: its PDG id). An empty slot has the index 0; its other values mean
                                         nothing: NaN, or numbers in an event that skipped the flow (_run_flow)
            mask           (B, L)        the loss mask, 1 on the generated tokens
            attn_mask      (B, L)        the attention mask, True on the real tokens
            ```

            With ``model_conf.edep_ae`` the E_dep layers [MeV] are left in ``self.edep_layers`` (None without).

            With ``physical``, a dict (``DataPrep.decode``), N the outgoing slots:

            ```
            E_dep          (B,)          MeV, deposited in the volume
            E_dep_layers   (B, n_layers) MeV, only with model_conf.edep_ae
            passthrough    (B,)          the incoming particle crossed without interacting
            E_in           (B,)          MeV, the incoming energy
            pdgid_in       (B,)          the incoming PDG id
            <name>         (B,)          each conditioning value under its name, as given; a cuboid's Size: (B, 3)
            mask           (B, N)        True on a real outgoing particle
            pdgid          (B, N)        int64 PDG id, 0 on the other slots
            E_kin          (B, N)        MeV, kinetic; NaN on the other slots, like the two below
            direction      (B, N, 3)     the unit momentum direction
            position       (B, N, 3)     mm, the exit point on the surface, the volume centred at 0
            ```

        Raises:
            ValueError: ``rng`` does not hold one key per event, ``gt_mult`` is not (B, S), one of the two models does
                not know an incoming species, or ``physical`` without ``Size`` among the conditioning values.
        """
        rng = rng_on(rng, cond)
        flow_cond = self._to_flow_scales(cond, prepped)
        tokens, mask, attn_mask = self.gen_batch(flow_cond, passthrough, rng, gt_mult)
        e_in   = self.dp.in_energy_mev(_F(tokens))
        pid_in = self.pdgids_of(_F(tokens).in_pid)

        pt_mask     = mask.sum(-1) == 0   # build_batch leaves a pass-through event nothing to generate
        pt_mask     = add_absorbed(self, pt_mask, attn_mask, e_in, pid_in)   # legacy: energy_balance
        no_outgoing = ~_M(attn_mask).out_p.any(-1)
        absorbed    = self.model.rc.exclude_absorbed & no_outgoing & ~pt_mask
        sols        = self._run_flow(tokens, mask, attn_mask, skip=pt_mask | absorbed, rng=rng)

        finish_flow(sols, e_in, pid_in, absorbed, self.dp)
        apply_corrections(self, sols, e_in, pid_in)   # legacy: energy_balance, exit_consistency
        self.edep_layers = self._sample_edep_layers(sols, pt_mask, e_in, pid_in, rng)
        if not prepped:
            self._restore_axes(sols, cond)
        return self._to_physical(sols, attn_mask, pid_in, pt_mask) if physical else (sols, mask, attn_mask)

    # ---- the steps ---------------------------------------------------------------------------------------------------

    def _to_flow_scales(self, cond: Tensor, prepped: bool) -> Tensor:
        """Converts ``cond`` to the flow's scales: (B, n_cond + 8), ``[*cond_scalars, e, dir (3), pos (3), pdgid]``.

        The momentum [MeV] becomes the energy scalar and a direction, the position [mm] the direction of the point where
        the particle's straight line leaves the cuboid (``_line_exit``). Before that a cuboid's axes are relabelled, its
        longest edge first (``_longest_edge_first``). A ``prepped`` cond is on these scales already and returned as is.

        Shared by ``__call__`` and ``passthrough_prob``.
        """
        if prepped:
            return cond
        if self.size_cols is not None:
            cond = self._longest_edge_first(cond)
        scalars, mom, pos, pid = cond.split((self.n_cond, 3, 3, 1), dim=-1)
        mom_dir, energy = self.pen.to_scalar(mom)   # |mom| is the energy [MeV]
        pos_dir         = self._line_exit(mom, pos, scalars)
        return torch.cat((scalars, energy, mom_dir, pos_dir, pid), dim=-1)

    def gen_batch(self, flow_cond: Tensor, passthrough: bool = True, rng=None,
                  gt_mult: Tensor | None = None) -> tuple[Tensor, Tensor, Tensor]:
        """Samples the counts (or takes ``gt_mult``) and builds the flow's padded ``(tokens, mask, attn_mask)``.

        ``flow_cond`` is ``cond`` on the flow's scales (``_to_flow_scales``); the other arguments are ``__call__``'s.

        Used for deciding which particles leave the cuboid, as the flow cannot do that itself (``__call__``).

        Raises:
            ValueError: ``gt_mult`` is not (B, S).
        """
        want = (len(flow_cond), len(self.ptypes))
        if gt_mult is not None and gt_mult.shape != want:
            raise ValueError(f"gt_mult needs a row per event and a column per species of ptypes="
                             f"{self.ptypes.tolist()}: {want}, got {tuple(gt_mult.shape)}")
        if gt_mult is None:
            pt_mask, counts = self.sample_counts(flow_cond, passthrough, rng=rng)
        else:
            pt_mask = flow_cond.new_zeros(len(flow_cond), dtype=torch.bool)
            counts  = gt_mult.to(flow_cond.device).long()
        return self.build_batch(flow_cond, pt_mask, counts, rng=rng)

    def sample_counts(self, flow_cond: Tensor, passthrough: bool = True, rng=None) -> tuple[Tensor, Tensor]:
        """Samples the pass-through flags and the counts per species for ``flow_cond`` (B, n_cond + 8).

        A wrapper around the multiplicity model (``gen_mult``), which has an input and an energy scale of its own:
        converts ``flow_cond`` to them (``_to_mult_input``).

        Used for letting the multiplicity model choose the particles that the flow then generates (``gen_batch``).

        Returns:
            ``(pt_mask, counts)``: (B,), the pass-through flags (all False with ``passthrough=False``); (B, S), the
            counts per species of the multiplicity model's ``ptypes``, as ``MultModelBase.forward`` returns and
            ``MultModelBase.log_prob`` scores them.
        """
        mult_in, pdgid_in_idx = self._to_mult_input(flow_cond)
        if passthrough:
            pt_mask = self.gen_mult.sample_passthrough(mult_in, pdgid_in_idx, rng=rng)
        else:
            pt_mask = flow_cond.new_zeros(len(flow_cond), dtype=torch.bool)
        counts = self.gen_mult(mult_in, pdgid_in_idx, pt_mask=pt_mask, rng=rng)
        return pt_mask, counts

    def build_batch(self, flow_cond: Tensor, pt_mask: Tensor, counts: Tensor,
                    rng=None) -> tuple[Tensor, Tensor, Tensor]:
        """Builds the flow's padded tokens ``[prefix, incoming, slot_1 .. slot_n]`` for the counts per species.

        Each slot starts as a copy of the incoming token with its own species, 0 when it is empty; counts that do not
        fit the slots are scaled down (``fit_counts``). ``mask`` is 1 on the generated tokens (E_dep and the occupied
        slots); ``attn_mask`` is True on the prefix, the incoming token and the occupied slots. A pass-through event
        generates nothing and deposits nothing, and its slots hold the outgoing energy 0, which stands for the full
        incoming energy.

        Used for telling the flow which particles to generate, and under which conditions (``gen_batch``).

        Args:
            flow_cond: (B, n_cond + 8), ``cond`` on the flow's scales.
            pt_mask:   (B,), the pass-through events.
            counts:    (B, S), the counts per species of the multiplicity model's ``ptypes`` (``sample_counts``).
            rng:       keys the random number of ``fit_counts`` on the event (``legofmt.rng.EventRNG``), or None.

        Returns:
            ``(tokens, mask, attn_mask)``: (B, max_seq_l, 8), and the two masks (B, max_seq_l).
        """
        n_given     = self.n_prefix + 1                                # the prefix and the incoming token
        n_slots     = self.max_seq_l - n_given
        flow_counts = counts[:, self.ptype_idx] * self.ptype_in_mask   # per species of the flow; 0 if not in ptypes
        occupied, species = slot_species(fit_counts(flow_counts, n_slots, rng), n_slots)

        tokens    = self._initial_tokens(flow_cond, n_slots)
        attn_mask = F.pad(occupied, (n_given, 0), value=True)
        mask      = loss_mask(attn_mask, self.n_prefix)
        _F(tokens).out_pid.copy_(torch.where(occupied, species + 1, 0))

        passed = pt_mask.unsqueeze(1)
        _F(tokens).out_energy.masked_fill_(passed, 0.0)                # 0 on its scale: all of the incoming energy
        mask.masked_fill_(passed, 0)                                   # nothing to generate
        return tokens, mask, attn_mask

    def _run_flow(self, tokens: Tensor, mask: Tensor, attn_mask: Tensor, skip: Tensor, rng) -> Tensor:
        """Runs the flow on the events that have something to generate: a wrapper around ``self.model``.

        An event in ``skip`` (B,) keeps its tokens as built: a pass-through event, and with
        ``model_conf.exclude_absorbed`` an absorbed one.

        Part of ``__call__``.
        """
        run = ~skip
        if not run.any():   # or no event at all
            return tokens.clone()
        if run.all():
            sols, _, _ = self.model((tokens, mask, attn_mask), rng=rng)
            return sols
        generated, _, _ = self.model((tokens[run], mask[run], attn_mask[run]), rng=rng_sub(rng, run))
        sols            = tokens.clone()
        sols[run]       = generated.to(sols.dtype)
        return sols

    def _sample_edep_layers(self, sols: Tensor, pt_mask: Tensor, e_in: Tensor, pid_in: Tensor, rng) -> Tensor | None:
        """Samples every event's E_dep layers [MeV], (B, n_layers), 0 for a pass-through; None without an edep_ae.

        A wrapper around ``Flow.sample_edep_layers``, which has latents only for the events that the flow has generated:
        all but the pass-through ones (``exclude_absorbed`` does not go with an edep_ae).

        Part of ``__call__``.
        """
        if self.model.edep_ae is None:
            return None
        layers = sols.new_zeros(len(sols), self.model.edep_ae.n_layers)
        run    = ~pt_mask
        if run.any():
            edep        = _F(sols).edep
            layers[run] = self.model.sample_edep_layers(edep[run], e_in[run], pid_in[run], rng_sub(rng, run))
        return layers

    def _longest_edge_first(self, cond: Tensor) -> Tensor:
        """Returns ``cond`` with each cuboid's axes relabelled so that its edges run longest first.

        ``DataPrep`` stores every cuboid like this, and a ``prepped`` cond has it already. ``_restore_axes`` relabels
        the output back.

        Part of ``_to_flow_scales``.
        """
        order = longest_first(cond[:, self.size_cols])
        dirs  = slice(self.n_cond, -1)   # the momentum and the position
        cond  = cond.clone()
        cond[:, self.size_cols] = permute_axes(cond[:, self.size_cols], order)
        cond[:, dirs]           = permute_axes(cond[:, dirs], order)
        return cond

    def _restore_axes(self, sols: Tensor, cond: Tensor) -> None:
        """Relabels a cuboid's axes back to the caller's (``cond``), in place: undoes ``_longest_edge_first``.

        Part of ``__call__``.
        """
        if self.size_cols is None:
            return
        back = longest_first(cond[:, self.size_cols]).argsort(dim=-1)
        size = _F(sols).cond("Size")
        dirs = sols[:, self.n_prefix:, 1:7]   # every particle's momentum and position
        size.copy_(permute_axes(size, back))
        dirs.copy_(permute_axes(dirs, back))

    def _to_physical(self, sols: Tensor, attn_mask: Tensor, pid_in: Tensor, pt_mask: Tensor) -> dict:
        """Decodes the generated events to a dict of named quantities in MeV and mm.

        A wrapper around ``DataPrep.decode`` that adds the E_dep layers and the pass-through flags.

        Part of ``__call__``, for ``physical``.
        """
        named = self.dp.decode(sols, attn_mask, pid_in, self.pdgids_of(_F(sols).out_pid))
        if self.edep_layers is not None:
            named["E_dep_layers"] = self.edep_layers
        return {**named, "passthrough": pt_mask}

    # ---- other entry points ------------------------------------------------------------------------------------------

    def gen_model_w_g4_args(self, n, pos, mom, energy, density, size, pdgids, Z=None, A=None, passthrough=True,
                            rng=None, gt_mult=None, physical=False, **scalars) -> dict:
        """Generates events from Geant4-shaped arguments: a wrapper around ``__call__``.

        Each argument has 1 or B rows. Row b is generated ``n`` times: ``B * n`` events, ordered by row
        (``repeat_interleave``).

        Used for generating events without knowing the layout of the model's input (``lego_eval``, outside the package).

        Args:
            n:           the events per row.
            pos:         (1 or B, 3), the point of entry [mm], the cuboid centred at 0; only its direction is read.
            mom:         (1 or B, 3), the incoming direction; its length is ignored.
            energy:      (1 or B,), the incoming energy [MeV], clamped to ``cutoff_mev`` .. ``max_energy``.
            density:     (1 or B,), the conditioning scalar ``Density``.
            size:        (1 or B,), the conditioning scalar ``Size``, a cube's edge; (1 or B, 3) a cuboid's edges.
                A cuboid model takes a cube's edge as three equal ones; a cube model takes three edges only when
                they are equal.
            pdgids:      (1 or B,), the incoming PDG ids; species indices with ``cond_pid_is_idx``.
            Z, A:        (1 or B,), the conditioning scalars ``Z`` and ``A``; None unless the checkpoint's
                ``cond_scalars`` name them.
            passthrough: as in ``__call__``.
            rng:         as in ``__call__``, with ``B * n`` keys in the events' order.
            gt_mult:     as in ``__call__``, with ``B * n`` rows in the events' order.
            physical:    as in ``__call__``: the dict of named quantities in MeV and mm, in place of the one below.
            scalars:     (1 or B,) each, any other conditioning scalar by name, e.g. the material descriptors
                ``ZoverA``, ``X0``, ``LambdaI``, ``wH`` of pyg4lego's NIST materials.

        Returns:
            ``{per_event, per_particle, per_voxel}`` on the flow's scales:

            ```
            per_event      E_dep, and each conditioning scalar by its name, (B * n,) each; a cuboid's Size (B * n, 3)
            per_particle   Incoming (B * n, 1, 8) and Outgoing (B * n, n_slots, 8), the tokens
            per_voxel      E_dep, empty: (B * n, 0, 4)
            per_slab       E_dep (B * n, n_layers), the E_dep layers (only with model_conf.edep_ae)
            ```

            Nothing here is in MeV. E_dep and the E_dep layers are on the layer scale, whatever scale the model's own
            E_dep token has: ``dp.denorm_edep_layer`` gives MeV. For the outgoing energies ``dp.denorm_out_energy``
            does, from the event's incoming energy and the two pdgids.
        """
        cond = self._g4_cond(n, pos, mom, energy, density, size, pdgids, Z, A, scalars)
        out  = self(cond, passthrough=passthrough, rng=rng, gt_mult=gt_mult, physical=physical)
        if physical:
            return out
        sols, _, _ = out
        return self._g4_groups(sols)

    def passthrough_prob_w_g4_args(self, n, pos, mom, energy, density, size, pdgids, Z=None, A=None,
                                   **scalars) -> Tensor:
        """Wraps ``passthrough_prob`` for the arguments of ``gen_model_w_g4_args``.

        Used for simulating stacked cuboids fast, skipping those a particle passes (``lego_eval``, outside the package).
        """
        return self.passthrough_prob(self._g4_cond(n, pos, mom, energy, density, size, pdgids, Z, A, scalars))

    def passthrough_prob(self, cond: Tensor, prepped: bool = False) -> Tensor:
        """Returns each event's probability, (B,), that its incoming particle passes through unchanged.

        A wrapper around ``MultModelBase.passthrough_prob``, which takes the multiplicity model's input: converts
        ``cond`` to it. The pass-through flag is sampled with this probability; it is 0 for a species that the
        pass-through head does not cover. ``cond`` and ``prepped`` as for ``__call__``.

        Used for simulating a stack of cuboids fast, skipping those a particle passes (``passthrough_prob_w_g4_args``).
        """
        return self.gen_mult.passthrough_prob(*self._to_mult_input(self._to_flow_scales(cond, prepped)))

    def pdgids_of(self, idx: Tensor) -> Tensor:
        """Wraps ``Flow.pdgids_of``: the PDG ids (int64, exact: nuclei too) of the species indices ``idx``, 0 for none.

        Used for reading the species in ``sols``, which holds indices (e.g. ``_to_physical``, ``lego_eval``).
        """
        return self.model.pdgids_of(idx)

    # ---- plumbing ----------------------------------------------------------------------------------------------------

    def _compile_mult(self) -> None:
        """Compiles the multiplicity model's network when ``mm_conf.fwd_compile`` asks for it.

        As one dynamic graph, since the shapes change from call to call: ``MultModel`` samples species by species with a
        KV cache that grows each time, ``CountFlow`` gets batches of any size.

        Part of ``__init__``.
        """
        if self.gen_mult.rc.mm_conf.get("fwd_compile", False) and not is_compiled(self.gen_mult.model):
            self.gen_mult.model = compiled(self.gen_mult.model, dynamic=True)

    def _line_exit(self, mom: Tensor, pos: Tensor, scalars: Tensor) -> Tensor:
        """Returns where the incoming particle's straight line leaves the cuboid, as the direction of x / edges.

        A wrapper around ``CubeTrace``; an incoming token holds this position. The edges are ``cuboid_dim``'s, or those
        of each event's own cuboid: its Size among the ``scalars`` (B, n_cond).

        Part of ``_to_flow_scales``.
        """
        if self.size_cols is None:
            trace, edges = self.proj_ray, self.cuboid_dim
        else:
            trace = CubeTrace(scalars[:, self.size_cols])
            edges = trace.cuboid_dim
        _, line_exit = trace(torch.cat((mom, pos), dim=-1)).split(3, dim=-1)
        return F.normalize(line_exit / edges.to(pos), dim=-1)

    def _to_mult_input(self, flow_cond: Tensor) -> tuple[Tensor, Tensor]:
        """Converts ``flow_cond`` to the multiplicity model's input; returns it and the incoming species' index.

        The input, (B, n_mult_cond + 7), is the multiplicity model's conditioning scalars and the incoming token without
        its pdgid; the energy scalar is rescaled to the multiplicity model's ``max_energy`` (``mult_e_scale``). The
        index, (B,), is into ``ptypes_in``.

        Shared by ``sample_counts`` and ``passthrough_prob``.

        Raises:
            ValueError: an incoming species the multiplicity model was not trained on.
        """
        scalars, energy, dirs, _ = flow_cond.split((self.n_cond, 1, 6, 1), dim=-1)
        pdgid_in_idx, known = vocab_index(self.pdgid_in, self._incoming_pdgid(flow_cond))
        if not known.all():
            raise ValueError(f"incoming pdgid(s) not in the multiplicity model's ptypes_in={self.pdgid_in.tolist()}; "
                             "a nucleus needs cond_pid_is_idx (float32 rounds its PDG id)")
        if self.mult_e_scale != 1.0:
            energy = (energy * self.mult_e_scale).clamp(0.0, 1.0)
        return torch.cat((scalars[:, :self.n_mult_cond], energy, dirs), dim=-1), pdgid_in_idx

    def _initial_tokens(self, flow_cond: Tensor, n_slots: int) -> Tensor:
        """Builds a batch's tokens before its slots get their species, (B, n_prefix + 1 + n_slots, 8).

        The prefix, with E_dep still 0; the incoming token, its pdgid a species index; and a copy of it in every slot,
        which gets its own species later.

        Part of ``build_batch``.

        Raises:
            ValueError: an incoming species outside the flow's vocabulary, which holds the outgoing ones too.
        """
        species = self.model.convert_pdgids(self._incoming_pdgid(flow_cond))
        if (species == 0).any():   # also a nucleus rounded to float32
            raise ValueError(f"incoming pdgid(s) not in the flow's pdgids={self.pdgids.tolist()}; a nucleus "
                             "needs cond_pid_is_idx (float32 rounds its PDG id)")
        scalars  = flow_cond[:, :self.n_cond]
        incoming = flow_cond[:, self.n_cond:].clone()
        incoming[:, -1] = species
        incoming_and_slots = incoming.unsqueeze(1).expand(-1, 1 + n_slots, -1)
        return torch.cat((prefix_tokens(scalars), incoming_and_slots), dim=1)

    def _incoming_pdgid(self, flow_cond: Tensor) -> Tensor:
        """Returns the incoming PDG ids, (B,) int64, also if ``flow_cond`` holds species indices (``cond_pid_is_idx``).

        Shared by ``_to_mult_input`` and ``_initial_tokens``.
        """
        pid = flow_cond[:, -1].long()
        return self.pdgids_of(pid) if self.cond_pid_is_idx else pid

    def _g4_cond(self, n, pos, mom, energy, density, size, pdgids, Z, A, extra) -> Tensor:
        """Builds ``cond``, (B * n, n_cond + 7), from Geant4-shaped arguments of 1 or B rows, each row ``n`` times.

        ``extra``: any other conditioning scalars, by name (``gen_model_w_g4_args``' ``scalars``).

        Shared by ``gen_model_w_g4_args`` and ``passthrough_prob_w_g4_args``.

        Raises:
            ValueError: a conditioning scalar is missing, an argument has neither 1 nor B rows, or ``size`` has several
                rows while ``Size`` is not a conditioning scalar.
        """
        scalars = {"Density": density, "Z": Z, "A": A, "Size": size, **extra}
        missing = [k for k in self.cond_names if scalars.get(k) is None]
        if missing:
            raise ValueError(f"gen_model_w_g4_args missing conditioning arrays for {missing}")
        if "Size" not in self.cond_names and size.shape[0] != 1:
            raise ValueError("Multiple sizes not yet supported (size is not a conditioning variable).")
        scalars = self.dp.fit_size_to_layout(scalars)   # Size as the model holds it: a cube's edge or a cuboid's three

        given = {
            **{k: scalars[k].reshape(-1, cond_dim(k)) for k in self.cond_names},
            "energy": energy.reshape(-1, 1),
            "mom":    mom.reshape(-1, 3),
            "pos":    pos.reshape(-1, 3),
            "pdgids": pdgids.reshape(-1, 1),
        }
        rows = broadcast_rows(given, like=next(self.model.parameters()))

        values  = [rows[k] for k in self.cond_names]
        mom_mev = F.normalize(rows["mom"], dim=-1) * rows["energy"]
        cond    = torch.cat((*values, mom_mev, rows["pos"], rows["pdgids"]), dim=-1)
        return cond.repeat_interleave(n, dim=0)

    def _g4_groups(self, sols: Tensor) -> dict:
        """Returns the generated tokens in the groups that ``gen_model_w_g4_args`` describes.

        Part of ``gen_model_w_g4_args``, without ``physical``.
        """
        s      = _F(sols)
        e_in   = self.dp.in_energy_mev(s)
        groups = {
            "per_event": {"E_dep": self.dp.edep_margin_to_layer(s.edep, e_in, self.pdgids_of(s.in_pid)),
                          **{k: s.cond(k) for k in self.cond_names}},
            "per_particle": {"Incoming": s.in_p, "Outgoing": s.out_p},
            "per_voxel": {"E_dep": s.full.new_empty(len(s.full), 0, 4)},
        }
        if self.edep_layers is not None:  # the slab geometry's own group, on the layer scale like E_dep
            groups["per_slab"] = {"E_dep": self.dp.norm_edep_layer(self.edep_layers)}
        return groups


class GenerateIn(GenerateOut):
    """The reverse direction: the incoming particle from the outgoing set (legacy, needs ``train_inverse``)."""
    __call__ = generate_in   # legacy
