"""Generating with the flow, and the likelihood of data under it: the ``Solvers`` mixin of ``Flow``.

One batch, in the order ``_generate_batch`` runs it:

```
enter     the events taken into the canonical frame                                              cfm/frame.py
base      x_0, each event sampled from its own prior                                             base/interface.py
solve     s_0 = (x_0, z_0) -> s_1 along the time grid; z_0 ~ N(0, 1) is the edep_ae latent       cfm/ode.py
            in groups of events of similar length                                                cfm/bucketing.py
            E_dep, its token in the flow's unit, back to a deposit                               base/edep_whiten.py
leave     the zooms and the canonical frame undone                                                cfm/frame.py
```

Every step of the solve evaluates the field ``v(s, t; d)`` on a group. From the outside in:

```
BatchField      the group's masks, token types and species filled in                             cfm/state.py
PackedRows      its events placed in rows, several to one (``len_mode: pack``)                   cfm/packing.py
ProjectModel    the state projected onto the manifold, the velocity onto the tangent space       cfm/project_model.py
CFMTrafo_x      the transformer                                                                  cfm/cfm_trafo_x.py
```

``odeint_conf`` (``config.SolveOptions``) sets the solver, the grouping and the compilation. ``solve`` is the solver
alone, on a batch and a start the caller gives. ``forward`` and ``solve`` run under ``torch.no_grad``; ``_forward`` and
``_solve`` are the same without it, for optimising a material by gradient.

``Solvers`` is a mixin rather than a solver object: ``lego_eval`` asks ``hasattr(lego, "log_likelihood")``, so the
methods must stay on the model itself. It reads from ``Flow``: ``rc``, ``model``, ``frame``, ``gen_base_wrapper``,
``edep_ae``, ``_whiten_edep_with_prior``, ``_field``, ``species_idx``, ``convert_pdgids``.

A ``method`` that is not in ``ode.STEPS`` (one of flow_matching's ``ODESolver``, e.g. ``dopri5``) is legacy
(``legacy/solvers.py``).
"""

import contextlib

import torch
from flow_matching.solver import ODESolver
from torch import Tensor

from legofmt.cfm.bucketing import Group, group_events, merge_groups
from legofmt.cfm.frame import FrameChanges
from legofmt.cfm.ode import STEPS, integrate
from legofmt.cfm.project_model import compiled, is_compiled
from legofmt.cfm.state import BatchField, State, StateManifold, upload
from legofmt.config import SolveOptions, amp_dtype, resolve_len_buckets
from legofmt.config_checks import require
from legofmt.data.struct import EDEP_TOKEN, DataStruct, _F
from legofmt.legacy.solvers import odesolver_sample
from legofmt.rng import LATENT, normal_like


class Solvers:
    """Generation and likelihood, a mixin of ``Flow``."""

    # ---- generating a batch ------------------------------------------------------------------------------------------

    @torch.no_grad()
    def forward(self, batch: DataStruct | tuple, rng=None) -> tuple:
        """Generates a batch without gradients: wraps ``_forward`` in ``torch.no_grad``.

        Used for generating events without the memory that gradients would take (``GenerateOut._run_flow``).
        """
        return self._forward(batch, rng)

    def _forward(self, batch: DataStruct | tuple, rng=None) -> tuple:
        """Puts the field in eval mode, compiles it on the first call (``fwd_compile``), and generates a batch.

        A wrapper around ``_generate_batch``, which expects the field in eval mode and compiles nothing. The gradients
        are kept.

        Used for generating events (``forward``), and outside the package for optimising a material by gradient.

        Args:
            batch: the conditions: a ``DataStruct``, or the ``(f, m, am)`` it is built from.
            rng:   keys every random draw on its event (``legofmt.rng.EventRNG``, one key per row of ``batch``);
                None: torch's noise.

        Returns:
            ``(sols, mask, attn_mask)``: the generated events (B, L, 8), the pdgid in the last channel, the others NaN
            on padding, and the batch's two masks. With ``odeint_conf.return_timesteps`` ``sols`` is (T, B, L, 8).
        """
        self._to_eval()
        self._compile_once()
        return self._generate_batch(batch, rng)

    def _generate_batch(self, batch: DataStruct | tuple, rng=None) -> tuple:
        """Generates a batch: into the flow's frame, ``x_0`` from the prior, the solve, and out of the frame again.

        The steps are those of the module docstring, the arguments and the result those of ``_forward``. The field has
        to be in eval mode already, as Lightning has it in validation. Nothing is compiled here: in validation that
        would put a compiled field in the place of the one in training.

        Used for generating events, in validation too, without disturbing training (``_forward``, ``TestSetMetrics``).
        """
        opt           = self.rc.solve_options
        ds_t, changes = self.frame.enter(DataStruct.of(batch), aug=self.rc.sym_aug or opt.sym_rand, rng=rng)
        x0            = self.gen_base_wrapper(ds_t, rng=rng)
        if opt.return_base:
            x1 = self._base_as_solution(ds_t, x0, rng)
        else:
            amp       = amp_dtype(opt.amp)
            precision = contextlib.nullcontext() if amp is None else torch.autocast(x0.device.type, dtype=amp)
            with precision:
                x1 = self._solve(ds_t, x0, step_size=opt.step_size, method=opt.method, time_grid=opt.time_grid,
                                 return_intermediates=opt.return_timesteps, groups=self._groups(ds_t), rng=rng).float()

        has_times = x1.dim() == 4   # return_timesteps
        if has_times:
            sols = torch.stack([self._output_events(x, ds_t, changes) for x in x1])
        else:
            sols = self._output_events(x1, ds_t, changes)
        return sols, ds_t.m.full, ds_t.am.full

    # ---- solving -----------------------------------------------------------------------------------------------------

    @torch.no_grad()
    def solve(self, *args, **kwargs) -> Tensor:
        """Integrates the flow without gradients: wraps ``_solve`` in ``torch.no_grad``.

        Used for validating and analysing the flow on its own (e.g. ``batch_metrics``, ``lego_eval``).
        """
        return self._solve(*args, **kwargs)

    def _solve(
        self,
        ds_t: DataStruct | tuple,
        x_init: Tensor | None = None,
        reverse: bool = False,
        step_size: float = SolveOptions.step_size,
        method: str = SolveOptions.method,
        time_grid=None,
        return_intermediates: bool = False,
        rng=None,
        groups: list[Group] | None = None,
    ) -> Tensor:
        """Integrates the flow along a time grid.

        Used for turning noise into events, or events back into noise (``_generate_batch``, ``solve``).

        Args:
            ds_t:                 the batch in the flow's frame (``frame.enter``): a ``DataStruct`` or ``(f, m, am)``.
            x_init:               (B, L, 7), the start; None: a sample of the base. Its E_dep token is in the flow's
                unit when the grid starts at ``t = 0``, as ``gen_base_wrapper`` returns it, and a deposit when it starts
                later, as ``solve`` returns it and the data hold it. An edep_ae's latent starts from noise in any case:
                with one, a reverse solve or a solve in two halves is not exact.
            reverse:              integrate from 1 to 0.
            step_size:            the step size; the grid has ``round(1 / step_size)`` equal steps.
            method:               ``euler``, ``midpoint`` or ``rk4``; any other: an ``ODESolver`` method (legacy).
            time_grid:            an explicit grid, used as given (``reverse`` does not flip it).
            return_intermediates: return the state at every grid point.
            rng:                  keys the base and the latent on the event (``legofmt.rng.EventRNG``).
            groups:               the groups to solve the events in (``bucketing.group_events``); None: all in one, at
                the batch's length.

        Returns:
            The state at the grid's end (B, L, 7), or at every grid point (T, B, L, 7); E_dep is a deposit. With
            ``model_conf.edep_ae`` the final latent is left in ``self._edep_latents`` (B, K).
        """
        ds_t = DataStruct.of(ds_t)
        self._to_eval()
        _, L = ds_t.am.full.shape

        x0   = self.gen_base_wrapper(ds_t, rng=rng) if x_init is None else x_init
        x0   = _fill_padding(x0, ds_t)
        z0   = self._edep_latent_noise(x0, rng)
        grid = _time_grid(time_grid, step_size, method, reverse, like=x0)
        starts_past_base = grid[0] > 0
        if starts_past_base:   # E_dep is a deposit there: to the flow's unit
            x0 = self._whiten_edep_with_prior(x0, ds_t)

        groups = groups or group_events(ds_t.lengths, L, x0.device)
        solved = []
        for group in groups:
            events = upload(group.events, x0.device)
            part   = ds_t.trim(group.L)[events]
            field  = self._field(part, group.layout)
            s0     = State(x0[:, :group.L], z0).at(events)
            solved.append(self._integrate(field, s0, grid, step_size, method, return_intermediates))
        s1 = merge_groups(solved, groups, L)
        if self.edep_ae is not None:
            self._edep_latents = s1.z[-1] if return_intermediates else s1.z
        return self._whiten_edep_with_prior(s1.x, ds_t, inverse=True)

    def _integrate(self, field: BatchField, s0: State, grid: Tensor, step_size: float, method: str,
                   return_intermediates: bool) -> State:
        """Integrates one group's state along ``grid``.

        Wraps ``ode.integrate`` or, for a legacy ``method``, ``odesolver_sample``. Separate from ``_solve`` only so that
        ``LEGOLtngDirect`` can override it.
        """
        if method not in STEPS:   # legacy
            return odesolver_sample(field, s0, grid, step_size, method, return_intermediates)
        return integrate(field, StateManifold(self.model.manifold), s0, grid, method, field.gen, return_intermediates)

    # ---- likelihood --------------------------------------------------------------------------------------------------

    @torch.no_grad()
    def log_likelihood(self, ds_t: DataStruct | tuple, log_p0, step_size: float = SolveOptions.step_size,
                       method: str = SolveOptions.method) -> Tensor:
        """Computes the log-likelihood of the batch's data: the flow integrated back to the base, with its divergence.

        A wrapper around flow_matching's ``ODESolver.compute_likelihood``, which does the computation: gives it the
        batch's field as a function of ``(x, t)``, at rest in the E_dep token's filler channels, which are not data, and
        refuses the models that it would score wrongly (Raises). It estimates the divergence with one random sign
        vector (Hutchinson): unbiased, but a second call returns other values.

        Used for scoring the flow by how likely it makes the true events (``lego_eval``, outside the package).

        Args:
            ds_t:      the batch: a ``DataStruct``, or the ``(f, m, am)`` it is built from.
            log_p0:    the base's log density, a function of the state at ``t = 0``.
            step_size: the solver's step size.
            method:    a torchdiffeq method.

        Returns:
            (B,), the log-likelihood per event.

        Raises:
            NotImplementedError: the model has an edep_ae latent or a whitened E_dep token, whose Jacobian this would
                miss, or a frame of its own (``canon_sym``, ``dir_zoom``, ``energy_zoom``), which this does not enter.
        """
        not_covered = {"edep_ae": self.rc.n_lat, "edep_whiten": self.rc.edep_whiten, "canon_sym": self.rc.canon_sym,
                       "dir_zoom": self.rc.dir_zoom, "energy_zoom": self.rc.energy_zoom}
        for option, is_on in not_covered.items():
            if is_on:
                raise NotImplementedError(f"log_likelihood does not cover model_conf.{option}.")
        ds_t = DataStruct.of(ds_t)
        self._to_eval()
        x1    = _fill_padding(ds_t.f.model_in, ds_t)
        field = self._field(ds_t)

        def velocity(x: Tensor, t: Tensor) -> Tensor:
            v = field.velocity(x, t)
            v[:, EDEP_TOKEN, 1:] = 0.0   # trained to be 0 there, but not its derivative, which the divergence adds up
            return v

        _, log_ll = ODESolver(velocity).compute_likelihood(x_1=x1, log_p0=log_p0, step_size=step_size, method=method)
        return log_ll

    # ---- plumbing ----------------------------------------------------------------------------------------------------

    def _groups(self, ds_t: DataStruct) -> list[Group]:
        """Groups the batch's events for the solve, as ``odeint_conf`` asks.

        A wrapper around ``bucketing.group_events``: turns the options into its arguments. Part of ``_generate_batch``.
        """
        opt         = self.rc.solve_options
        batch_sizes = opt.compile_buckets
        if not batch_sizes and opt.fwd_compile and opt.compile_dynamic:
            batch_sizes = (2,)   # at least two events: a dynamic graph specialises on a single one
        return group_events(ds_t.lengths, L_max=ds_t.am.full.shape[1], device=ds_t.f.full.device,
                            buckets=opt.len_buckets, split_size=opt.split_size, batch_sizes=batch_sizes,
                            len_pack=opt.len_pack if self._packs_rows() else None,
                            seq_delta=self.model.vf.seq_delta)

    def _packs_rows(self) -> bool:
        """Returns whether the solve runs on packed rows (``len_mode: pack``).

        Part of ``_groups``.

        Raises:
            ValueError: ``len_mode: pack`` is set, but the model or the compile mode cannot run packed rows.
        """
        opt = self.rc.solve_options
        if opt.len_mode != "pack" or opt.len_buckets is None:
            return False
        only_event_tokens = not self.rc.n_lat and self.model.vf.geom is None
        fixed_shapes      = opt.fwd_compile and (opt.compile_buckets or not opt.compile_dynamic)
        require(only_event_tokens and not fixed_shapes,
                "odeint_conf.len_mode pack: packed rows hold no edep_ae latent and no geom_encoder tokens, and their "
                "shapes change from call to call, which a static or CUDA-graph compile (compile_dynamic: false, "
                "compile_buckets) recompiles or records anew.")
        return True

    def _edep_latent_noise(self, x0: Tensor, rng) -> Tensor:
        """Samples ``z_0`` ~ N(0, 1), (B, K): the noise the solve turns into the edep_ae latents; K = 0 without one.

        Shared by ``_solve`` and ``_base_as_solution``.
        """
        K = self.rc.n_lat
        return normal_like(x0.new_empty(len(x0), K), rng, LATENT, torch.arange(K))

    def _base_as_solution(self, ds_t: DataStruct, x0: Tensor, rng) -> Tensor:
        """Returns the base's sample ``x0`` as if it were the solution (``odeint_conf.return_base``).

        As ``_solve`` does, it returns E_dep as a deposit, and leaves an edep_ae's latent in ``self._edep_latents``.

        Part of ``_generate_batch``, which runs it in place of ``_solve``, to show what the prior alone gives.
        """
        if self.edep_ae is not None:
            self._edep_latents = self._edep_latent_noise(x0, rng)
        return self._whiten_edep_with_prior(x0, ds_t, inverse=True)

    def _output_events(self, x: Tensor, ds_t: DataStruct, changes: FrameChanges) -> Tensor:
        """Converts the solved tokens ``x`` (B, L, 7) into the events that ``forward`` returns, (B, L, 8).

        Takes them out of the flow's frame, sets every token that is not real to NaN (``_real_tokens``), and appends
        the pdgids.

        The last step of ``_generate_batch``.
        """
        real, pdgids = self._real_tokens(ds_t)
        x = torch.where(real, self.frame.leave(x, changes), torch.nan)
        return torch.cat((x, pdgids), dim=-1)

    def _real_tokens(self, ds_t: DataStruct) -> tuple[Tensor, Tensor]:
        """Returns the mask of the real tokens (not padding), (B, L, 1) bool, and every token's pdgid.

        With ``filter_pdgid`` (e.g. [22, 11]) an outgoing particle of any other known species counts as padding: False,
        pdgid 0.

        Part of ``_output_events``.
        """
        real          = ds_t.am.full.unsqueeze(-1)
        pdgids        = ds_t.f.pdgids
        wanted_pdgids = self.rc.solve_options.filter_pdgid
        if wanted_pdgids is None:
            return real, pdgids
        species     = self.species_idx(pdgids)
        wanted      = self.convert_pdgids(torch.as_tensor(wanted_pdgids, device=species.device))
        no_particle = species == 0
        kept        = torch.isin(species, wanted) | no_particle
        kept[:, self.rc.n_prefix] = True   # the incoming particle, whatever its species
        return real & kept, torch.where(kept, pdgids, 0)

    def _to_eval(self) -> None:
        """Puts the field in eval mode.

        A model that trains switches its schedule-free optimizer here too (``ScheduleFreeSwitch``, legacy).

        Shared by ``_forward``, ``_solve`` and ``log_likelihood``.
        """
        if self.model.training:
            self.model.eval()

    def _compile_once(self) -> None:
        """Compiles the field for generation on the first call (``fwd_compile``); with a zoom ``Frame.leave`` too.

        By default one dynamic graph serves every batch shape. ``compile_dynamic: false`` asks for a static graph per
        shape, which recompiles for every new number of rows.

        Part of ``_forward``.
        """
        opt = self.rc.solve_options
        if not opt.fwd_compile or is_compiled(self.model) or is_compiled(self.model.vf):
            return
        dynamic     = opt.compile_dynamic
        batch_sizes = opt.compile_buckets or ()
        few_shapes  = bool(batch_sizes) or not dynamic   # enough for CUDA graphs
        self.model  = compiled(self.model, dynamic, cuda_graphs=few_shapes)
        if self.rc.dir_zoom or self.rc.energy_zoom:   # the inverse zooms: ~100 small operations per token
            self.frame.leave = torch.compile(self.frame.leave, dynamic=True)

        lengths = resolve_len_buckets(opt.len_buckets, self.rc.max_seq_l)
        if lengths is not None and not dynamic:       # room for a static graph per length and batch size
            torch._dynamo.config.recompile_limit += len(lengths) * max(1, len(batch_sizes))


def _fill_padding(x: Tensor, ds_t: DataStruct) -> Tensor:
    """Fills the padding of the tokens ``x`` (B, L, 7) with the incoming token, which lies on the manifold.

    Keeps the padding from turning an event into NaN. Shared by ``Solvers._solve`` and ``Solvers.log_likelihood``.
    """
    return torch.where(ds_t.am.full.unsqueeze(-1), x, _F(x).in_cc)


def _time_grid(time_grid, step_size: float, method: str, reverse: bool, like: Tensor) -> Tensor:
    """Builds the solve's time grid: ``time_grid`` as given, else ``round(1 / step_size)`` equal steps over [0, 1].

    ``reverse`` flips only the latter; a legacy ``method`` gets the bare [0, 1], as ``ODESolver`` steps itself. In the
    dtype of ``like`` and on its device.

    Part of ``Solvers._solve``.
    """
    if time_grid is not None:
        return torch.as_tensor(time_grid, dtype=like.dtype, device=like.device)
    if method not in STEPS: step_size = 1.0   # legacy: ``ODESolver`` steps itself
    n = max(round(1.0 / step_size), 1)
    times = torch.linspace(0.0, 1.0, n + 1, dtype=like.dtype, device=like.device)
    return times.flip(0) if reverse else times
