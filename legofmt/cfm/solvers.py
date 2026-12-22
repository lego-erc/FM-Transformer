"""Integrating the flow: the manifold solvers, ``solve``, and the ``forward`` that generates a batch.

A step takes the state ``s = (x, z)`` (``state.py``) from ``t_a`` to ``t_b = t_a + dt``: ``x`` are the tokens, ``z``
is the ``model_conf.edep_ae`` latent, which is Euclidean (and empty in a model without one). ``v(s, t; d)`` is the
field; ``d`` is the step size a flow-map field (``step_cond``) is told it takes, and ``d = 0`` is the instantaneous
velocity.

```
euler      s_b = exp_s(dt v(s, t_a; dt))

midpoint   s_m = exp_s(h v(s, t_a; h)),   h = dt / 2
           s_b = exp_s(dt proj_s v(s_m, t_a + h; 0))

rk4        k1  = v(s, t_a; 0)
           k2  = v(s + dt k1 / 3,           t_a + dt / 3;     0)
           k3  = v(s + dt (k2 - k1 / 3),    t_a + dt 2 / 3;   0)
           k4  = v(s + dt (k1 - k2 + k3),   t_b;              0)
           s_b = proj_M(s + dt (k1 + 3 (k2 + k3) + k4) / 8)
```

``exp_s``, ``proj_s`` (onto the tangent space at ``s``) and ``proj_M`` (onto the manifold) are the product manifold's
maps, acting on ``x``. Every step is ``step(field, man, s, t_a, t_b) -> s_b``, where ``field(s, t, d=...)`` is the
velocity at ``s`` (a ``State``) and ``man`` holds the manifold's maps on a state (``LatentManifold``). Only the
generated tokens move.

``Solvers`` is a mixin rather than a solver object: ``lego_eval`` version-probes it with
``hasattr(ltng, "_midpoint_steps")`` / ``hasattr(lego, "log_likelihood")``, so the methods must stay bound on the
LightningModule. It reads from ``LEGOLtng``: ``model``, ``types_embd``, ``rc``, ``gen_base_wrapper``,
``_edep_whiten``, ``convert_pdgids``, ``species_idx``, ``_enter_frame`` / ``_leave_frame``, ``_opt_eval``.

Any other ``method`` (one of flow_matching's ``ODESolver``, e.g. ``dopri5``) is legacy
(:mod:`legofmt.legacy.solvers`).
"""

import contextlib
from functools import partialmethod

import torch
import torch.nn.functional as F
from torch import Tensor

from flow_matching.solver import ODESolver

from legofmt.rng import LATENT, normal_like, rng_sub
from legofmt.data.struct import DataStruct, _F, keep_wide_cond

from legofmt.cfm.packing import Packer, ffd
from legofmt.cfm.project_model import is_compiled, uncompiled
from legofmt.cfm.state import LatentManifold, State, moved, no_latent, state_field
from legofmt.compat import dynamic_shape_attention
from legofmt.legacy.solvers import odesolver_sample

from legofmt.config import amp_dtype, resolve_len_buckets

# ``len_buckets: auto``: the fixed cost of one more solve, in the tokens it could have processed instead
# (``cheapest_groups``). On the 256 x 6 field, generation time is flat for values from 2000 to 8000, eager and compiled.
SOLVE_COST = 4_000
# ``len_mode: pack``: the most slots of one packed solve, which bound its memory.
GEN_SLOTS = 2 ** 18


# ---- one step ----------------------------------------------------------------------------------------------------

def _euler(field, man, s, t_a, t_b):
    """Takes one Euler step; the field is told the step it takes, ``d = dt``."""
    dt = t_b - t_a
    return man.expmap(s, dt * field(s, t_a, d=dt))


def _midpoint(field, man, s, t_a, t_b):
    """Takes one midpoint step.

    In the half step the field is told ``d = h``. The midpoint velocity is the instantaneous one (``d = 0``) and is
    applied as a full step from ``s`` (``tests/test_midpoint_flow_map.py``). Its ``d = 0`` is passed as a tensor:
    None would be a second dynamo guard, and so a second compiled graph.
    """
    dt  = t_b - t_a
    h   = dt / 2
    s_m = man.expmap(s, h * field(s, t_a, d=h))
    keep_wide_cond(s_m.x, s.x)   # exp_s maps every token, and the field is evaluated at s_m
    return man.expmap(s, dt * man.proju(s, field(s_m, t_a + h, d=torch.zeros_like(dt))))


def _rk4(field, man, s, t_a, t_b):
    """Takes one fourth-order Runge-Kutta step.

    torchdiffeq's rk4 (the 3/8 rule) as a projection method: the stages are combined in the ambient space and the
    result is projected onto the manifold. Without the projection the sphere factors drift off the manifold, which
    shortens every later angular step. All stages are instantaneous velocities (no ``d``).
    """
    dt = t_b - t_a
    k1 = field(s, t_a)
    k2 = field(s + dt * k1 / 3,         t_a + dt / 3)
    k3 = field(s + dt * (k2 - k1 / 3),  t_a + dt * 2 / 3)
    k4 = field(s + dt * (k1 - k2 + k3), t_b)
    return man.projx(s + dt * (k1 + 3 * (k2 + k3) + k4) / 8)


_STEPPED = {"euler": _euler, "midpoint": _midpoint, "rk4": _rk4}


class Solvers:
    """Sampling / likelihood mixin for :class:`~legofmt.main.modules.LEGOLtng`."""

    # ---- generating a batch -------------------------------------------------------------------------------------

    @torch.no_grad()
    def forward(self, batch: DataStruct | tuple, _batch_idx: int | Tensor | None = None, rng=None) -> tuple:
        """Generates a batch: ``_forward`` under ``torch.no_grad``."""
        return self._forward(batch, _batch_idx, rng=rng)

    def _forward(self, batch: DataStruct | tuple, _batch_idx: int | Tensor | None = None, rng=None) -> tuple:
        """Generates a batch: ``forward`` without ``torch.no_grad`` (the density design differentiates through it).

        Samples the base, solves as ``odeint_conf`` says, and maps the directions back out of the flow's frame
        (``canon_sym``, ``dir_zoom``).

        Args:
            batch:      the conditions: a ``DataStruct``, or the ``(f, m, am)`` it is built from.
            _batch_idx: unused.
            rng:        keys every random draw on its event (``legofmt.rng.EventRNG``, one key per row of ``batch``);
                None: torch's noise.

        Returns:
            ``(sols, mask, attn_mask)``: the generated events (B, L, 8), the pdgid in the last channel and NaN on
            padding, and the batch's two masks. With ``odeint_conf.return_timesteps`` ``sols`` is (T, B, L, 8).
        """
        self._ready_to_generate()
        return self._generate_batch(batch, rng)

    def _generate_batch(self, batch: DataStruct | tuple, rng=None) -> tuple:
        """Generates a batch as ``_forward`` does, without its one-time ``fwd_compile``.

        The validation metrics generate with it during training (``val_metrics``, ``val_data``), where a compile would
        swap the field being trained for a compiled one.
        """
        cfg  = self.rc.odeint_conf
        ds   = DataStruct(*batch) if isinstance(batch, tuple) else batch
        ds_t, frame = self._enter_frame(ds, aug=self.rc.sym_aug or cfg.get("sym_rand"), rng=rng)   # canon_sym
        x0   = self.gen_base_wrapper(ds_t, rng=rng)
        x1, pdgids = self._solve_as_configured(ds_t, x0, cfg, rng)
        x1   = _on_every_state(lambda x: self._leave_frame(x, ds_t, frame), x1)   # dir_zoom, canon_sym undone
        return _with_pdgids(x1, pdgids), ds_t.m.full, ds_t.am.full

    # ---- solving ------------------------------------------------------------------------------------------------

    @torch.no_grad()
    def solve(self, *args, **kwargs) -> Tensor:
        """Integrates the flow as ``_solve`` does, under ``torch.no_grad``: for every caller that only samples.

        ``_solve`` itself keeps the graph (the density design differentiates through it).
        """
        return self._solve(*args, **kwargs)

    def _solve(
        self,
        ds_t: "DataStruct | tuple[Tensor, Tensor, Tensor]",
        x_init: Tensor | None = None,
        reverse: bool = False,
        split_size: int | None = None,
        step_size: float = 0.04,
        method: str = "midpoint",
        time_grid: Tensor | None = None,
        return_intermediates: bool = False,
        buckets: list[int] | None = None,
        rng=None,
        model=None,
    ) -> Tensor:
        """Integrates the flow along a time grid.

        Args:
            ds_t:                 the batch: a ``DataStruct``, or the ``(f, m, am)`` it is built from.
            x_init:               (B, L, 7), the start; None: a sample of the base. Its E_dep token is in the flow's
                unit when the grid starts at ``t = 0``, and a deposit when it starts later (a state as ``solve``
                returned it, or the data for ``reverse``).
            reverse:              integrate from 1 to 0.
            split_size:           solve in chunks of that many events; None: in one.
            step_size:            the step size; the grid has ``round(1 / step_size)`` equal steps.
            method:               ``euler``, ``midpoint`` or ``rk4``; any other: an ``ODESolver`` method (legacy).
            time_grid:            an explicit grid, used as given (``reverse`` does not flip it).
            return_intermediates: return the state at every grid point.
            buckets:              tile every chunk up to one of these batch sizes (``chunked``).
            rng:                  keys the base and the latent on the event (``legofmt.rng.EventRNG``).
            model:                the field to call: a ``packing.Packer`` placed for this batch, which ``split_size``
                and ``buckets`` must leave whole; None: ``self.model``.

        Returns:
            The state at the grid's end (B, L, 7), or at every grid point (T, B, L, 7); E_dep is a deposit. With
            ``model_conf.edep_ae`` the final latent is left in ``self._edep_latents`` (B, K).
        """
        ds_t, pdgids_idx = self._prep_solve(ds_t)
        x0   = self._x_start(ds_t, x_init, rng)                  # a sample of the base, or the state given
        z0   = self._z_start(x0, rng)                            # model_conf.edep_ae: z_0 ~ N(0, 1)
        grid = _time_grid(time_grid, step_size, method, reverse, x0)
        if grid[0] > 0:                                          # a start past t = 0 is a deposit: to the flow's unit
            x0 = self._edep_whiten(x0, ds_t)
        x1 = self._solve_in_chunks(ds_t, pdgids_idx, x0, z0, grid, step_size, method, return_intermediates,
                                   split_size, buckets, model)
        return self._edep_whiten(x1, ds_t, inverse=True)

    def _steps(self, method: str, x: Tensor, time_grid: Tensor, return_intermediates: bool = False,
               z: Tensor | None = None, model=None, **extras):
        """Integrates ``x`` along ``time_grid`` with manifold ``euler`` / ``midpoint`` / ``rk4`` steps.

        Only the generated tokens (``mask == 1``) move; the ``model_conf.edep_ae`` latent ``z`` is integrated
        alongside.

        Args:
            method:               ``euler``, ``midpoint`` or ``rk4``.
            x:                    (B, L, 7), the start.
            time_grid:            (T,), the times to step through.
            return_intermediates: return every grid point's state.
            z:                    (B, K), the latent's start; None: no latent.
            model:                the field to call; None: ``self.model``.
            extras:               the field's keyword inputs: ``mask``, ``attn_mask``, ``types``, ``pdgids``.

        Returns:
            The final ``x`` (B, L, 7), or every grid point's (T, B, L, 7); with ``z`` the pair ``(x, z)``, the latent
            (B, K) or (T, B, K).
        """
        step  = _STEPPED[method]
        man   = LatentManifold(self.model.manifold)
        field = state_field(self.model if model is None else model, extras, clone=method == "rk4")
        gen   = (extras["mask"] == 1).unsqueeze(-1)
        s     = State(x, no_latent(x) if z is None else z)
        path  = [s]
        for t_a, t_b in zip(time_grid[:-1], time_grid[1:]):
            s_b = step(field, man, s, t_a, t_b)
            s   = moved(gen, s, s_b)   # only the generated tokens move
            if return_intermediates:
                path.append(s)
        return _as_returned(s, path, return_intermediates, latent=z is not None)

    _midpoint_steps = partialmethod(_steps, "midpoint")  # lego_eval probes hasattr(ltng, "_midpoint_steps")

    # ---- likelihood ---------------------------------------------------------------------------------------------

    @torch.no_grad()
    def log_likelihood(
        self,
        ds_t: "DataStruct | tuple[Tensor, Tensor, Tensor]",
        log_p0,
        step_size: float = 0.04,
        method: str = "midpoint",
    ) -> Tensor:
        """Computes the log-likelihood of the batch's data: the flow integrated back to the base, with its divergence.

        flow_matching's ``ODESolver.compute_likelihood``.

        Args:
            ds_t:      the batch: a ``DataStruct``, or the ``(f, m, am)`` it is built from.
            log_p0:    the base's log density, a function of the state at ``t = 0``.
            step_size: the solver's step size.
            method:    a torchdiffeq method.

        Returns:
            (B,), the log-likelihood per event.

        Raises:
            NotImplementedError: the model has a latent token (``model_conf.edep_ae``) or a whitened E_dep token
                (``model_conf.edep_whiten``), whose Jacobian this would miss, or a frame of its own (``canon_sym``,
                ``dir_zoom``, ``energy_zoom``), which this does not enter.
        """
        self._refuse_unsupported_likelihood()
        ds_t, pdgids_idx = self._prep_solve(ds_t)
        x1 = torch.where(ds_t.am.full.unsqueeze(-1), ds_t.f.model_in, ds_t.f.in_cc)   # data; padding: incoming token
        with _field_sees_graph(self.model, after=False):
            _, log_ll = _ode_solver(self.model, method).compute_likelihood(
                x_1=x1, log_p0=log_p0,
                mask=ds_t.m.full, attn_mask=ds_t.am.full,
                pdgids=pdgids_idx, types=self.types_embd[:, :ds_t.am.full.shape[1]],
                step_size=step_size, method=method,
            )
        return log_ll

    # ---- plumbing -----------------------------------------------------------------------------------------------

    def _to_eval(self) -> None:
        """Puts a field that is in training mode in eval mode, and a schedule-free optimizer (legacy) with it."""
        if self.model.training:
            self.model.eval()
            self._opt_eval()

    def _prep_solve(
        self, ds_t: "DataStruct | tuple[Tensor, Tensor, Tensor]",
    ) -> tuple[DataStruct, Tensor]:
        """Returns the batch as a ``DataStruct`` and its tokens' species indices; puts the field in eval mode."""
        if not isinstance(ds_t, DataStruct):
            ds_t = DataStruct(*ds_t)
        self._to_eval()
        return ds_t, self.species_idx(ds_t.f.pdgids)

    def _ready_to_generate(self) -> None:
        """Puts the field in eval mode and compiles it once."""
        self._to_eval()
        self._compile_once(self.rc.odeint_conf)

    def _compile_once(self, cfg: dict) -> None:
        """Compiles the field, and with a zoom ``_leave_frame``, for generation on the first call
        (``odeint_conf.fwd_compile``).

        By default one dynamic graph serves every batch shape. ``compile_dynamic: false`` asks for a static graph per
        shape, which recompiles for every new number of rows.
        """
        if not cfg.get("fwd_compile", False) or is_compiled(self.model) or is_compiled(self.model.vf):
            return
        dynamic = cfg.get("compile_dynamic", True)
        if dynamic:
            dynamic_shape_attention()
        # ``reduce-overhead`` records a CUDA graph per distinct shape and keeps it: a dynamic graph uses the mode only
        # when ``compile_buckets`` bounds the numbers of rows. ROCm: no graphs (HIP graph replay segfaults, ROCm 7.2)
        self.model = torch.compile(self.model, dynamic=dynamic, mode="reduce-overhead"
                                   if (not dynamic or cfg.get("compile_buckets")) and not torch.version.hip else None)
        if self.rc.dir_zoom or self.rc.energy_zoom:   # the inverse zooms: ~100 small operations per token
            self._leave_frame = torch.compile(self._leave_frame, dynamic=True)
        len_b = resolve_len_buckets(cfg.get("len_buckets", "auto"), self.rc.max_seq_l)
        if len_b is not None and not dynamic:   # room for a static graph per (length bucket, compile bucket)
            torch._dynamo.config.recompile_limit += len(len_b) * max(1, len(cfg.get("compile_buckets") or ()))

    def _solve_as_configured(self, ds_t: DataStruct, base: Tensor, cfg: dict, rng) -> tuple[Tensor, Tensor]:
        """Solves from ``base`` as ``odeint_conf`` (``cfg``) says.

        ``split_size``, ``step_size``, ``method``, ``time_grid``, ``return_timesteps`` and ``compile_buckets`` (its
        ``buckets``) go to ``_solve``, and:

            return_base     no solve: the base itself, its E_dep token as a deposit
            amp             the autocast dtype of the solve, in place of the model's
            filter_pdgid    the tokens of every other species become NaN, their pdgid 0 (padding is left as it is)

        Returns:
            ``(sols, pdgids)``: the generated events (B, L, 7), NaN on padding, and the tokens' pdgids (B, L, 1).
        """
        pdgids = ds_t.f.pdgids
        am     = ds_t.am.full.unsqueeze(-1)
        if cfg.get("return_base", False):
            return torch.where(am, self._edep_whiten(base, ds_t, inverse=True), torch.nan), pdgids
        amp = amp_dtype(cfg["amp"]) if "amp" in cfg else self.rc.amp_dtype
        with contextlib.nullcontext() if amp is None else torch.autocast(base.device.type, dtype=amp):
            sols = self._solve_by_length(
                ds_t, base, rng=rng,
                split_size=cfg.get("split_size"),
                step_size=cfg.get("step_size", 0.04),
                method=cfg.get("method", "midpoint"),
                time_grid=cfg.get("time_grid"),
                return_intermediates=cfg.get("return_timesteps", False),
                # a dynamic graph still specialises on a 1-row batch: tile those to 2
                buckets=cfg.get("compile_buckets")
                or ((2,) if cfg.get("fwd_compile") and cfg.get("compile_dynamic", True) else None),
            )
        sols = sols.float().masked_fill_(~am, torch.nan)
        filter_pdgid = cfg.get("filter_pdgid")
        if filter_pdgid is not None:
            pdgids_idx = self.species_idx(pdgids)
            keep = torch.isin(pdgids_idx, self.convert_pdgids(filter_pdgid)) | (pdgids_idx == 0)
            sols.masked_fill_(~keep, torch.nan)
            pdgids = torch.where(keep, pdgids, 0)
        return sols, pdgids

    def _solve_by_length(self, ds_t: DataStruct, base: Tensor, rng=None, **kw) -> Tensor:
        """Solves the events in groups of similar length, each group trimmed to its length bucket.

        ``odeint_conf.len_buckets`` sets the buckets:

            "auto"    also when the key is absent: the buckets of ``resolve_len_buckets``, with neighbouring buckets
                      solved as one group wherever a solve of their own would cost more than the padding
                      (``cheapest_groups``)
            a list    these buckets, one solve for each that holds events
            None      one ``_solve`` at the batch's full length

        With ``odeint_conf.len_mode: pack`` (not with ``len_buckets: null``) the events of at most ``len_pack`` (default
        64) tokens are solved in rows of that many slots instead (``packing.Packer``, as in training), in pieces of at
        most ``GEN_SLOTS`` slots (``split_size`` rows if fewer). A piece takes every k-th event in length order: its
        short events fill the rows that its events of over ``len_pack / 2`` tokens leave half empty.

        ``base`` (B, L, 7) is the ``x_init`` of ``_solve``; ``rng`` and ``kw`` go to ``_solve`` too. Returns the
        solutions in the batch's order, padded back to its length ``L``.
        """
        L_max = ds_t.am.full.shape[1]
        cfg  = self.rc.odeint_conf                         # read per call: lego_eval sets it after construction
        spec = cfg.get("len_buckets", "auto")
        if spec is None:
            return self._solve(ds_t, x_init=base, rng=rng, **kw)
        lengths, order = ds_t.am.full.sum(1).sort()
        n = lengths.cpu()
        groups, a = [], 0                     # (events in length order, the length they are solved at, _solve's kw)
        if cfg.get("len_mode") == "pack":
            if self.rc.n_lat or self.model.vf.geom is not None or (cfg.get("fwd_compile") and (
                    not cfg.get("compile_dynamic", True) or cfg.get("compile_buckets"))):
                raise ValueError("odeint_conf.len_mode pack: packed rows hold no edep_ae latent and no geom_encoder "
                                 "tokens, and their shapes change from call to call, which a static or CUDA-graph "
                                 "compile (compile_dynamic: false, compile_buckets) recompiles or records anew.")
            L = min(cfg.get("len_pack", 64), L_max)
            a = int((n <= L).sum())                        # the events of at most L tokens lead the length order
            seq = n[:a].numpy() + self.model.vf.seq_delta
            slots = min(GEN_SLOTS, (kw.get("split_size") or GEN_SLOTS) * L)
            k = -(-ffd(seq, L)[2] * L // slots) if a else 0   # ffd's rows, not tokens: 33-token events fill rows half
            groups += [(slice(i, a, k), L, dict(model=Packer(self.model, seq[i::k], L, base.device), split_size=None,
                                                buckets=None)) for i in range(k)]
        if a < len(n):
            buckets = torch.tensor(resolve_len_buckets(spec, L_max), device="cpu")
            counts  = torch.bincount(torch.searchsorted(buckets, n[a:]), minlength=len(buckets))
            buckets, counts = buckets[counts > 0], counts[counts > 0]
            tops    = (cheapest_groups(counts, buckets, SOLVE_COST) if spec == "auto"
                       else torch.arange(len(buckets), device="cpu"))
            for L, b in zip(buckets[tops].tolist(), (a + counts.cumsum(0)[tops]).tolist()):
                groups.append((slice(a, b), L, {}))
                a = b
        ds_t, base = ds_t[order], base[order]
        sols, lats = [], []
        for ev, L, extra in groups:
            sol = self._solve(ds_t[ev].trim(L), x_init=base[ev, :L], rng=rng_sub(rng, order[ev]), **(kw | extra))
            sols.append(F.pad(sol, (0, 0, 0, L_max - L)))
            lats.append(self._edep_latents)
        back = torch.cat([order[ev] for ev, _, _ in groups]).argsort()
        if self.rc.n_lat:
            self._edep_latents = torch.cat(lats).index_select(0, back)
        return torch.cat(sols, dim=-3).index_select(-3, back)

    def _x_start(self, ds_t: DataStruct, x_init: Tensor | None, rng) -> Tensor:
        """Returns ``x_init``, or a sample of the base when it is None; padding holds the incoming token's values."""
        if x_init is None:
            x_init = self.gen_base_wrapper(ds_t, rng=rng)
        if x_init.shape == ds_t.f.model_in.shape:
            x_init = torch.where(ds_t.am.full.unsqueeze(-1), x_init, _F(x_init).in_p)
        return x_init

    def _z_start(self, x0: Tensor, rng) -> tuple:
        """Samples the latent's start ``z_0 ~ N(0, 1)`` (B, K) as ``(z_0,)``; ``()`` without ``model_conf.edep_ae``."""
        K = self.rc.n_lat
        if not K:
            return ()
        z_like = x0.new_empty(len(x0), K)   # (B, K), in x0's dtype and on its device
        return (normal_like(z_like, rng, LATENT, torch.arange(K)),)

    def _solve_in_chunks(self, ds_t: DataStruct, pdgids_idx: Tensor, x0: Tensor, z0: tuple, grid: Tensor,
                         step_size: float, method: str, return_intermediates: bool, split_size: int | None,
                         buckets: list[int] | None, model=None) -> Tensor:
        """Runs ``_steps`` (any other method: the legacy ODESolver) on chunks of the batch (``chunked``).

        The field sees ``x`` with its graph. The latent passes through ``chunked`` as extra tokens of the solution
        (``_pack_latent``); the final latent is left in ``self._edep_latents``.
        """
        def sample(x, mask, attn_mask, pdgids_idx, *z):
            # contiguous: a dynamic graph is guarded on the strides / offsets of the bucket and chunk views
            x, mask, attn_mask, pdgids_idx, *z = (a.contiguous() for a in (x, mask, attn_mask, pdgids_idx, *z))
            extras = dict(mask=mask, attn_mask=attn_mask, types=self.types_embd[:, :mask.shape[1]].contiguous(),
                          pdgids=pdgids_idx)
            if method not in _STEPPED: return odesolver_sample(self.model, x, grid, step_size, method,   # legacy
                                                               return_intermediates, z, **extras)
            out = self._steps(method, x, grid, return_intermediates, *z, model=model, **extras)
            return _pack_latent(*out) if z else out

        with _field_sees_graph(uncompiled(self.model)):
            sols = self.chunked(
                sample, x0, ds_t.m.full, ds_t.am.full, pdgids_idx, *z0,
                split_size=split_size, cat_dim=-3, buckets=buckets,
            )
        if z0:
            sols, z = _split_latent(sols, ds_t.am.full.shape[1], self.rc.n_lat)
            self._edep_latents = z if z.dim() == 2 else z[-1]  # with return_intermediates: the final state's
        return sols

    def _refuse_unsupported_likelihood(self) -> None:
        """Raises ``NotImplementedError`` for a model whose likelihood ``log_likelihood`` would get wrong."""
        if self.rc.n_lat:
            raise NotImplementedError("log_likelihood does not cover the model_conf.edep_ae latent token.")
        if self.rc.edep_whiten:
            raise NotImplementedError("log_likelihood under model_conf.edep_whiten would miss the whitening's Jacobian")
        if self.sym is not None or self.rc.dir_zoom or self.rc.energy_zoom:
            raise NotImplementedError("log_likelihood does not enter the flow's frame (canon_sym, dir_zoom, "
                                      "energy_zoom)")

    def chunked(self, fn, *tensors, split_size=None, dim=0, cat_dim=None, buckets=None):
        """Applies ``fn`` in chunks along ``dim`` and concatenates the results.

        Args:
            fn:         called on each chunk of ``tensors``.
            tensors:    split alike along ``dim``.
            split_size: the chunk size; None: one chunk.
            dim:        the axis to split.
            cat_dim:    the axis to concatenate along; None: ``dim``. ``-3`` is the batch axis of both a ``(B, L, C)``
                solution and a ``(T, B, L, C)`` intermediates stack.
            buckets:    batch sizes: every chunk is tiled up to the smallest one that holds it (a larger chunk runs as
                it is), which bounds the batch shapes a compiled ``fn`` sees.

        Returns:
            The concatenated results.
        """
        cat_dim = dim if cat_dim is None else cat_dim
        if split_size is None or split_size >= tensors[0].shape[dim]:
            return self._bucketed(fn, tensors, dim, cat_dim, buckets)
        out = [self._bucketed(fn, chunk, dim, cat_dim, buckets)
               for chunk in zip(*(t.split(split_size, dim) for t in tensors))]
        return torch.cat(out, dim=cat_dim)

    @staticmethod
    def _bucketed(fn, tensors, dim, cat_dim, buckets):
        """Applies ``fn`` to one chunk, tiled up to the smallest bucket that holds it; the result is cut back."""
        n = tensors[0].shape[dim]
        target = next((b for b in sorted(buckets or ()) if b >= n), None)
        if target is None or target == n:
            return fn(*tensors)
        # tile the chunk's own rows: valid inputs, discarded after the solve
        reps = -(-target // n)
        padded = [torch.cat([t] * reps, dim).narrow(dim, 0, target) for t in tensors]
        return fn(*padded).narrow(cat_dim, 0, n)


# ---- plumbing ------------------------------------------------------------------------------------------------------

def cheapest_groups(counts: Tensor, buckets: Tensor, solve_cost: int) -> Tensor:
    """Returns the buckets to solve at: the grouping of neighbouring buckets that costs the fewest tokens.

    ```
    cost = sum over groups ( solve_cost + L * n )       L: the group's longest bucket, n: its events
    ```

    A solve has a fixed cost whatever it holds, so a few short events are cheaper padded up to the next group than
    solved on their own.

    Args:
        counts:     (K,), the events per bucket, none empty.
        buckets:    (K,), their lengths, ascending.
        solve_cost: the fixed cost of a solve, in tokens.

    Returns:
        The index of each group's longest bucket, ascending. A group holds the buckets after the previous group's
        index, up to its own.
    """
    K, cum = len(counts), F.pad(counts.cumsum(0), (1, 0))
    best, start = torch.zeros(2, K + 1, dtype=torch.long, device=counts.device)
    for j in range(1, K + 1):   # the cheapest way to solve buckets 0 .. j-1 ends in a group start[j] .. j-1
        best[j], start[j] = (best[:j] + solve_cost + buckets[j - 1] * (cum[j] - cum[:j])).min(0)
    tops, j = [], K
    while j > 0:
        tops.append(j - 1)
        j = int(start[j])
    return torch.tensor(tops[::-1], device=counts.device)


def _time_grid(time_grid, step_size: float, method: str, reverse: bool, like: Tensor) -> Tensor:
    """Builds the solve's time grid: ``round(1 / step_size)`` equal steps over [0, 1], flipped for ``reverse``.

    An explicit ``time_grid`` (e.g. a YAML list) is used as given; ``reverse`` only flips the built one.
    """
    if time_grid is not None:
        return torch.as_tensor(time_grid, dtype=like.dtype, device=like.device)
    n    = max(round(1.0 / step_size), 1) if method in _STEPPED else 1   # an ODESolver method: the bare [0, 1]
    grid = torch.linspace(0.0, 1.0, n + 1, device=like.device, dtype=like.dtype)
    return grid.flip(0) if reverse else grid


def _as_returned(s: State, path: list, stacked: bool, latent: bool):
    """Returns the result of ``_steps``: the final state ``s``, or with ``stacked`` the stack of the states of ``path``.

    As ``x`` alone, or with ``latent`` as the pair ``(x, z)``.
    """
    if stacked:
        s = State(torch.stack([p.x for p in path]), torch.stack([p.z for p in path]))
    return tuple(s) if latent else s.x


def _pack_latent(x: Tensor, z: Tensor) -> Tensor:
    """Appends the latent ``z`` (..., B, K) to the state ``x`` (..., B, L, C) as ``ceil(K / C)`` extra tokens.

    One tensor then travels through ``chunked``; ``_split_latent`` undoes it.
    """
    K, C = z.shape[-1], x.shape[-1]
    R    = -(-K // C)
    return torch.cat((x, F.pad(z, (0, R * C - K)).unflatten(-1, (R, C))), dim=-2)


def _split_latent(sols: Tensor, L: int, K: int) -> tuple[Tensor, Tensor]:
    """Splits what ``_pack_latent`` joined into the state (..., B, L, C) and the latent (..., B, K)."""
    return sols[..., :L, :], sols[..., L:, :].flatten(-2)[..., :K]


def _on_every_state(f, sols: Tensor) -> Tensor:
    """Applies ``f`` to the state (B, L, C), or to every state of a ``return_timesteps`` stack (T, B, L, C)."""
    return torch.stack([f(x) for x in sols]) if sols.dim() == 4 else f(sols)


def _with_pdgids(sols: Tensor, pdgids: Tensor) -> Tensor:
    """Appends the pdgids as the last channel, on every ``return_timesteps`` state."""
    if sols.dim() == 4:
        pdgids = pdgids.unsqueeze(0).expand(sols.shape[0], -1, -1, -1)
    return torch.cat((sols, pdgids), dim=-1)


def _ode_solver(model, method: str) -> ODESolver:
    """Wraps ``model`` in flow_matching's ``ODESolver``; rk4 clones each velocity (CUDA graphs reuse the buffer)."""
    vm = (lambda *a, **kw: model(*a, **kw).clone()) if method == "rk4" else model
    return ODESolver(velocity_model=vm)


@contextlib.contextmanager
def _field_sees_graph(model, after: bool | None = None):
    """Sets ``model.no_detach`` for the block: the field sees ``x`` with its graph (inert under ``no_grad``).

    Afterwards the flag goes back to what it was, or to ``after`` when that is given.
    """
    old, model.no_detach = model.no_detach, True
    try:
        yield
    finally:
        model.no_detach = old if after is None else after
