"""The flow's training and validation step (a ``LEGOLtng`` mixin).

One step, in the order ``_step`` runs it:

```
bucket     the batch cut to its length bucket and laid out in pieces or packed rows                cfm/bucketing.py
frame      the events in the canonical frame, their targets zoomed                                cfm/frame.py
ends       s_0 = (x_0, z_0): x_0 of the base, in training OT-coupled to x_1; z_0 ~ N(0, 1)        base/
           s_1 = (x_1, z_1): the data, E_dep in units of its prior; the encoded E_dep layers
path       t ~ sd3_time, time_shift;  s_t and its velocity u_t on the path from s_0 to s_1        cfm/path_sampler.py
loss       the cells of |v(s_t, t; 0) - u_t|**2, weighted                                         cfm/loss.py
flow map   the flow-map loss L_fm and its weight (psd_fac > 0)                                    cfm/flow_map.py
```

With ``psd_frac = q > 0`` a random share q of the events trains the flow map (``L_fm``) instead of the velocity, in the
same forward (Frans et al.; ``_joint_step``). Inverse events (``mask_conf.p_forward < 1``), the ``sm_norm`` time
distribution and reflow are ``legacy/train_step.py``. ``reduce_loss`` returns ``(total, logs)`` so that it runs
without a Trainer; ``LEGOLtngDirect`` (``legacy/direct.py``) reuses it.
"""

import torch
from torch import Tensor

from legofmt.base.ot_coupling import ot_couple
from legofmt.cfm.bucketing import cut_in_pieces
from legofmt.cfm.flow_map import flow_map_loss, longest_rung, map_loss, map_targets
from legofmt.cfm.loss import cell_names, kendall_total, loss_cells, with_flow_map
from legofmt.cfm.packing import PackedRows
from legofmt.cfm.path_sampler import Paths, sd3_time, time_shift
from legofmt.cfm.state import State, no_latent, upload
from legofmt.data.struct import DataStruct
from legofmt.legacy.train_step import reflow_coupling, sample_mask, sample_t_options, shift_overflow_targets
from legofmt.main.val_metrics import batch_metrics
from legofmt.metrics.events import UNSYNCED_PREFIXES
from legofmt.numerics import hold_above_


class TrainStep:
    """Training-step mixin for ``LEGOLtng``."""

    def _step(self, ds_t: DataStruct, _batch_idx: int | Tensor) -> Tensor:
        """Returns the loss of the batch ``ds_t`` (module docstring).

        In validation ``x_0`` is not coupled to the data: with ``ot_coupling`` the loss there is higher than in
        training, at the same weights.

        Used for training and validating the flow (``training_step``, ``validation_step``).
        """
        with torch.no_grad():
            paths    = self._paths(ds_t)
            t        = self._sample_t(paths.ds_t).unsqueeze(-1)
            s_t, u_t = self.ps.point(paths.s0, paths.s1, t)
        if self.training and self.rc.psd_fac > 0 and self.rc.psd_frac > 0:   # the share psd_frac trains the flow map
            return self._joint_step(paths, t, s_t, u_t)
        v = paths.field(s_t, t, d=torch.zeros_like(t))
        loss, logs = self.reduce_loss((v - u_t) ** 2, paths.ds_t)
        self._log_step(logs)

        l_fm = None
        if self.rc.psd_fac > 0 and self.global_step % self._flow_map_every == 0:
            l_fm = flow_map_loss(self, paths)
        return self._add_flow_map_term(loss, l_fm)

    def _joint_step(self, paths: Paths, t: Tensor, s_t: State, u_t: State) -> Tensor:
        """Returns a batch's loss with some events training the flow map and the others the velocity (``psd_frac``).

        ```
        mapped    a random share psd_frac of the events, picked on the CPU: they train the flow map (L_fm)
        matched   the others: they train the velocity (its loss cells)
        teacher   the mapped events' targets, on those events alone (map_targets)
        forward   once over every event, in the run's precision (bf16 under bf16-mixed; the teacher stays fp32): the
                  matched events at (s_t, t, d = 0), the mapped ones at (map_s, map_t, map_d)
        ```

        ``s_t`` is the state on the paths at ``t`` (B, 1), ``u_t`` their velocity there.

        Part of ``_step``, for ``psd_frac``.
        """
        n_mapped        = max(1, round(self.rc.psd_frac * len(t)))
        mapped, matched = torch.randperm(len(t)).split((n_mapped, len(t) - n_mapped))
        map_paths       = paths.subset(mapped)
        map_s, map_t, map_d, map_target = map_targets(self, map_paths)

        mapped, matched = upload(mapped, t.device), upload(matched, t.device)
        mixed_s = s_t.put(mapped, map_s)
        mixed_t = t.index_copy(0, mapped, map_t)
        mixed_d = torch.zeros_like(t).index_copy(0, mapped, map_d)
        v       = paths.field(mixed_s, mixed_t, d=mixed_d)

        # the velocity cells without the mapped events: the loss mask takes their tokens out, and the latent, which has
        # no mask, is cut to the matched rows
        sq         = (v - u_t) ** 2
        matched_sq = State(sq.x, sq.z[matched])
        matched_m  = paths.ds_t.m.full.index_fill(0, mapped, 0)
        loss, logs = self.reduce_loss(matched_sq, paths.ds_t.replace(m=matched_m))
        l_fm       = map_loss(self, v.at(mapped), map_target, map_paths.ds_t)
        self._log_step(logs)
        return self._add_flow_map_term(loss, l_fm)

    # ---- the batch and its paths -------------------------------------------------------------------------------------

    def _paths(self, ds_t: DataStruct) -> Paths:
        """Returns the batch's training paths, from a sample of the base to the data (module docstring).

        Part of ``_step``.
        """
        ds_t, layout = self._length_bucket(ds_t)
        if self.rc.inverse_events: ds_t = ds_t.replace(m=sample_mask(self, ds_t))   # legacy: inverse events
        if self.rc.overflow_delta > 0: ds_t = shift_overflow_targets(self, ds_t)    # legacy: overflow_delta

        data, _ = self.frame.enter(ds_t, zoom=True, aug=self.rc.sym_aug)
        x0      = self.gen_base_wrapper(data, all_forward=not self.rc.inverse_events)
        if self.rc.ot_coupling and self.training: x0 = ot_couple(x0, data, self.rc.manifold, self.rc.ot_coupling)
        z0, z1  = self._latent_ends(data, x0)
        if self.reflow_teacher is not None: data = reflow_coupling(self, data, x0)  # legacy: reflow

        whitened = self._whiten_edep_with_prior(data.f.full, data, prior_is_set=True)   # set when x0 was sampled
        target   = data.replace(f=whitened)
        x1       = target.f.model_in   # the tokens without the pdgid, as x0
        return Paths(target, State(x0, z0), State(x1, z1), self._field(target, layout))

    def _length_bucket(self, ds_t: DataStruct) -> tuple:
        """Cuts the batch to its length bucket; returns it and how its events are laid out for the field.

        The layout goes by ``dl_conf.len_mode`` (``cfm/bucketing.py``): ``Pieces`` with ``split``, which also sorts the
        events by length; ``PackedRows`` with ``pack``; else None, one event per row. A batch that ``len_split`` does
        not divide (an epoch's last one) is not split.

        Part of ``_paths``.
        """
        rc = self.rc
        if rc.len_buckets is None:
            return ds_t, None
        divides_evenly = rc.len_split > 1 and len(ds_t) % rc.len_split == 0
        if rc.len_mode == "split" and divides_evenly:
            return cut_in_pieces(ds_t, rc.len_split, rc.len_buckets)
        ds_t = ds_t.cut_to_bucket(rc.len_buckets)
        if rc.len_mode == "pack":
            _, row_length, _ = ds_t.f.full.shape   # below the bucket if the file is padded to less (val_conf.val_data)
            n_encoded        = ds_t.lengths + self.model.vf.seq_delta   # cond_pool makes the conditioning tokens one
            return ds_t, PackedRows(n_encoded, row_length, ds_t.f.full.device)
        return ds_t, None

    def _latent_ends(self, ds_t: DataStruct, x0: Tensor) -> tuple[Tensor, Tensor]:
        """Returns the edep_ae latent's ``(z_0, z_1)``, (B, K) each: noise, and the encoding of the true E_dep layers.

        Without an edep_ae both are the empty latent (``state.no_latent``). ``z_1`` takes the dtype of ``x0``.

        Part of ``_paths``.

        Raises:
            ValueError: the dataset has no per-layer E_dep.
        """
        if self.edep_ae is None:
            return no_latent(x0), no_latent(x0)
        if ds_t.edep_layers is None:
            raise ValueError("model_conf.edep_ae needs a dataset with per-layer E_dep (E_dep_layers).")
        z1 = self.edep_ae.encode(self.scales.denorm_edep_layer(ds_t.edep_layers).to(x0.dtype))
        return torch.randn_like(z1), z1

    def _sample_t(self, ds_t: DataStruct) -> Tensor:
        """Samples each event's time ``t``, (B,), with ``sd3_time``, shifted by ``time_shift``. Part of ``_step``."""
        if self.rc.t_dist == "sd3":
            u = torch.rand_like(ds_t.f.edep)   # one per event: E_dep is (B,)
            t = sd3_time(u, self.rc.t_dist_scale)
        else:
            t = sample_t_options(self, ds_t)   # legacy
        return time_shift(t, self.rc.t_dist_shift)

    # ---- the loss ----------------------------------------------------------------------------------------------------

    def reduce_loss(self, sq: State, ds_t: DataStruct) -> tuple[Tensor, dict]:
        """Reduces the squared velocity error ``sq`` to the loss by the model's loss weights; returns the logs with it.

        A wrapper around ``loss_cells`` and ``kendall_total`` (``cfm/loss.py``), which hold the formulas. The weights
        are the learned ones (``learned_loss_weights``) or 1. Shared by ``_step``, ``_joint_step`` and
        ``LEGOLtngDirect``.

        Returns:
            ``(total, logs)``: the loss, and the entries to log (``_loss_logs``; empty outside training).
        """
        cells = loss_cells(sq, ds_t, self.rc.edep_cell)
        if self.rc.learned_loss_weights:
            total = kendall_total(cells, hold_above_(self.lv, self.lv_floor))
        else:
            total = cells.sum()
        return total, (self._loss_logs(cells) if self.training else {})

    def _add_flow_map_term(self, loss: Tensor, l_fm: Tensor | None) -> Tensor:
        """Adds the flow-map term to the velocity loss ``loss``; with ``psd_fac`` 0 there is none.

        A wrapper around ``with_flow_map`` (``cfm/loss.py``), which holds the formula: gives it the term's learned
        log-variance, and logs the term. ``l_fm`` is the flow-map loss, or None on a step that does not evaluate it
        (``_flow_map_every``).

        Shared by ``_step`` and ``_joint_step``.
        """
        if self.rc.psd_fac <= 0:
            return loss
        log_var = loss.new_zeros(())
        if self.rc.learned_loss_weights:   # max_loss_weight_flow is lv_f's floor: the weight exp(-lv_f) <= exp(-floor)
            log_var = hold_above_(self.lv_flow, self.rc.max_loss_weight_flow).squeeze(0)
        if l_fm is not None:
            self._log_step(self._flow_map_logs(l_fm, log_var), every=self._flow_map_every)
        return with_flow_map(loss, l_fm, log_var, self.rc.psd_fac, self._flow_map_every)

    @property
    def _flow_map_every(self) -> int:
        """The steps from one flow-map loss to the next: ``psd_every`` in training, 1 in validation.

        Shared by ``_step`` and ``_add_flow_map_term``.
        """
        return self.rc.psd_every if self.training else 1

    # ---- Lightning's steps -------------------------------------------------------------------------------------------

    def training_step(self, batch: DataStruct, batch_idx: int | Tensor) -> Tensor:
        """Tells torch that a new step begins, and returns the batch's loss: a wrapper around ``_step``.

        The field's CUDA graphs may then reuse the memory of the last step's outputs (``scripts/train.py:
        compile_model``).

        Used for updating the flow's weights by the gradient of the loss (Lightning).
        """
        torch.compiler.cudagraph_mark_step_begin()
        return self._step(batch, batch_idx)

    @torch.no_grad()
    @torch.compiler.set_stance("force_eager")
    def validation_step(self, batch: DataStruct, batch_idx: int | Tensor) -> Tensor:
        """Computes the validation loss and the metrics (``main/val_metrics.py``).

        With ``val_conf.val_data`` a batch gets the same noise at every check (``_test_set_step``), and the training
        noise stays untouched; only a loader that starts anew (a sharded dataset, ``num_workers`` 0) takes a number from
        the CPU's generator. The field runs eager here: compiled, it would record CUDA graphs for every batch shape that
        validation brings, and keep their memory.

        Used for following during a run how good the generated events are (Lightning).
        """
        if self.test_set is None:
            loss = self._step(batch, batch_idx)
            for name, v in batch_metrics(self, batch).items():
                synced = not name.startswith(UNSYNCED_PREFIXES)
                self.log(name, v, on_epoch=True, sync_dist=synced, batch_size=len(batch))
        else:
            loss = self._test_set_step(batch, batch_idx)
        self.log("Validation Loss", loss, on_step=True, on_epoch=True, sync_dist=True, batch_size=len(batch))
        return loss

    def _test_set_step(self, batch: DataStruct, batch_idx: int | Tensor) -> Tensor:
        """Returns a ``test_set`` batch's loss and scores the batch, with the same noise at every check.

        The batch's number seeds torch's noise, and so the loss's; the noise of the generated events is keyed on the
        event (``score``).

        Part of ``validation_step``, for a run with a ``test_set``.
        """
        position = int(batch_idx) * self.trainer.world_size + self.global_rank   # its place among the check's batches
        batch_no = self.test_set.batch_no(position)
        with torch.random.fork_rng(devices=[self.device] if self.device.type == "cuda" else []):
            torch.manual_seed(batch_no)
            loss = self._step(batch, batch_idx)
            with torch.autocast(self.device.type, enabled=False):   # as GenerateOut, not in the trainer's
                self.test_set.score(self, batch, batch_no)
        return loss

    def on_validation_epoch_end(self) -> None:
        """Logs the ``test_set``'s metrics; the next check goes on with the batches after this one's.

        Used for scoring a whole test set over several short checks (Lightning).
        """
        if self.test_set is None:
            return
        self.log_dict(self.test_set.pooled(self.device), sync_dist=False)   # every rank holds the same pool
        if not self.trainer.sanity_checking:
            self.test_set.advance(self.trainer.num_val_batches[0] * self.trainer.world_size)

    # ---- plumbing ----------------------------------------------------------------------------------------------------

    def _loss_logs(self, cells: Tensor) -> dict[str, Tensor]:
        """Returns what a step logs of the loss cells, by log name.

        ```
        loss/<cell>              each cell unweighted, so that runs with different loss weights compare
        loss/raw                 the sum of the first three cells (energy, out_dir, out_pos)
        loss_weight/var_<cell>   each cell's learned variance exp(lv_c) (learned_loss_weights); <cell> without "out_"
        ```

        Part of ``reduce_loss``.
        """
        names = cell_names(self.rc)
        cells = cells.detach()
        logs  = {f"loss/{c}": L for c, L in zip(names, cells)}
        energy, out_dir, out_pos, *_ = cells
        logs["loss/raw"] = energy + out_dir + out_pos
        if self.rc.learned_loss_weights:
            var = torch.exp(self.lv.detach())
            logs.update({f"loss_weight/var_{c.removeprefix('out_')}": v for c, v in zip(names, var)})
        return logs

    def _flow_map_logs(self, l_fm: Tensor, log_var: Tensor) -> dict[str, Tensor]:
        """Returns what a step logs of the flow-map term, by log name.

        ```
        loss/psd               L_fm, unweighted
        loss_weight/var_flow   its learned variance exp(lv_f) (learned_loss_weights)
        flow_map/top_rung      k of the longest step 2**-k sampled now (psd_unlock)
        ```

        Part of ``_add_flow_map_term``.
        """
        logs = {"loss/psd": l_fm}
        if self.rc.learned_loss_weights:
            logs["loss_weight/var_flow"] = torch.exp(log_var.detach())
        if self.rc.psd_unlock > 0:
            logs["flow_map/top_rung"] = l_fm.new_full((), float(longest_rung(self)))   # no host-device sync
        return logs

    def _log_step(self, logs: dict[str, Tensor], every: int = 1) -> None:
        """Logs a training step's scalars if Lightning writes to the logger before the next ones, ``every`` steps later.

        A wrapper around ``self.log_dict``: every ``log_every_n_steps`` Lightning writes the last values it was given,
        so any other call would only cost CPU time. Outside training nothing is logged.

        Shared by ``_step``, ``_joint_step`` and ``_add_flow_map_term``.
        """
        trainer = self._trainer
        if not self.training or trainer is None:
            return
        step, n = self.global_step, trainer.log_every_n_steps
        writes  = (step + every) // n > step // n or trainer.should_stop   # n divides one of step + 1 .. step + every
        if writes:
            self.log_dict(logs, on_step=True, on_epoch=False)
