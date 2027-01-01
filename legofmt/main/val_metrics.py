"""The flow's validation metrics: the events it generates against the true ones.

``batch_metrics`` compares one batch (val/mmd_*, val/w1_*, val/edep_*; ``metrics/events.py``). ``TestSetMetrics``
compares a whole test set (``val_conf.val_data``), a few batches per check, and adds the Wasserstein metric:

```
batches    each check reads the next limit_val_batches batches per GPU of the test set's scored events (no pass-through)
events     GenerateOut's: the flow, then generate.finish_flow; their noise keyed on the event, EventRNG(its row in the
           file, seed 0), all other noise seeded by the batch's number in the test set
mean       a metric is the mean over the batches scored so far, weighted by their events; a batch scored again counts
           with its latest result
MMD**2     unbiased, so it can be negative: generated event i (val/mmd2_particle: slot i) is not compared with true
           event i, whose conditions it shares (mmd2_paired). The mean, the std and the kernel's bandwidth are the true
           set's                                                                                 val/mmd2_*, val/w1_*
wass       once every batch has been scored, the Wasserstein metric (metrics/wasserstein.py), over all events and per
           incoming species                                                         val/wass/final, val/wass/joint
```
"""

import json
from pathlib import Path
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor

from legofmt.data.load.packed import EventView, load_dataset
from legofmt.data.struct import DataStruct, _F
from legofmt.main.generate import finish_flow
from legofmt.metrics.events import (
    KIN_NAMES, SPECIES_TAGS, SUMMARY_FEATURE_NAMES, compute_mmd, edep_by_species, edep_layer_metrics, event_summary,
    mmd2_paired, particle_kinematics, standardize, w1_per_feature,
)
from legofmt.metrics.wasserstein import Distances, Features, joined, wass_excess, wass_features, wass_null
from legofmt.numerics import ceil_div
from legofmt.rng import EventRNG


def batch_metrics(lego, ds_t: DataStruct) -> dict:
    """Generates the batch with the flow ``lego`` and returns its metrics by log name.

    It solves in the trainer's autocast, by ``odeint_conf``'s ``step_size``, ``method`` and length groups, and compares
    the tokens as the flow leaves them. ``TestSetMetrics`` generates as ``GenerateOut`` does, ``finish_flow`` included.

    Used for judging the flow by the events it generates, in a run without a test set (``TrainStep.validation_step``).
    """
    opt               = lego.rc.solve_options
    in_frame, changes = lego.frame.enter(ds_t)
    x1                = lego.solve(in_frame, step_size=opt.step_size, method=opt.method, groups=lego._groups(in_frame))
    return _token_metrics(lego, ds_t, made=lego.frame.leave(x1, changes))


class ScoredBatch(NamedTuple):
    """Holds what is kept of a scored batch, on the CPU: its metrics, and its events for the Wasserstein metric."""
    n:       int        # its number of events
    metrics: dict       # by log name
    true:    Features   # the true events, as the Wasserstein metric compares them
    made:    Features   # the generated ones
    pid_in:  Tensor     # (n,), the incoming PDG ids


class TestSetMetrics:
    """Holds the test set ``val_conf.val_data`` and the flow's metrics on it, gathered over several validation checks.

    Each check generates and scores the next few batches (``score``); ``pooled`` returns the metrics over all batches
    scored so far. It is the loader's batch sampler as well: iterating gives the test set's batches, beginning with the
    next check's first.

    Args:
        path:   the test set's directory.
        events: its events on the model's scale, without the pass-through events.
        bs:     the most events per batch.
    """

    def __init__(self, path: str, events: EventView, bs: int) -> None:
        meta = json.loads(Path(path, "meta.json").read_text())
        self.events   = events
        self.edep_mev = load_dataset(path).edep       # [MeV], the true ones; a token holds them only up to its cap
        self.cut      = meta["cutoff_mev"]            # the Wasserstein metric's cutoff [MeV]
        self.n_dec    = 4 if meta["max_energy"] > 1000 else 3   # and its number of E_in decades
        # as many as batches of bs need, but of equal size: the metrics of a last batch of one event would be NaN
        self.batches  = torch.arange(len(events)).tensor_split(ceil_div(len(events), bs))
        self.first_batch = 0                          # the number of the next check's first batch
        self._new:  dict[int, ScoredBatch] = {}       # this check's batches, by their number
        self._pool: dict[int, ScoredBatch] = {}       # each batch's latest result, by its number
        self._W_null: dict[str, Distances] = {}       # the distances between halves of the true events, by group

    # ---- the batches of a check --------------------------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.batches)

    def __iter__(self):
        return iter(self.batches[self.first_batch:] + self.batches[:self.first_batch])

    def batch_no(self, i: int) -> int:
        """Returns the number in the test set of a check's ``i``-th batch.

        Used for recognising a test batch when it comes back in a later check (e.g. ``TrainStep._test_set_step``).
        """
        return (self.first_batch + i) % len(self)

    def advance(self, n: int) -> None:
        """Lets the next check start ``n`` batches further on.

        Used for covering the whole test set with checks of a few batches (``TrainStep.on_validation_epoch_end``).
        """
        self.first_batch = self.batch_no(n)

    # ---- their metrics -----------------------------------------------------------------------------------------------

    def score(self, lego, ds_t: DataStruct, batch_no: int) -> None:
        """Generates the test set's batch ``ds_t`` with the flow ``lego`` and keeps its metrics for ``pooled``.

        ``batch_no`` is its number in the test set.

        Used for judging the flow by events as it will generate them after training (``TrainStep._test_set_step``).
        """
        rows     = self.events.idx[self.batches[batch_no]]   # in the test set's file
        e_in     = lego.scales.in_energy_mev(ds_t.f)
        pid_in   = lego.token_pdgids(ds_t.f.in_pid.long())
        absorbed = ~ds_t.am.out_p.any(-1)
        noise    = EventRNG(rows.to(e_in.device), seed=0)    # the same at every check
        made, *_ = lego._generate_batch(ds_t, rng=noise)
        finish_flow(made, e_in, pid_in, lego.rc.exclude_absorbed & absorbed, lego.scales)

        padded    = torch.where(ds_t.am.full.unsqueeze(-1), made, 0.0)   # made is NaN on the padding
        metrics   = _token_metrics(lego, ds_t, padded, for_test_set=True)
        edep_true = self.edep_mev[rows].to(e_in.device).double()
        edep_made = lego.scales.denorm_edep_margin(_F(made).edep.double(), e_in.double(), pid_in)
        self._new[batch_no] = ScoredBatch(
            n       = len(ds_t),
            metrics = {name: float(v) for name, v in metrics.items()},
            true    = self._features(lego, ds_t, ds_t.f, edep_true),
            made    = self._features(lego, ds_t, _F(made), edep_made),
            pid_in  = pid_in.to(torch.int32).cpu(),
        )

    def pooled(self, device) -> dict:
        """Returns the metrics over all batches of the test set scored so far, by log name.

        It first gathers this check's batches from every DDP rank; a batch scored before counts with its new result. A
        metric is the mean over the batches that have it, weighted by their events. Once every batch has been scored,
        the Wasserstein metric is added, computed on ``device``.

        Used for metrics that vary less by chance than those of a single check (``TrainStep.on_validation_epoch_end``).
        """
        for new in _gather_from_ranks(self._new):
            self._pool.update(new)
        self._new = {}
        batches    = [self._pool[no] for no in sorted(self._pool)]
        metrics    = _mean_over_events(batches)
        all_scored = len(batches) == len(self)
        if all_scored:
            metrics.update(self._wasserstein(batches, device))
        return metrics

    def _wasserstein(self, batches: list[ScoredBatch], device) -> dict:
        """Returns the Wasserstein metric (``wass_excess``) over all events and per incoming species, by log name.

        Part of ``pooled``.
        """
        made   = joined([b.made for b in batches], device)
        true   = joined([b.true for b in batches], device)
        pid_in = torch.cat([b.pid_in for b in batches]).to(device)

        groups = {"": torch.ones_like(pid_in, dtype=torch.bool)}
        for pid in pid_in.unique().tolist():
            groups[f"/{SPECIES_TAGS.get(pid, pid)}"] = pid_in == pid
        out = {}
        for tag, events in groups.items():
            if tag not in self._W_null:   # of the true events alone: the same at every check
                self._W_null[tag] = wass_null(true, events, self.n_dec)
            final, joint = wass_excess(made, true, events, self.n_dec, self._W_null[tag])
            out[f"val/wass/final{tag}"] = final.mean()
            out[f"val/wass/joint{tag}"] = joint.mean()
        return out

    def _features(self, lego, ds_t: DataStruct, tokens: _F, edep: Tensor) -> Features:
        """Returns the batch's true or generated ``tokens`` as the Wasserstein metric compares them, on the CPU.

        A wrapper around ``wass_features``: converts the energies to MeV and the species to PDG ids for it; ``edep`` is
        in MeV already.

        Part of ``score``.
        """
        e_in    = lego.scales.in_energy_mev(ds_t.f).double()
        pid_in  = lego.token_pdgids(ds_t.f.in_pid.long())
        pid_out = lego.token_pdgids(tokens.out_pid.nan_to_num(0.0).long())
        e_out   = lego.scales.denorm_out_energy(tokens.out_energy.double(), e_in.unsqueeze(-1), pid_in.unsqueeze(-1),
                                                pid_out)
        beam    = F.normalize(tokens.in_mom, dim=-1)
        feats   = wass_features(e_in, edep, beam, e_out, tokens.out_mom, tokens.out_pos, pid_out, ds_t.am.out_p,
                                self.cut, self.n_dec)
        return Features(*(v.cpu() for v in feats))


# ---- plumbing --------------------------------------------------------------------------------------------------------

def _token_metrics(lego, ds_t: DataStruct, made: Tensor, for_test_set: bool = False) -> dict:
    """Compares the generated tokens ``made`` (B, L, 7 or 8) with the batch's and returns the metrics, by log name.

    ``for_test_set``: the MMD and the W1 as ``TestSetMetrics`` has them (``_compare``).

    Shared by ``batch_metrics`` and ``TestSetMetrics.score``.
    """
    active  = ds_t.am.out_p
    pid_in  = lego.token_pdgids(ds_t.f.in_pid).long()
    pid_out = lego.token_pdgids(ds_t.f.out_pid)
    true    = ds_t.f
    made    = _F(made.clone())
    # held in [0, 1], as decoding holds them: with the legacy overflow_delta, a zero is generated as -overflow_delta
    made.out_energy.clamp_(0.0, 1.0)
    made.edep.clamp_(0.0, 1.0)

    out  = _compare("particle", KIN_NAMES,
                    particle_kinematics(made.out_cc)[active], particle_kinematics(true.out_cc)[active], for_test_set)
    out |= _compare("summary", SUMMARY_FEATURE_NAMES,
                    event_summary(made.out_cc, pid_out, active, made.edep),
                    event_summary(true.out_cc, pid_out, active, true.edep), for_test_set)
    out |= edep_by_species(made.edep, true.edep, pid_in, n_out=active.sum(-1))
    if lego.edep_ae is not None and ds_t.edep_layers is not None:
        out |= edep_layer_metrics(*_layers_mev(lego, ds_t, made.edep))
    return out


def _compare(tag: str, names: list, made: Tensor, true: Tensor, for_test_set: bool) -> dict:
    """Standardises the sets ``made`` and ``true`` and returns their MMD and the W1 of each feature, by log name.

    The mean and std are those of both together. ``for_test_set`` they are the true set's, and the MMD**2 takes the
    MMD's place, without the pairs (i, i), which have the same conditions (``mmd2_paired``).

    Part of ``_token_metrics``.
    """
    if for_test_set:
        true, made = standardize(true, made, by=true)
        out = {f"val/mmd2_{tag}": mmd2_paired(made, true)}
    else:
        true, made = standardize(true, made)
        out = {f"val/mmd_{tag}": compute_mmd(made, true)}
    for name, w1 in zip(names, w1_per_feature(made, true)):
        out[f"val/w1_{tag}/{name}"] = w1
    return out


def _layers_mev(lego, ds_t: DataStruct, edep: Tensor) -> tuple[Tensor, Tensor]:
    """Returns ``(generated, true)``, the E_dep layers [MeV], (B, n_layers) each.

    ``edep`` is the generated E_dep token (``Flow.sample_edep_layers``).

    Part of ``_token_metrics``.
    """
    made = lego.sample_edep_layers(edep, lego.scales.in_energy_mev(ds_t.f), lego.token_pdgids(ds_t.f.in_pid))
    true = lego.scales.denorm_edep_layer(ds_t.edep_layers.float())
    return made, true


def _mean_over_events(batches: list[ScoredBatch]) -> dict:
    """Returns each metric's mean over the batches that have it, weighted by their events, by log name.

    Part of ``TestSetMetrics.pooled``.
    """
    names = dict.fromkeys(name for b in batches for name in b.metrics)   # not every batch has every species
    means = {}
    for name in names:
        have        = [b for b in batches if name in b.metrics]
        n_events    = sum(b.n for b in have)
        means[name] = sum(b.n * b.metrics[name] for b in have) / n_events
    return means


def _gather_from_ranks(new: dict) -> list[dict]:
    """Returns the scored batches ``new`` of every DDP rank, one dict per rank.

    A wrapper around ``torch.distributed.all_gather_object``, for runs with and without DDP.

    Part of ``TestSetMetrics.pooled``.
    """
    if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
        return [new]
    every = [None] * torch.distributed.get_world_size()
    torch.distributed.all_gather_object(every, new)
    return every
