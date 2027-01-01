"""``MultModelLtng`` and ``CountFlowLtng``: the multiplicity models that train, as LightningModules.

The loss is the model's (``losses``). Validation samples the counts of the validation events: the loss
saturates at the data's entropy while the sampled counts are still several percent off, so only a metric on sampled
counts shows the error.

```
n_gen(s), n_true(s)         the mean count per event of species s, sampled and in the data
val/n_out_ratio             sum_s n_gen(s) / sum_s n_true(s)
val/count_ratio/<pdgid>     n_gen(s) / n_true(s)        for every species with n_true(s) > val_conf.count_floor
val/count_mae               the mean of |n_gen(s) / n_true(s) - 1| over those species
```
"""

import lightning as ltng
import torch
from torch import Tensor

from legofmt.data.load.counts import MultBatch, MultDataset
from legofmt.data.load.loader import split_val
from legofmt.legacy.optimizers import default_schedulefree
from legofmt.multiplicity.count_flow import CountFlow, is_count_flow
from legofmt.multiplicity.model import MultModel
from legofmt.trainable import Trainable


class MultTraining(Trainable):
    """The Lightning hooks of a multiplicity model: the training step, validation, the data."""

    def __init__(self, full_config: dict):
        super().__init__(full_config)
        self._train_ds = self._val_ds = None   # setup loads them
        if self.rc.opt_conf is None:   # legacy
            self.opt, self._lr_sched = default_schedulefree(self.parameters(), self.rc.mm_conf), None
        else:
            self._init_optimizer(self.parameters())

    def training_step(self, batch: MultBatch, batch_idx) -> Tensor:
        """Returns the loss, the sum of the model's terms (``losses``), and logs it beside each of them.

        Unsynced: an all-reduce per step, only for logging, stalls DDP ranks.

        Used for fitting a multiplicity model to the counts in the data (Lightning).
        """
        terms = self.losses(batch)
        total = sum(terms.values())
        logs  = {f"loss/{k}": v.detach() for k, v in terms.items()}
        self.log_dict({"train_loss": total, **logs}, prog_bar=True, sync_dist=False)
        return total

    # ---- validation on sampled counts --------------------------------------------------------------------------------

    def on_validation_epoch_start(self) -> None:
        # per species: the sampled counts, the true counts and the number of events, summed
        self._val_sums = torch.zeros(3, self.rc.n_ptypes, device=self.device)

    @torch.no_grad()
    def validation_step(self, batch: MultBatch, batch_idx) -> None:
        """Samples the counts of the batch's events and adds them up per species, beside the true ones.

        ``force_eager`` keeps the shapes of the sampling (for ``MultModel`` one per species) out of the dynamo cache
        that holds the compiled training step. It runs in fp32, as in ``GenerateOut``: bf16's rounding of the count
        logits, which reach ~100, moves the mean counts by as much as the errors being tracked.

        A batch gets the same noise at every check, and the training noise stays untouched.

        Used for seeing errors in the generated counts that the loss does not show (Lightning).
        """
        in_tok, counts, pdgid_in_idx, *_ = batch   # a ``MultBatch``
        dev = in_tok.device
        with (torch.random.fork_rng(devices=[dev] if dev.type == "cuda" else []),
              torch.compiler.set_stance("force_eager"), torch.autocast(dev.type, enabled=False)):
            torch.manual_seed(int(batch_idx) + 2**32 * self.global_rank)
            pt_mask = self.sample_passthrough(in_tok, pdgid_in_idx)
            sampled = self(in_tok, pdgid_in_idx, pt_mask=pt_mask)
        self._val_sums[0] += sampled.sum(0)
        self._val_sums[1] += counts.sum(0)
        self._val_sums[2] += len(counts)

    def on_validation_epoch_end(self) -> None:
        """Logs the validation metrics (module docstring).

        Used for seeing which species a model generates too often or too rarely (Lightning).
        """
        sampled, true, n_events = self.trainer.strategy.reduce(self._val_sums, reduce_op="sum")
        n_gen  = sampled / n_events.clamp(min=1)
        n_true = true / n_events.clamp(min=1)
        # from the sums over all ranks, so that every rank logs the same species and the same values
        seen   = n_true > self.rc.val_conf.get("count_floor", 0.005)
        ratio  = n_gen[seen] / n_true[seen]
        pdgids = self.ptypes[seen].long().tolist()
        self.log_dict({
            "val/n_out_ratio": n_gen.sum() / n_true.sum().clamp(min=1e-9),
            "val/count_mae": torch.abs(ratio - 1).mean(),
            **{f"val/count_ratio/{pdgid}": r for pdgid, r in zip(pdgids, ratio)},
        }, sync_dist=False)

    # ---- data --------------------------------------------------------------------------------------------------------

    def setup(self, stage: str | None = None) -> None:
        """Loads the dataset once and splits off the validation events.

        Where resolving the config has read the dataset already (``rc.data``), that one is used.

        Used for training on the data and validating on events kept out of the training (Lightning).
        """
        if self._train_ds is None:
            data = MultDataset(self.rc.config) if self.rc.data is None else self.rc.data
            self._train_ds, self._val_ds = split_val(data, self.rc.val_conf)

    def val_dataloader(self):
        return self._make_loader(self._val_ds)


class MultModelLtng(MultTraining, MultModel, ltng.LightningModule):
    """A ``MultModel`` that trains."""


class CountFlowLtng(MultTraining, CountFlow, ltng.LightningModule):
    """A ``CountFlow`` that trains."""


def build_mult_ltng(full_config: dict) -> MultTraining:
    """Constructs the multiplicity model that ``mm_conf.kind`` names, as ``build_mult_model`` does, to be trained.

    Used for training either kind of multiplicity model with one script (e.g. ``scripts/train.py``).
    """
    return (CountFlowLtng if is_count_flow(full_config) else MultModelLtng)(full_config)
