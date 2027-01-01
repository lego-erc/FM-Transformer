"""The optimizer and the data loaders of the LightningModules here, which get them from ``Trainable``.

The modules are the flow's (``LEGOLtng``) and the multiplicity models' (``MultModelLtng``, ``CountFlowLtng``).
"""

from torch.utils.data import DataLoader

from legofmt.data.load.loader import ShuffledBatchSampler, loader_seed, make_loader
from legofmt.legacy.optimizers import ScheduleFreeSwitch, opt_is_schedulefree
from legofmt.optimizers import build_optimizer


_UNKNOWN_STEPS = 1   # stands for a schedule's total_steps until configure_optimizers has it from the trainer


class Trainable(ScheduleFreeSwitch):
    """Gives a LightningModule its optimizer, learning-rate schedule and data loaders, as its config sets them.

    A mixin: it reads the model's ``rc``, its training events ``_train_ds`` and ``_no_decay()``, the parameters without
    weight decay.
    """

    _resumed_at = (0, 0)   # a resumed run: the epoch it starts in, the batches seen

    def _init_optimizer(self, params) -> None:
        """Sets the model's optimizer ``opt`` for ``params`` and its schedule ``_lr_sched``, as ``opt_conf`` asks.

        A wrapper around ``build_optimizer``, which returns the two (without ``opt_conf.scheduler`` no schedule: None).
        Shared by the models' ``__init__`` and ``configure_optimizers``.
        """
        if self.rc.opt_conf.get("scheduler"):
            self.rc.opt_conf["scheduler"].setdefault("total_steps", _UNKNOWN_STEPS)
        self._opt_params = list(params)
        self.opt, self._lr_sched = build_optimizer(self._opt_params, self.rc.opt_conf, self._no_decay())
        self._opt_is_sf = opt_is_schedulefree(self.opt)   # read by lego_eval

    def configure_optimizers(self):
        """Returns the optimizer for Lightning; with a schedule both are built again, on the trainer's step count.

        The trainer takes every epoch to be as long as the first, so shards of different sizes make the count inexact.

        Used for training with a learning-rate schedule that is exactly as long as the run (Lightning).
        """
        if self._lr_sched is None:
            return self.opt
        self.rc.opt_conf["scheduler"]["total_steps"] = int(self.trainer.estimated_stepping_batches)
        self._init_optimizer(self._opt_params)
        return {"optimizer": self.opt, "lr_scheduler": self._lr_sched}

    def on_fit_start(self) -> None:
        self._opt_train()   # legacy: schedule-free

    def on_fit_end(self) -> None:
        self._opt_eval()    # legacy: schedule-free

    def on_load_checkpoint(self, checkpoint: dict) -> None:
        """Stores where the run continues: the epoch, and the number of that epoch's batches it has already seen.

        ``_sampler_args`` hands it to the training sampler, which leaves those batches out; Lightning restores its own
        counters only.

        Used for continuing a stopped run on the events it has not seen yet (Lightning, ``LEGOLtng``).
        """
        if "loops" in checkpoint:
            self._resumed_at = _resume_position(checkpoint["loops"]["fit_loop"])

    def train_dataloader(self) -> DataLoader:
        """Returns the loader of the training batches, which ``_batch_sampler`` puts together.

        Used for training every model on its dataset in shuffled batches (Lightning).
        """
        return self._make_loader(self._train_ds, batch_sampler=self._batch_sampler())

    def _batch_sampler(self) -> ShuffledBatchSampler:
        """Returns the sampler of the run's training batches.

        Separate from ``train_dataloader`` so that ``LEGOLtng`` can override it.
        """
        return ShuffledBatchSampler(len(self._train_ds), self.rc.bs, **self._sampler_args())

    def _sampler_args(self) -> dict:
        """Returns what every sampler of training batches takes: the seed, the DDP rank, where the run was resumed.

        Shared by ``_batch_sampler`` and ``LEGOLtng._batch_sampler``.
        """
        trainer = self._trainer
        return {"seed":       loader_seed(self.rc.dl_conf),
                "rank":       trainer.global_rank if trainer else 0,
                "world_size": trainer.world_size if trainer else 1,
                "start":      self._resumed_at}

    def _make_loader(self, dataset, *, shuffle: bool = False, bs: int | None = None, batch_sampler=None,
                     persistent: bool = True) -> DataLoader:
        """Constructs a loader of ``dataset`` with the workers, seed and, unless given, batch size of the config.

        A wrapper around ``make_loader``, which does not know the config.

        Used for loading the training and validation events as the model's config says (e.g. ``train_dataloader``).
        """
        rc = self.rc
        return make_loader(dataset, bs=rc.bs if bs is None else bs, shuffle=shuffle, num_workers=rc.num_workers,
                           batch_sampler=batch_sampler, seed=loader_seed(rc.dl_conf), persistent=persistent)


def _resume_position(fit_loop: dict) -> tuple[int, int]:
    """Returns the epoch that a run resumes in and the number of its batches seen, from Lightning's ``fit_loop``.

    Part of ``Trainable.on_load_checkpoint``.
    """
    epochs_begun = fit_loop["epoch_progress"]["current"]["ready"]
    batches      = fit_loop["epoch_loop.batch_progress"]
    if batches["is_last_batch"]:
        return epochs_begun, 0
    return epochs_begun - 1, batches["current"]["ready"]
