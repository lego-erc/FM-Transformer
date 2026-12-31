"""The schedule-free optimizer, superseded by Muon with a warmup-cosine schedule (``legofmt/optimizers.py``).

Schedule-free AdamW keeps two weight sequences and must be told which one is live: ``opt.train()`` before a training
step, ``opt.eval()`` before any evaluation or checkpoint. ``ScheduleFreeSwitch`` is that switch for the LightningModules
(``trainable.py``); with any other optimizer it adds nothing to the methods it extends.
"""


def schedulefree_adamw(params, **kw):
    """Constructs schedule-free AdamW, importing its package only when called.

    A wrapper around ``schedulefree.AdamWScheduleFree``: ``OPTIMIZERS`` lists it by name, and only old configs ask for
    it, so only they import the package.

    Used for training with such a config (e.g. ``build_optimizer``).
    """
    from schedulefree import AdamWScheduleFree
    return AdamWScheduleFree(params, **kw)


def default_schedulefree(params, mm_conf: dict):
    """Constructs the optimizer of a multiplicity config without ``opt_conf``.

    Wraps ``schedulefree_adamw``: gives it ``mm_conf``'s ``lr``, ``weight_decay`` and ``warmup_steps``, and betas of
    (0.95, 0.999).

    Used for training multiplicity models from old configs (``MultTraining.__init__``).
    """
    return schedulefree_adamw(params, lr=mm_conf.get("lr", 1e-3), betas=(0.95, 0.999),
                              weight_decay=mm_conf.get("weight_decay", 0.0),
                              warmup_steps=mm_conf.get("warmup_steps", 0))


def opt_is_schedulefree(opt) -> bool:
    """Returns whether ``opt`` is schedule-free: it has the ``train()`` / ``eval()`` switch.

    Used for evaluating with the right weights, as a schedule-free optimizer keeps two sets
    (e.g. ``ScheduleFreeSwitch``).
    """
    return callable(getattr(opt, "train", None))


class ScheduleFreeSwitch:
    """The mixin that switches a schedule-free ``self.opt`` between training and eval mode.

    Eval mode is for Lightning's validation, after which the optimizer is back in training mode, and for generating
    (``_to_eval``).
    """

    def _opt_train(self) -> None:
        if opt_is_schedulefree(self.opt): self.opt.train()

    def _opt_eval(self) -> None:
        if opt_is_schedulefree(self.opt): self.opt.eval()

    def _to_eval(self) -> None:
        self._opt_eval()
        super()._to_eval()

    def on_validation_model_eval(self) -> None:
        super().on_validation_model_eval()
        self._opt_eval()

    def on_validation_model_train(self) -> None:
        super().on_validation_model_train()
        self._opt_train()
