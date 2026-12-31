"""The optimizer and its learning-rate schedule, built from ``opt_conf`` (``build_optimizer``).

```
opt              muon               BatchedMuon: Muon for the matrices, AdamW for every other parameter
                 schedulefree       legacy/optimizers.py

scheduler.cls    warmup_cosine      the recipe: a cosine to the run's last step
                 warmup_constant    the peak held: every checkpoint is usable; a run resumed with a cooldown anneals it
                 warmup_linear      a line to zero at the run's last step
```
"""

import functools
from collections import defaultdict

import torch
from pytorch_optimizer.optimizer.shampoo_utils import zero_power_via_newton_schulz_5
from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR, LinearLR, SequentialLR

from legofmt.legacy.optimizers import schedulefree_adamw

WARMUP_START = 1e-3   # a schedule's factor at step 0


# ---- the optimizer ---------------------------------------------------------------------------------------------------

def muon_lr_ratio(rows: int, cols: int, adjusted: bool) -> float:
    """Returns Muon's learning-rate ratio for a weight flattened to ``(rows, cols)``.

    ```
    ratio = sqrt(max(1, rows / cols))      adjusted (use_adjusted_lr): the original Muon's
          = 0.2 sqrt(max(rows, cols))      else: Moonlight's RMS matching
    ```

    Used for training weight matrices of every shape with one learning rate (``BatchedMuon._muon_update``).
    """
    if adjusted:
        return max(1.0, rows / cols) ** 0.5
    return 0.2 * max(rows, cols) ** 0.5


class BatchedMuon(torch.optim.Optimizer):
    """Muon for the ``use_muon`` groups, AdamW for the others: ``pytorch_optimizer.Muon`` in few kernel launches.

    ```
    p    = (1 - lr wd) p                                              wd = weight_decay; weight_decouple off: g += wd p

    Muon     buf = mu buf + (1 - mu) g                                mu = momentum
             upd = mu buf + (1 - mu) g                                nesterov off: upd = buf
             p   = p - lr ratio NS(upd)                               ratio = muon_lr_ratio

    AdamW    m   = b1 m + (1 - b1) g                                  b1, b2 = betas
             v   = b2 v + (1 - b2) g**2
             p   = p - lr sqrt(1 - b2**t) / (1 - b1**t) m / (sqrt(v) + eps)      at the group's step t
    ```

    ``NS`` takes ``upd`` as a matrix (rows, cols) and moves its singular values close to 1, by a few Newton-Schulz
    iterations.

    Launching kernels is what bounds a training step here. So every line is one ``torch._foreach`` call over a group's
    parameters, and ``NS`` one call over each stack of equal-shape matrices. The result equals the library's up to the
    bf16 rounding of the stacked ``NS`` (``tests/test_batched_muon.py``).
    """

    def __init__(
        self, params, lr=1e-3, momentum=0.95, nesterov=True, ns_steps=5,
        weight_decay=0.0, weight_decouple=True, use_adjusted_lr=False,
        adamw_lr=3e-4, adamw_betas=(0.9, 0.95), adamw_wd=0.0, adamw_eps=1e-10,
    ):
        muon = dict(lr=lr, momentum=momentum, nesterov=nesterov, ns_steps=ns_steps, weight_decay=weight_decay,
                    use_adjusted_lr=use_adjusted_lr, weight_decouple=weight_decouple)
        adamw = dict(lr=adamw_lr, betas=adamw_betas, eps=adamw_eps, weight_decay=adamw_wd,
                     weight_decouple=weight_decouple)
        for group in params:
            defaults = muon if group["use_muon"] else adamw
            group.update({**defaults, **group, "step": 0})   # its own values win, as in the library
        super().__init__(params, {})

    @torch.no_grad()
    def step(self, closure=None):
        """Applies one step to every parameter that has a gradient.

        Used for training the flow and the multiplicity models faster than the library's Muon does (Lightning).
        """
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            ps = [p for p in group["params"] if p.grad is not None]
            if not ps:
                continue
            grads  = [p.grad for p in ps]
            lr, wd = group["lr"], group["weight_decay"]
            group["step"] += 1
            if wd > 0 and group["weight_decouple"]:
                torch._foreach_mul_(ps, 1.0 - lr * wd)                 # p = (1 - lr wd) p
            elif wd > 0:
                torch._foreach_add_(grads, ps, alpha=wd)               # g = g + wd p
            if group["use_muon"]:
                self._muon_update(group, ps, grads)
            else:
                self._adamw_update(group, ps, grads)
        return loss

    def _muon_update(self, group, ps, grads) -> None:
        """Applies Muon to the weights ``ps`` of two or more dimensions. Part of ``step``."""
        lr, mu = group["lr"], group["momentum"]
        buf = self._state(ps, "momentum_buffer")
        torch._foreach_lerp_(buf, grads, 1.0 - mu)                     # buf = mu buf + (1 - mu) g
        upd = buf
        if group["nesterov"]:
            upd = torch._foreach_lerp(grads, buf, mu)                  # upd = mu buf + (1 - mu) g
        for shape, own_ps, ns in _orthogonalised_by_shape(ps, upd, group["ns_steps"]):
            ratio = muon_lr_ratio(*shape, group["use_adjusted_lr"])
            torch._foreach_add_(own_ps, ns, alpha=-lr * ratio)         # p   = p - lr ratio NS(upd)

    def _adamw_update(self, group, ps, grads) -> None:
        """Applies AdamW to the parameters ``ps`` (e.g. gates, biases, scales). Part of ``step``."""
        lr, (b1, b2), t = group["lr"], group["betas"], group["step"]
        m = self._state(ps, "exp_avg")
        v = self._state(ps, "exp_avg_sq")
        torch._foreach_lerp_(m, grads, 1.0 - b1)                       # m = b1 m + (1 - b1) g
        torch._foreach_mul_(v, b2)
        torch._foreach_addcmul_(v, grads, grads, value=1.0 - b2)       # v = b2 v + (1 - b2) g**2
        denom = torch._foreach_sqrt(v)
        torch._foreach_add_(denom, group["eps"])                       # denom = sqrt(v) + eps
        step_size = lr * (1.0 - b2 ** t) ** 0.5 / (1.0 - b1 ** t)
        torch._foreach_addcdiv_(ps, m, denom, value=-step_size)        # p = p - step_size m / denom

    def _state(self, ps, name):
        """Returns the state ``name`` of every parameter, zeros at its first step.

        Shared by ``_muon_update`` and ``_adamw_update``.
        """
        states = [self.state[p] for p in ps]
        for p, s in zip(ps, states):
            if name not in s:
                s[name] = torch.zeros_like(p)
        return [s[name] for s in states]


def muon_factory(params, no_decay=(), **kw):
    """Constructs a ``BatchedMuon`` with its parameter groups.

    ```
    Muon                     the weights with two or more dimensions
    AdamW                    the rest: orthogonalising a 1-D gate or log-variance would discard its magnitude
    AdamW, no weight decay   ``no_decay``, if there are any
    ```

    Used for training each kind of parameter with the update that suits it (``build_optimizer``).
    """
    params     = list(params)
    exempt_ids = {id(p) for p in no_decay}
    exempt     = [p for p in params if id(p) in exempt_ids]
    rest       = [p for p in params if id(p) not in exempt_ids]
    groups = [
        {"params": [p for p in rest if p.dim() >= 2], "use_muon": True},
        {"params": [p for p in rest if p.dim() <  2], "use_muon": False},
    ]
    if exempt:
        groups.append({"params": exempt, "use_muon": False, "weight_decay": 0.0})
    return BatchedMuon(groups, **kw)


# ---- the schedules: factors of the peak learning rate ----------------------------------------------------------------

def warmup_cosine(opt, total_steps, warmup_frac=0.05, eta_min=1e-6):
    """Constructs a linear warmup over ``warmup_frac`` of ``total_steps``, then a cosine to ``eta_min``.

    ``eta_min`` is a learning rate, the same for Muon and AdamW, not a factor of their peaks. ``total_steps`` must be an
    upper bound on the real step count: past it the cosine rises back toward the peak LR. A resumed run
    (``run.resume_ckpt``) keeps the length of the checkpoint's schedule, so it must not be made longer. With the other
    two schedules it can be: they take their arguments from the config.

    Used for letting the weights converge by the end of a training run (``build_optimizer``).
    """
    n = max(1, int(warmup_frac * total_steps))
    return SequentialLR(opt, milestones=[n], schedulers=[
        LinearLR(opt, start_factor=WARMUP_START, end_factor=1.0, total_iters=n),
        CosineAnnealingLR(opt, T_max=max(1, total_steps - n), eta_min=eta_min),
    ])


def warmup_constant(opt, total_steps=None, warmup_steps=2000, cooldown_start=None, cooldown_steps=0):
    """Constructs a linear warmup, then the peak held, and from ``cooldown_start`` on a cooldown to zero.

    ```
    factor(s) = the warmup                                              s < warmup_steps
              = 1                                                       s < cooldown_start (None: always)
              = 1 - sqrt(min(1, (s - cooldown_start) / cooldown_steps))
    ```

    This is warmup-stable-decay (arXiv:2405.18392). Without a cooldown a checkpoint is usable at any step (with
    ``run.ema_decay``). To anneal the checkpoint of step ``b``, resume it (``run.resume_ckpt``) in a run with
    ``cooldown_start: b``, ``cooldown_steps: c`` and ``run.max_steps: b + c``. ``LambdaLR`` leaves a plain function out
    of its state, so a resumed schedule takes these arguments from the config. ``total_steps``, which
    ``configure_optimizers`` sets for every schedule, is not used.

    Used for getting usable checkpoints all along one run, not only at its end (``build_optimizer``).
    """
    def factor(s):
        if s < warmup_steps:
            return _warmup(s, warmup_steps)
        if cooldown_start is None or s < cooldown_start:
            return 1.0
        cooled = min(1.0, (s - cooldown_start) / max(1, cooldown_steps))   # the share of the cooldown that is over
        return 1 - cooled ** 0.5
    return LambdaLR(opt, factor)


def warmup_linear(opt, total_steps, warmup_steps=2000):
    """Constructs a linear warmup, then a linear decay to zero at the run's last step (arXiv:2502.15938).

    ```
    factor(s) = the warmup                                              s < warmup_steps
              = (total_steps - s) / (total_steps - warmup_steps)
    ```

    Only the last checkpoint is annealed, so every training length needs a run of its own; with ``warmup_constant`` one
    run serves them all, as each of its checkpoints can be annealed by a resumed run. ``total_steps`` is the trainer's
    step count (``configure_optimizers`` sets it).

    Used for letting the weights converge by the end of a run, as an alternative to the cosine (``build_optimizer``).
    """
    def factor(s):
        if s < warmup_steps:
            return _warmup(s, warmup_steps)
        return max(0.0, (total_steps - s) / max(1, total_steps - warmup_steps))
    return LambdaLR(opt, factor)


def _warmup(s: int, warmup_steps: int) -> float:
    """Returns the warmup's factor at step ``s``: a line from ``WARMUP_START`` to 1 at ``warmup_steps``.

    Shared by ``warmup_constant`` and ``warmup_linear``.
    """
    return WARMUP_START + (1 - WARMUP_START) * s / warmup_steps


# ---- from the config -------------------------------------------------------------------------------------------------

OPTIMIZERS = {"muon": muon_factory, "schedulefree": schedulefree_adamw}   # schedulefree: legacy
SCHEDULERS = {"warmup_cosine": warmup_cosine, "warmup_constant": warmup_constant, "warmup_linear": warmup_linear}


def build_optimizer(params, opt_conf, no_decay=()):
    """Returns ``(optimizer, lr_scheduler)``: the schedule as Lightning's ``{"scheduler", "interval"}`` dict, or None.

    ```
    opt_conf    opt          a name in OPTIMIZERS
                scheduler    optional: {cls: a name in SCHEDULERS, interval ("step"), the schedule's arguments}
                ...          every other key: an argument of the optimizer
    ```

    Used for choosing the optimizer and the schedule by the config alone (``Trainable._init_optimizer``).
    """
    opt_args  = {**opt_conf}
    scheduler = opt_args.pop("scheduler", None)
    name      = opt_args.pop("opt")
    no_decay  = opt_args.pop("no_decay", no_decay)   # temporary: LEGOLtng and MultModel still put it in there
    if name == "muon":
        opt_args["no_decay"] = no_decay
    opt = OPTIMIZERS[name](params, **opt_args)
    if scheduler is None:
        return opt, None

    sched_args = {**scheduler}
    schedule   = SCHEDULERS[sched_args.pop("cls")]
    interval   = sched_args.pop("interval", "step")
    return opt, {"scheduler": schedule(opt, **sched_args), "interval": interval}


# ---- plumbing --------------------------------------------------------------------------------------------------------

def _orthogonalised_by_shape(ps, updates, ns_steps):
    """Orthogonalises the updates of the weights ``ps`` (``NS``), those of one shape as one stack.

    Yields ``(shape, weights, their orthogonalised updates)`` for each shape ``(rows, cols)``; a weight counts as the
    matrix (dim 0, the other dims).

    Part of ``BatchedMuon._muon_update``.
    """
    by_shape = defaultdict(lambda: ([], []))   # (weights, matrices) of each shape
    for p, u in zip(ps, updates):
        matrix = u.flatten(1)
        own_ps, matrices = by_shape[matrix.shape]
        own_ps.append(p)
        matrices.append(matrix)

    stacks        = [torch.stack(matrices) for _, matrices in by_shape.values()]
    newton_schulz = _newton_schulz_graph() if stacks[0].is_cuda else _newton_schulz
    for shape, ns in zip(by_shape, newton_schulz(stacks, ns_steps)):
        own_ps, _ = by_shape[shape]
        ns = ns.to(own_ps[0].dtype, memory_format=torch.contiguous_format)   # a tall stack's is a transposed view
        yield shape, own_ps, [matrix.view_as(p) for p, matrix in zip(own_ps, ns.unbind())]


def _newton_schulz(stacks, steps):
    """Orthogonalises every matrix of the ``stacks``, (n, rows, cols) each, by Newton-Schulz iterations in bf16.

    A wrapper around ``pytorch_optimizer``'s ``zero_power_via_newton_schulz_5``. Separate from
    ``_orthogonalised_by_shape`` only so that it can be compiled for the GPU (``_newton_schulz_graph``).
    """
    return [zero_power_via_newton_schulz_5(x, num_steps=steps) for x in stacks]


@functools.cache
def _newton_schulz_graph():
    """Returns ``_newton_schulz`` compiled to one CUDA graph: one launch for all stacks instead of ~25 for each.

    The graph's next call overwrites its results.

    Part of ``_orthogonalised_by_shape``. Cached, so that it is compiled only once: at the first CUDA step, so importing
    legofmt does not load inductor.
    """
    return torch.compile(_newton_schulz, dynamic=False, mode="reduce-overhead")
