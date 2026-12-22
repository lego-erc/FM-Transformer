"""Optimizer construction, and ``BatchedMuon``.

Both models' training steps are bound by kernel launches; ``BatchedMuon`` is ``pytorch_optimizer.Muon``'s update with
~5x fewer of them. The recipe is ``muon`` with the ``warmup_cosine`` schedule, or ``warmup_constant`` with cooldown
branches for annealed points along one run; schedule-free AdamW is :mod:`legofmt.legacy.optimizers`.
"""

import functools
from collections import defaultdict

import torch
from pytorch_optimizer.optimizer.shampoo_utils import zero_power_via_newton_schulz_5
from torch.optim.lr_scheduler import LambdaLR, LinearLR, CosineAnnealingLR, SequentialLR

from legofmt.legacy.optimizers import schedulefree_adamw


def muon_lr_ratio(rows: int, cols: int, adjusted: bool) -> float:
    """Returns Muon's learning-rate ratio for a weight flattened to ``(rows, cols)``.

    ```
    ratio = sqrt(max(1, rows / cols))      adjusted (use_adjusted_lr): the original Muon's
          = 0.2 sqrt(max(rows, cols))      else: Moonlight's RMS matching
    ```
    """
    return max(1.0, rows / cols) ** 0.5 if adjusted else 0.2 * max(rows, cols) ** 0.5


class BatchedMuon(torch.optim.Optimizer):
    """``pytorch_optimizer.Muon`` with its per-parameter Python loop batched.

    The update is the library's: Nesterov momentum and a Newton-Schulz orthogonalisation for the >=2-D weights, AdamW
    for the rest, and decoupled weight decay. The loop over parameters is replaced by ``torch._foreach`` ops and one
    Newton-Schulz call per group of equal-shape matrices: ~5x fewer kernel launches (flow 18 -> 4 ms, multiplicity
    model 16 -> 3 ms per step; both training steps are bound by kernel launches). The result equals the library's up
    to bf16 rounding in the batched Newton-Schulz (``tests/test_batched_muon.py``).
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
        for g in params:  # per-group keys win over the constructor defaults, as in the library
            for k, v in (muon if g["use_muon"] else adamw).items():
                g.setdefault(k, v)
            g["step"] = 0
        super().__init__(params, {})
        self._shape_groups = {}  # (group, its parameters with a gradient) -> [(indices, lr ratio)]: shapes are fixed

    @torch.no_grad()
    def step(self, closure=None):
        """Applies one step: the weight decay, then Muon to the ``use_muon`` groups and AdamW to the others.

        ```
        p *= 1 - lr wd      weight_decouple; else g += wd p
        ```
        """
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group, ps, grads in self._groups_with_grads():
            lr, wd = group["lr"], group["weight_decay"]
            group["step"] += 1
            if wd > 0 and group["weight_decouple"]:
                torch._foreach_mul_(ps, 1.0 - lr * wd)
            elif wd > 0:
                torch._foreach_add_(grads, ps, alpha=wd)
            if group["use_muon"]:
                self._muon_update(group, ps, grads, lr)
            else:
                self._adamw_update(group, ps, grads, lr)
        return loss

    def _muon_update(self, group, ps, grads, lr) -> None:
        """Updates a ``use_muon`` group's weights (>=2-D) with Muon.

        ```
        buf  = mu buf + (1 - mu) g
        upd  = mu buf + (1 - mu) g             nesterov; else upd = buf
        p   -= lr ratio NS(upd)                NS: Newton-Schulz orthogonalisation of upd as a (rows, cols) matrix
        ```

        ``mu`` is ``momentum``, ``ratio`` is ``muon_lr_ratio``. Each group of equal-shape matrices takes one NS call.
        """
        mu   = group["momentum"]
        bufs = self._state(ps, "momentum_buffer")
        torch._foreach_lerp_(bufs, grads, 1.0 - mu)                                  # buf
        upd  = torch._foreach_lerp(grads, bufs, mu) if group["nesterov"] else bufs    # upd
        shapes = self._groups_by_shape(group, ps)
        for (idx, ratio), ns in zip(shapes, _newton_schulz(upd, [idx for idx, _ in shapes], ps, group["ns_steps"])):
            torch._foreach_add_([ps[i] for i in idx], ns, alpha=-lr * ratio)            # p

    def _adamw_update(self, group, ps, grads, lr) -> None:
        """Updates the parameters below 2-D (gates, biases, scales) with AdamW.

        ```
        m   = b1 m + (1 - b1) g
        v   = b2 v + (1 - b2) g**2
        p  -= lr sqrt(1 - b2**t) / (1 - b1**t) m / (sqrt(v) + eps)
        ```

        ``(b1, b2)`` is ``betas``, ``t`` the group's step count.
        """
        b1, b2 = group["betas"]
        t = group["step"]
        m = self._state(ps, "exp_avg")
        v = self._state(ps, "exp_avg_sq")
        torch._foreach_lerp_(m, grads, 1.0 - b1)                   # m
        torch._foreach_mul_(v, b2)                                  # v
        torch._foreach_addcmul_(v, grads, grads, value=1.0 - b2)
        denom = torch._foreach_sqrt(v)                              # sqrt(v) + eps
        torch._foreach_add_(denom, group["eps"])
        torch._foreach_addcdiv_(ps, m, denom, value=-lr * (1.0 - b2 ** t) ** 0.5 / (1.0 - b1 ** t))   # p

    # ---- plumbing ------------------------------------------------------------------------------------------------

    def _groups_with_grads(self):
        """Yields ``(group, ps, grads)`` of every group with a gradient, ``ps`` its parameters that have one."""
        for group in self.param_groups:
            ps = [p for p in group["params"] if p.grad is not None]
            if ps:
                yield group, ps, [p.grad for p in ps]

    def _state(self, ps, name):
        """Returns the state ``name`` of every parameter, zeros at the first step."""
        for p in ps:
            if name not in self.state[p]:
                self.state[p][name] = torch.zeros_like(p)
        return [self.state[p][name] for p in ps]

    def _groups_by_shape(self, group, ps):
        """Returns the groups of equal-shape matrices among ``ps`` (indices), each with its ``muon_lr_ratio``.

        ``(rows, cols)`` is a weight flattened to ``(dim0, -1)``, as pytorch_optimizer's ``get_adjusted_lr`` does.
        """
        # keyed on the parameters with a gradient, not on the group alone: the indices point into ``ps``, which
        # leaves out parameters without a gradient, so freezing some after the first step (a pretrained head) would
        # otherwise index past the end
        key = (id(group), tuple(id(p) for p in ps))
        if key not in self._shape_groups:
            by_shape = defaultdict(list)
            for i, p in enumerate(ps):
                by_shape[(p.shape[0], p[0].numel())].append(i)
            self._shape_groups[key] = [
                (idx, muon_lr_ratio(r, c, group["use_adjusted_lr"])) for (r, c), idx in by_shape.items()
            ]
        return self._shape_groups[key]


def muon_factory(params, no_decay=(), **kw):
    """Constructs a ``BatchedMuon``: Muon for the weights with ``dim() >= 2``, AdamW for the rest; the parameters in
    ``no_decay`` get AdamW without weight decay, in a group of their own.

    1-D gates and log-variances must not be orthogonalised: that would discard their magnitude.
    """
    ps, nd = list(params), {id(p) for p in no_decay}
    rest, nd = [p for p in ps if id(p) not in nd], [p for p in ps if id(p) in nd]
    groups = [
        {"params": [p for p in rest if p.dim() >= 2], "use_muon": True},
        {"params": [p for p in rest if p.dim() <  2], "use_muon": False},
    ]
    if nd:
        groups.append({"params": nd, "use_muon": False, "weight_decay": 0.0})
    return BatchedMuon(groups, **kw)


def warmup_cosine(opt, total_steps, warmup_frac=0.05, eta_min=1e-6):
    """Constructs a linear warmup over ``warmup_frac`` of ``total_steps``, then a cosine to ``eta_min``.

    ``total_steps`` must be an upper bound on the real step count: past ``T_max`` the cosine rises back toward the peak
    LR. A resumed run (``run.resume_ckpt``) keeps the checkpoint's ``T_max``, so it must not be made longer: the other
    two schedules take their arguments from the config.
    """
    n = max(1, int(warmup_frac * total_steps))
    return SequentialLR(opt, milestones=[n], schedulers=[
        LinearLR(opt, start_factor=1e-3, end_factor=1.0, total_iters=n),
        CosineAnnealingLR(opt, T_max=total_steps - n, eta_min=eta_min),
    ])


def warmup_constant(opt, total_steps=None, warmup_steps=2000, cooldown_start=None, cooldown_steps=0):
    """Constructs a linear warmup over ``warmup_steps``, then the peak LR held; from ``cooldown_start`` on, a
    ``1 - sqrt`` cooldown to zero over ``cooldown_steps`` (warmup-stable-decay, arXiv:2405.18392).

    ```
    factor(s) = 1e-3 + (1 - 1e-3) s / warmup_steps              s < warmup_steps
              = 1                                                s < cooldown_start (None: always)
              = 1 - sqrt(min(1, (s - cooldown_start) / cooldown_steps))
    ```

    Without a cooldown a checkpoint is usable at any step (with ``run.ema_decay``); an annealed point is a branch that
    resumes (``run.resume_ckpt``) the checkpoint of step ``b`` with ``cooldown_start: b``. ``factor`` is a plain
    function, which ``LambdaLR`` leaves out of its state, so a resumed schedule takes these arguments from the config.
    ``total_steps`` is not used.
    """
    def factor(s):
        if s < warmup_steps:
            return 1e-3 + (1 - 1e-3) * s / warmup_steps
        if cooldown_start is None or s < cooldown_start:
            return 1.0
        return 1 - min(1.0, (s - cooldown_start) / max(1, cooldown_steps)) ** 0.5
    return LambdaLR(opt, factor)


def warmup_linear(opt, total_steps, warmup_steps=2000):
    """Constructs a linear warmup over ``warmup_steps``, then a linear decay to zero at the run's last step
    (decay-to-zero, arXiv:2502.15938).

    ```
    factor(s) = 1e-3 + (1 - 1e-3) s / warmup_steps              s < warmup_steps
              = (total_steps - s) / (total_steps - warmup_steps)
    ```

    Only the last checkpoint is annealed, so every training length is its own run (``warmup_constant`` branches them
    from one). ``total_steps`` is the trainer's exact step count (``configure_optimizers`` sets it).
    """
    def factor(s):
        if s < warmup_steps:
            return 1e-3 + (1 - 1e-3) * s / warmup_steps
        return max(0.0, (total_steps - s) / max(1, total_steps - warmup_steps))
    return LambdaLR(opt, factor)


OPTIMIZERS = {"muon": muon_factory, "schedulefree": schedulefree_adamw}   # schedulefree: legacy
SCHEDULERS = {"warmup_cosine": warmup_cosine, "warmup_constant": warmup_constant, "warmup_linear": warmup_linear}


def build_optimizer(params, opt_conf):
    """Returns ``(optimizer, lr_scheduler)``: the schedule as Lightning's ``{"scheduler", "interval"}`` dict, or None.

    ``opt_conf`` holds ``opt`` (a name in ``OPTIMIZERS``, or a factory), the optimizer's arguments, and optionally
    ``scheduler``: ``cls`` (a name in ``SCHEDULERS``, or a factory), ``interval`` (default ``step``) and its arguments.
    """
    cfg = {**opt_conf}
    sc = cfg.pop("scheduler", None)
    opt = _get(OPTIMIZERS, cfg.pop("opt"))(params, **cfg)
    if sc is None:
        return opt, None
    sc = {**sc}
    interval = sc.pop("interval", "step")
    return opt, {"scheduler": _get(SCHEDULERS, sc.pop("cls"))(opt, **sc), "interval": interval}


# ---- plumbing --------------------------------------------------------------------------------------------------------

def _get(reg, k):
    return reg[k] if isinstance(k, str) else k


def _ns_stacked(xs, steps):
    """Returns the Newton-Schulz orthogonalisation of each stack of equal-shape matrices in ``xs``."""
    return [zero_power_via_newton_schulz_5(x, num_steps=steps) for x in xs]


# every group in one CUDA graph; built at the first CUDA step, so importing legofmt does not load inductor
_NS_GRAPHED = functools.cache(lambda: torch.compile(_ns_stacked, dynamic=False, mode="reduce-overhead"))


def _newton_schulz(upd, groups, ps, steps):
    """Returns per group of equal-shape parameters (``groups``: their indices) NS(upd[i]) of each, in its shape and
    dtype.

    A group is one batched NS call; on CUDA all groups are one CUDA graph: one launch instead of ~25 per group.
    """
    xs   = [torch.stack([upd[i].flatten(1) for i in idx]) for idx in groups]
    outs = (_NS_GRAPHED() if xs[0].is_cuda else _ns_stacked)(xs, steps)
    # one cast per group; unbind/view are free
    return [[oi.reshape(ps[i].shape) for i, oi in zip(idx, o.contiguous().to(ps[idx[0]].dtype).unbind(0))]
            for idx, o in zip(groups, outs)]
