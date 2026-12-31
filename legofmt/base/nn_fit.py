"""The base head's loss, and its fit: once, by likelihood, before the flow trains; from then on the head is frozen.

```
L        = L_energy + L_angles + L_edep                 one mean negative log-likelihood per distribution (``head_nll``)

L_energy = -mean log p_mix(u)                           over the outgoing slots with u > 0
L_angles = -mean (log p_mix(w_mom) + log p_mix(w_pos))  over the outgoing slots,   w = theta / pi
L_edep   = -mean log p(x),   x = logit(E / e_dep_max)   over the events with a deposit

p_mix(u) = (1 - eps) p(u) + eps                         p mixed with a uniform outlier; p_mix(w) alike
p_mix(w) = (1 - eps) P(W < W0) + eps W0                 at w < W0, an angle that the float32 cosine blurs
```

``p`` are the densities of ``base_dists.py``, their parameters the head's prediction for the event. What a fit adds to
them is here, with every number it uses: the outlier, the censored angles, float64 for ``u`` and ``w``, and data held
inside each density's open domain.

``pretrain_base`` is the fit: it needs a ``Flow`` and batches alone. ``pretrain_base_if_needed`` runs it once in a
training run: it takes the ``LEGOLtng`` (``main/modules.py``) and reads its ``trainer``, its training events
``_train_ds`` and their loader ``_make_loader``.
"""

from itertools import chain, islice, repeat

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from legofmt.base.base_dists import Angles, BaseParams, Edep, Energy
from legofmt.base.nn import ieee_fp32
from legofmt.data.struct import DataStruct
from legofmt.legacy.base_nn import pretrain_moment_head
from legofmt.numerics import masked_mean, safe_acos

_OUTLIER = 1e-3   # eps; without the outlier far-tail data dominates a fit
_W0      = 3e-4   # W0
# Where data is held, inside each density's open domain: u, w, and E / e_dep_max.
_U_RANGE = (1e-6, 1 - 1e-12)
_W_RANGE = (_W0, 1 - 1e-7)
_E_RANGE = (1e-4, 1 - 1e-4)


# ---- the loss --------------------------------------------------------------------------------------------------------

def head_nll(ds_t: DataStruct, prior: BaseParams, e_dep_max: float) -> Tensor:
    """Computes the head's loss: the mean NLL of the events' data under their prior.

    ``w_mom`` and ``w_pos`` are the angles between an outgoing particle's momentum or position and the incoming one's.
    The point mass at ``u = 0`` (an outgoing particle at its energy's cap or above) is left to the flow.

    Used for fitting the prior to the events of the dataset (``pretrain_base``).

    Args:
        ds_t:      the batch.
        prior:     the prior's parameters per outgoing slot (``BaseDist._prior_per_slot``).
        e_dep_max: the deposit's cap, the unit of ``E / e_dep_max``.

    Returns:
        (3,) float64: ``L_energy``, ``L_angles``, ``L_edep``.
    """
    f     = ds_t.f
    w_mom = angle_over_pi(f.out_mom, f.in_mom)
    w_pos = angle_over_pi(f.out_pos, f.in_pos)

    log_p_energy = energy_logp(prior.energy, f.out_energy)
    log_p_angles = angles_logp(prior.angles, w_mom) + angles_logp(prior.angles, w_pos)
    log_p_edep   = edep_logp(prior.edep, f.edep, e_dep_max)

    is_particle = ds_t.am.out_p
    below_cap   = is_particle & (f.out_energy > 0)
    has_deposit = f.edep > 0
    return -torch.stack((masked_mean(log_p_energy, below_cap),
                         masked_mean(log_p_angles, is_particle),
                         masked_mean(log_p_edep, has_deposit)))


def energy_logp(dist: Energy, u: Tensor, eps: float = _OUTLIER) -> Tensor:
    """Returns ``log p_mix(u)``, the log density as the fit scores it: ``dist`` mixed with the uniform outlier.

    Part of ``head_nll``: the negative mean of these is ``L_energy``.
    """
    u = u.double().clamp(*_U_RANGE)
    return _with_outlier(_float64(dist).log_density(u), eps)


def angles_logp(dist: Angles, w: Tensor, eps: float = _OUTLIER) -> Tensor:
    """Returns ``log p_mix(w)``, the log density as the fit scores it: with the outlier, and censored below ``W0``.

    Below ``W0`` the probability of [0, W0) takes the density's place: the float32 cosine of ``angle_over_pi`` blurs
    such an angle and rounds most below ~1e-4 to 0, where the density diverges for ``pw > 1``, so exact zeros would
    reward ever larger ``pw``.

    Part of ``head_nll``, for the momenta and for the positions: the negative mean of their sum is ``L_angles``.
    """
    w, dist        = w.double(), _float64(dist)
    log_density    = _with_outlier(dist.log_density(w.clamp(*_W_RANGE)), eps)
    p_below_W0     = dist.cdf(w.new_tensor(_W0))
    p_mix_below_W0 = (1 - eps) * p_below_W0 + eps * _W0   # the outlier is uniform: eps W0 of it is there
    return torch.where(w < _W0, torch.log(p_mix_below_W0), log_density)


def edep_logp(dist: Edep, edep: Tensor, e_dep_max: float) -> Tensor:
    """Returns ``log p(x)`` of the deposits ``edep``, ``x = logit(edep / e_dep_max)``.

    Part of ``head_nll``: the negative mean of these is ``L_edep``.
    """
    frac = (edep.float() / e_dep_max).clamp(*_E_RANGE)
    return dist.log_density(torch.logit(frac))


def angle_over_pi(dirs: Tensor, axis: Tensor) -> Tensor:
    """Computes ``w = theta / pi`` (B, n) of unit directions ``dirs`` (B, n, 3) about each event's ``axis`` (B, 3).

    Used for fitting the prior to the directions and exit points in the data (``head_nll``).
    """
    axis = F.normalize(axis, dim=-1).unsqueeze(1)
    return safe_acos((dirs * axis).sum(-1)) / torch.pi


def _with_outlier(log_p: Tensor, eps: float) -> Tensor:
    """Mixes the density ``p`` on (0, 1) with a uniform one: returns ``log((1 - eps) p + eps)``.

    Keeps a few extreme particles from dominating the fit. Shared by ``energy_logp`` and ``angles_logp``.
    """
    eps = log_p.new_tensor(eps)
    return torch.logaddexp(log_p + torch.log1p(-eps), torch.log(eps))


# ---- the fit ---------------------------------------------------------------------------------------------------------

def pretrain_base_if_needed(lego) -> None:
    """Runs the head's fit once in a training run: on one GPU, its weights then copied to the others and frozen.

    A wrapper around ``pretrain_base``, which fits the head to the batches it is given. Rank 0 standardises the head's
    ``cont`` inputs on the training events, fits the head on its device (``_standardise_and_fit``; the data
    stays on the CPU and is moved per batch) and broadcasts the weights; every rank ends with the head frozen. Nothing
    happens without a trainer, with ``base_pretrain_batches: 0``, or for a head that is frozen already (loaded from the
    config, or a resumed run). A legacy moment head is fitted the same way, on inputs that are not standardised.

    Used for giving every GPU of a run the same prior before its flow trains (``LEGOLtng.setup``).
    """
    if not hasattr(lego, "base_head"): return   # legacy: a config without a head
    head   = lego.base_head
    n      = lego.rc.base_pretrain_batches
    frozen = not next(head.parameters()).requires_grad
    if frozen or not n or lego._trainer is None:
        return
    strategy = lego.trainer.strategy
    if lego.trainer.is_global_zero:
        _standardise_and_fit(lego, n, strategy.root_device)
    weights = strategy.broadcast({k: v.cpu() for k, v in head.state_dict().items()}, src=0)
    head.load_state_dict(weights)
    head.requires_grad_(False)


def _standardise_and_fit(lego, n: int, dev) -> None:
    """Fits the head on ``n`` batches on ``dev``, its ``cont`` inputs standardised on the training events.

    The part of ``pretrain_base_if_needed`` that only rank 0 runs; the fit itself is ``pretrain_base``.
    """
    head = lego.base_head.to(dev)
    if lego.rc.base_head_lik:   # else legacy: a moment head takes its inputs as they are
        cont   = _cont_of_events(lego, dev)
        std    = cont.std(0)
        varies = std > 1e-6
        head.mean.copy_(cont.mean(0))
        head.std.copy_(torch.where(varies, std, torch.inf))   # inf: a constant input is dropped

    final = pretrain_base(lego, _reshuffled_batches(lego, n, dev), steps=n)
    head.cpu()
    print(f"base_head: pretrained on {n} batches (final loss {final:.4f}), frozen")


def pretrain_base(flow, batches, steps: int) -> float:
    """Fits the head of ``flow`` on ``batches``, one step of Adam each, then freezes it.

    The loss is ``L``, the gradient norm is clipped at 1. The head and its backward run in IEEE fp32, the densities of
    ``u`` and ``w`` in float64.

    Used for a prior that fits the data and does not change while the flow trains (``_standardise_and_fit``).

    Args:
        flow:    the ``Flow`` whose ``base_head`` is fitted.
        batches: the training batches (``DataStruct``).
        steps:   the length of the learning rate's schedule (``_lr_factor``).

    Returns:
        The last batch's loss; NaN if there was none.

    Raises:
        RuntimeError: a non-finite loss.
    """
    if not flow.rc.base_head_lik: return pretrain_moment_head(flow, batches, steps)   # legacy
    head  = flow.base_head
    opt   = torch.optim.Adam(head.parameters(), lr=3e-3)   # the peak
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: _lr_factor(k, steps))
    loss  = torch.tensor(torch.nan)
    with ieee_fp32():   # for the backward: the head's forward already pins fp32 itself
        for ds_t in batches:
            ds_t  = flow.frame.zoomed(ds_t)   # the zooms alone: the canonical frame changes no energy and no angle
            prior = flow._prior_per_slot(ds_t)
            loss  = head_nll(ds_t, prior, flow.gen_base.e_dep_max).sum().float()
            if not torch.isfinite(loss):   # never freeze a NaN prior into the flow
                raise RuntimeError(f"base_head_lik pretraining: non-finite loss {loss.item()}.")
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
            sched.step()
    head.requires_grad_(False)
    return loss.item()


def _lr_factor(k: int, steps: int) -> float:
    """Returns ``pretrain_base``'s learning-rate factor at step ``k``: a linear warmup times a cosine from 1 to 0.01."""
    warmup = min(1.0, (k + 1) / max(1, steps // 50))
    angle  = torch.tensor(torch.pi * min(k, steps) / steps)
    cosine = (1 + torch.cos(angle).item()) / 2   # from 1 down to 0
    return warmup * (0.01 + 0.99 * cosine)


# ---- plumbing --------------------------------------------------------------------------------------------------------

def _float64(dist):
    """Casts a distribution's parameters to float64.

    Keeps the fit accurate at extreme energies and angles. Shared by ``energy_logp`` and ``angles_logp``.
    """
    return type(dist)(*(v.double() for v in dist))


def _cont_of_events(lego, dev) -> Tensor:
    """Returns the head's ``cont`` inputs (n, 3) of every training event, one unshuffled pass on ``dev``.

    ``cont`` reads only an event's prefix and incoming token, so the events come without their outgoing tokens: with
    them, padded to the longest event, 2**17 events can take more than 10 GB.

    The first step of ``_standardise_and_fit``.
    """
    events = lego._train_ds.cut_after_incoming
    size   = 2**17
    cont   = []
    with torch.no_grad():
        for start in range(0, len(events), size):
            batch = events[start:start + size].to(dev)
            cont.append(lego._head_cont(batch.f))
    return torch.cat(cont)


def _reshuffled_batches(lego, n: int, dev):
    """Yields ``n`` training batches on ``dev``, one reshuffled epoch after another.

    Part of ``_standardise_and_fit``.
    """
    loader = lego._make_loader(lego._train_ds, shuffle=True, bs=lego.rc.base_pretrain_bs)
    epochs = chain.from_iterable(repeat(loader))
    return (b.to(dev) for b in islice(epochs, n))
