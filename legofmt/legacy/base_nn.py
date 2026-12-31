"""Base-distribution paths superseded by ``base_conf.base_head_lik`` (``base/interface.py``), kept so older
configs and checkpoints still run unchanged: the moment-matched MLP head and no learned head at all; and a
``base_head_lik`` head saved with one-hot species (``OneHotBaseHead``), from before the head embedded them.

``interface.build_base_head`` reaches ``build_legacy_base_head`` for every config without ``base_head_lik``, and
``OneHotBaseHead`` for a saved one-hot head. The functions of the moment head take the ``Flow``; ``BaseDist`` and
``base/nn_fit.py`` reach each of them in one line (``if not rc.base_head_lik``).
"""

from dataclasses import replace   # temporary, as ot_couple: for the last lines of this file

import torch
from torch import Tensor, nn

from legofmt.base.nn import BaseHead
from legofmt.base.ot_coupling import ot_couple
from legofmt.data.struct import DataStruct


class OneHotBaseHead(BaseHead):
    """The base head with one-hot species, as saved before the head embedded them.

    It runs ``BaseHead.forward`` on these layers, with a fixed ``emb``.

    ```
    emb      = the identity (n_cls, n_cls)    incoming = the one-hot, outgoing = [n, counts]: a channel per species
    be, ba   = 0                              the offsets are the biases of re and ra
    ```

    k0 grows with the square of the number of species (42M parameters for 405 species), which is why the production head
    embeds them. Such a head is only loaded, and frozen (``interface.build_base_head``): it takes no start values, and
    its layers are built as they were, so a seed gives the same noise after it.
    """

    def __init__(self, n_cls: int, hidden, *_):
        nn.Module.__init__(self)
        trunk, group = hidden
        n_in = 3 + 1 + n_cls   # cont + outgoing
        self.l0 = nn.Linear(n_in + n_cls, trunk)
        self.k0 = nn.Linear(n_cls * n_in, trunk, bias=False)
        nn.init.uniform_(self.k0.weight, -n_in**-0.5, n_in**-0.5)
        self.ge, self.gd, self.ga = (nn.Sequential(nn.Linear(trunk, group), nn.Mish()) for _ in range(3))
        self.re, self.rd, self.ra = nn.Linear(group, 2 * n_cls), nn.Linear(group, 2), nn.Linear(group, 2 * n_cls)
        self.be = self.ba = 0.0
        self.register_buffer("emb", torch.eye(n_cls), persistent=False)
        self.register_buffer("mean", torch.zeros(3))
        self.register_buffer("std", torch.ones(3))


def build_legacy_base_head(rc, gen_base) -> nn.Module | None:
    """Constructs the moment head, and checks that a config with ``edep_whiten`` gets one, as it needs the head's prior.

    A wrapper around ``_moment_head``, which constructs the head, or returns None for a config that gets none.

    A config gets a head when ``scale_dist`` is ``sm_norm``, ``cond_scalars`` hold Size and X0 (or Z and A), and it
    has a saved ``base_conf.base_head`` or ``base_pretrain_batches > 0``. A saved head whose layers match the config's
    is loaded and frozen; otherwise the head is fresh, for ``pretrain_moment_head`` to fit. ``Flow.__init__`` assigns
    a head as ``base_head`` and leaves the attribute unset for None: ``set_moment_prior`` and
    ``pretrain_base_if_needed`` test for it with ``hasattr``.

    Used for running old flows, whose prior comes from another network than today's (``build_base_head``).

    Args:
        rc:       the resolved config.
        gen_base: the sampler; a fresh head starts at its constants ``sm_scale`` and ``kappa``.

    Returns:
        The head (an ``nn.Sequential``), or None.

    Raises:
        ValueError: ``model_conf.edep_whiten`` without a head, a ``base_head_lik`` head in ``base_conf.base_head``, a
            saved head with more outputs than the config's, or one without the conditioning scalars Size and X0 (or Z
            and A).
    """
    head = _moment_head(rc, gen_base)
    if head is None and rc.edep_whiten:
        raise ValueError("model_conf.edep_whiten needs the base head's per-event E_dep prior (base_pretrain_"
                         "batches > 0 or a saved base_conf.base_head, scale_dist sm_norm, Z/A/Size conditioning).")
    return head


def _moment_head(rc, gen_base) -> nn.Module | None:
    """Constructs the moment head; None for a config that gets no head. Part of ``build_legacy_base_head``."""
    bc = rc.base_conf
    hs = bc.get("base_head")
    if hs is not None and "k0.weight" in hs:
        raise ValueError("base_conf.base_head holds a base_head_lik head; set base_conf.base_head_lik: true.")
    # The head's inputs (BaseDist._head_inputs) need Size and X0, or Z and A. Without them a saved head is an error, as
    # it would vanish silently; the base_pretrain_batches default alone gives no head.
    asked = hs is not None
    if not ((asked or rc.base_pretrain_batches > 0) and gen_base.scale_dist == "sm_norm"):
        return None
    if not ("Size" in rc.cond_scalars and ("X0" in rc.cond_scalars or {"Z", "A"} <= set(rc.cond_scalars))):
        if asked:
            raise ValueError(f"base_head needs the Size and X0 (or Z and A) conditioning scalars; "
                             f"got cond_scalars={rc.cond_scalars}.")
        return None

    n_in = 4 + len(rc.pdgids_template)
    if bc.get("base_head_nout", False):
        n_in += len(rc.pdgids_template) + 2
    n_ang = len(rc.pdgids_template) + 1 if bc.get("ang_species", False) else 1
    n_out = 3 + n_ang * (1 + int(bc.get("ang_shape", False)))
    dims = [n_in, *bc.get("base_head_hidden", [16])]  # hidden widths; the default 16 under-fits E_dep's prior
    head = nn.Sequential(*(m for a, b in zip(dims, dims[1:]) for m in (nn.Linear(a, b), nn.Mish())),
                         nn.Linear(dims[-1], n_out))
    with torch.no_grad():
        head[-1].weight.zero_()
        head[-1].bias.copy_(torch.tensor(
            [float(gen_base.sm_scale), 1.0, 1.0]
            + [float(gen_base.kappa)] * n_ang + [1.0] * (n_out - 3 - n_ang)).log())
        if hs is None or hs.keys() != head.state_dict().keys():
            return head  # nothing saved, or a head of another depth: a fresh one, at the sampler's constants
        if any(hs[k].shape != v.shape for k, v in head[:-1].state_dict().items()):
            return head   # base_head_nout / base_head_hidden changed since it was saved: a fresh head
        n_saved = len(hs[f"{len(head) - 1}.bias"])   # the saved head's outputs
        if n_saved < n_out:
            return head   # ang_shape / ang_species switched on since: fresh, not the saved one frozen at ang_pow = 1
        if n_saved > n_out:
            raise ValueError(f"base_conf.base_head has {n_saved} outputs, the config's head {n_out}: set base_conf."
                             "ang_shape and ang_species as in the run that fitted it.")
        head.load_state_dict(hs)
        head.requires_grad_(False)  # already fitted; the flow never trains the head
    return head


def run_moment_head(flow, ds_t: DataStruct):
    """Builds the moment head's input from the events of ``ds_t`` and runs it: returns every event's prior.

    The head reads ``[E, species one-hot, chord, log thickness]`` of the incoming particle and the cuboid
    (``BaseDist._head_inputs``). Under ``base_head_nout`` it also reads the outgoing set, which then conditions E_dep's
    ``(mu, sig)`` only; with ``ang_nout``, ``kappa`` and ``ang_pow`` too.

    Used for getting the prior of a flow whose config asks for this older head (``BaseDist.run_base_head``).

    Returns:
        ``(sm_scale, edep_mu, edep_sig, kappa, ang_pow, None)`` in the order of ``BaseParams``: ``sm_scale``
        (B, 1), E_dep's ``mu`` and ``sig`` (B,), ``kappa`` and ``ang_pow`` (B, 1), under ``ang_species``
        (B, n_cls). ``ang_pow`` is None without ``ang_shape``; the last entry is ``sm_pow``, which this head
        does not predict.
    """
    bc      = flow.rc.base_conf
    n_cls   = len(flow.pdgids_template) + 1
    cont, species, extra = flow._head_inputs(ds_t)
    x       = torch.cat((cont[:, :1], species, cont[:, 1:]), dim=-1)   # [E, species one-hot, chord, log thickness]
    if bc.get("base_head_nout", False):
        # E_dep (ang_nout: the angles too) from the pass with the outgoing set; the rest from the one with it zeroed
        both    = torch.cat((torch.cat((x, extra), -1), torch.cat((x, torch.zeros_like(extra)), -1)))
        with torch.autocast(x.device.type, enabled=False):  # fp32 as at inference and in pretraining
            out_e, out = flow.base_head(both).chunk(2)  # one forward for both passes
        ang     = out_e if bc.get("ang_nout", False) else out
        out     = torch.cat((out[..., :1], out_e[..., 1:3], ang[..., 3:]), dim=-1)
    else:
        with torch.autocast(x.device.type, enabled=False):
            out = flow.base_head(x)
    n_ang   = n_cls if bc.get("ang_species", False) else 1
    return (out[..., 0:1].exp(), out[..., 1], out[..., 2].exp(),
            out[..., 3:3 + n_ang].exp().clamp_min(1e-3),  # kappa: a divisor in the sampler
            out[..., 3 + n_ang:].exp().clamp(0.1, 10.0) if out.shape[-1] > 3 + n_ang else None, None)


def set_moment_prior(flow, ds_t) -> None:
    """Sets the sampler's parameters to this batch's prior from the moment head; without a head it sets nothing.

    ``kappa`` and ``ang_pow`` are one per event, under ``ang_species`` one per outgoing slot. While the head is
    being fitted (trainable, the field in training mode), the batch's moment loss is left in ``_base_head_loss``
    for ``pretrain_moment_head``, and the sampler gets detached values.

    Used for sampling every event of an old flow from its own prior, not all from one (``BaseDist._set_prior``).
    """
    if not hasattr(flow, "base_head"):
        return
    flow._base_head_loss = None
    fwd   = ds_t.m.is_forward
    learn = flow.model.training and next(flow.base_head.parameters()).requires_grad
    keep  = (lambda v: v.detach()) if learn else (lambda v: v)
    with torch.set_grad_enabled(learn or torch.is_grad_enabled()):
        s, mu, sig, kap, pw, _ = flow.run_base_head(ds_t)
        if kap.shape[-1] > 1:   # ang_species: one column per species -> one value per slot
            idx = flow.species_idx(ds_t.f.out_pid)
            kap = kap.gather(1, idx)
            pw  = None if pw is None else pw.gather(1, idx)
        if learn:
            flow._base_head_loss = moment_loss(flow, ds_t, fwd, s, mu, sig, kap, pw)
    flow.gen_base.sm_scale = keep(s)
    flow.gen_base.edep_mu  = keep(mu)
    flow.gen_base.edep_sig = keep(sig)
    flow.gen_base.kappa    = keep(kap)
    flow.gen_base.ang_pow  = None if pw is None else keep(pw)
    flow.gen_base.sm_pow   = 1.0


def moment_loss(flow, ds_t, fwd, s, mu, sig, kap, pw=None) -> Tensor:
    """Returns the moment head's loss on a batch: the prior's moments matched to the forward events' data.

    ```
    energy   (E_z[1 - tanh(|z| s)] - mean u) ** 2                          u: an outgoing slot's energy channel
    E_dep    log(sig) + (logit(E / e_dep_max) - mu) ** 2 / (2 sig ** 2)    the logit-normal NLL, events with E > 0
    angles   (E_z[w] - mean a) ** 2,   w = tanh(|z| / kappa) ** pw         a: the mean of a slot's momentum and
             + (E_z[w ** 2] - mean a ** 2) ** 2   with ``pw``                position angle to the incoming, / pi
    ```

    ``E_z`` is the mean over 100 quantile nodes of N(0, 1); ``mean`` runs over an event's outgoing slots (under
    ``ang_species`` every slot is matched on its own). The angle term needs ``tanh_theta`` and is weighted by
    ``base_conf.ang_weight``.

    ``fwd`` (B,) marks the forward events. ``s`` is (B, 1), ``mu`` and ``sig`` are (B,); ``kap`` is (B, 1) per
    event or (B, n_out) per outgoing slot, and ``pw`` has its shape or is None.

    Used for letting flows from old configs start close to the data (``set_moment_prior``).
    """
    z  = 2 ** 0.5 * torch.erfinv(torch.linspace(
        -0.995, 0.995, 100, device=s.device))  # N(0,1) quantile nodes
    v  = (ds_t.am.out_p & fwd.unsqueeze(-1)).float()
    n  = v.sum(-1).clamp(min=1)
    ev = (v.sum(-1) > 0).float()

    u_b = 1 - (z.abs() * s).tanh().mean(-1)
    u_t = (ds_t.f.out_cc[..., 0] * v).sum(-1) / n
    l_scale = ((u_b - u_t) ** 2 * ev).sum() / ev.sum().clamp(min=1)

    ed_t = ds_t.f.edep
    w    = fwd.float() * (ed_t > 0)
    ly   = torch.logit((ed_t.float() / flow.gen_base.e_dep_max).clamp(1e-4, 1 - 1e-4))
    l_edep = ((sig.log() + (ly - mu) ** 2 / (2 * sig ** 2))
              * w).sum() / w.sum().clamp(min=1)

    if not flow.gen_base.tanh_theta:
        return l_scale + l_edep

    tb   = (z.abs() / kap.unsqueeze(-1)).tanh()          # (B, 1, nodes) or (B, K, nodes) per slot
    if pw is not None:
        tb = tb.pow(pw.unsqueeze(-1))
    m1, m2 = tb.mean(-1), tb.square().mean(-1)
    u_i  = nn.functional.normalize(ds_t.f.in_cc[..., 0, 1:4], dim=-1).unsqueeze(1)
    p_i  = nn.functional.normalize(ds_t.f.in_cc[..., 0, 4:7], dim=-1).unsqueeze(1)
    a_m  = (ds_t.f.out_cc[..., 1:4] * u_i).sum(-1).clamp(-1, 1).acos()
    a_p  = (ds_t.f.out_cc[..., 4:7] * p_i).sum(-1).clamp(-1, 1).acos()
    ang  = (a_m + a_p) / 2 / torch.pi
    den  = ev.sum().clamp(min=1)
    if kap.shape[-1] > 1:   # per-slot prior: match each slot's own moments (ang_species)
        vs = v.sum().clamp(min=1)
        l_kappa = (((m1 - ang) ** 2) * v).sum() / vs
        if pw is not None:
            l_kappa = l_kappa + (((m2 - ang.square()) ** 2) * v).sum() / vs
    else:
        l_kappa = ((m1.squeeze(-1) - (ang * v).sum(-1) / n) ** 2 * ev).sum() / den
        if pw is not None:
            l_kappa = l_kappa + (
                (m2.squeeze(-1) - (ang.square() * v).sum(-1) / n) ** 2 * ev).sum() / den
    l_kappa = l_kappa * flow.rc.base_conf.get("ang_weight", 1.0)
    return l_scale + l_edep + l_kappa


def pretrain_moment_head(flow, batches, steps: int) -> float:
    """Fits the moment head alone on ``batches`` with Adam, then freezes it.

    Each batch goes through ``gen_base_wrapper``, whose ``_set_prior`` leaves the moment loss in ``_base_head_loss``.

    Used for giving the flow of an old config a prior that fits the data (``pretrain_base``).

    Args:
        batches: the training batches (``DataStruct``), one step each.
        steps:   the number of steps over which the learning rate cosine-anneals from 1e-2 to 1e-4.

    Returns:
        The last batch's moment loss; NaN if there was none.
    """
    opt          = torch.optim.Adam(flow.base_head.parameters(), lr=1e-2)
    sched        = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=1e-4)
    was_training = flow.model.training
    flow.model.train()
    last_loss = float("nan")
    try:
        for ds_t in batches:
            ds_t = flow.frame.zoomed(ds_t)
            opt.zero_grad()
            flow.gen_base_wrapper(ds_t)
            flow._base_head_loss.backward()
            opt.step()
            sched.step()
            last_loss = flow._base_head_loss.item()
    finally:
        flow.model.train(was_training)
    flow.base_head.requires_grad_(False)
    flow._base_head_loss = None
    return last_loss


# ---- temporary: old names that files still use until they change too -------------------------------------------------

class LegacyBaseDist:
    """What ``LEGOLtng`` and its training step, its solvers and ``scripts/train.py`` still expect of the base."""

    frame = property(lambda self: self)   # for ``frame.zoomed``: ``cfm/frame.py`` is not there yet

    def zoomed(self, ds_t):
        fwd, am = ds_t.m.is_forward, ds_t.am.full
        if self.rc.dir_zoom:    ds_t = ds_t.replace(f=self._zoom_dirs(ds_t.f.full, am, fwd, pdgids=ds_t.f.pdgids))
        if self.rc.energy_zoom: ds_t = ds_t.replace(f=self._zoom_energy(ds_t.f.full, am, fwd))
        return ds_t

    def gen_base_wrapper(self, ds_t, all_forward=False, rng=None):   # in training with the OT coupling
        ds_t = DataStruct.of(ds_t)
        x0   = super().gen_base_wrapper(ds_t, all_forward, rng)
        if self.rc.ot_coupling and self.model.training:
            x0 = ot_couple(x0.detach(), ds_t, self.rc.manifold, self.rc.ot_coupling)
        return x0

    def _pretrain_base_if_needed(self):
        from legofmt.base.nn_fit import pretrain_base_if_needed
        rc, self.rc = self.rc, replace(self.rc, ot_coupling=False)   # the fit needs no coupling
        try: pretrain_base_if_needed(self)
        finally: self.rc = rc

    def base_head_params(self, ds_t):
        return self.run_base_head(ds_t)

    def _edep_whiten(self, f, ds_t, inverse=False, drawn=False):
        return self._whiten_edep_with_prior(f, ds_t, inverse, prior_is_set=drawn)

    _draw_prior = property(lambda self: self._sample_prior, lambda self, f: setattr(self, "_sample_prior", f))
