"""Generation paths that are not the recipe's, kept so that older studies still run unchanged:

```
energy_balance     ``odeint_conf.energy_balance``: each event's kinetic balance closed after the flow
exit_consistency   ``odeint_conf.exit_consistency``: an outgoing momentum that points into its exit face mirrored
GenerateIn         the reverse direction: the incoming particle generated from the outgoing set (needs a
                   ``train_inverse`` multiplicity checkpoint)
```

``GenerateOut.__call__`` reaches the first two through ``add_absorbed`` and ``apply_corrections``, one line each;
``GenerateIn`` is a two-line class in ``main/generate.py`` around ``generate_in``. These functions take the generator
as an argument, so this module does not import ``main/generate.py``.
"""

import torch
import torch.nn.functional as F

from legofmt.data.struct import _F, DataStruct
from legofmt.legacy.mult_model import inverse_pid, inverse_tensors


def add_absorbed(gen, pt_mask: torch.Tensor, attn_mask: torch.Tensor, e_in: torch.Tensor,
                 pid_in: torch.Tensor) -> torch.Tensor:
    """Returns ``pt_mask`` plus the absorbed e+- / gamma events: without an outgoing particle (``energy_balance``).

    Such an event skips the flow like a pass-through event, and is returned as one: ``apply_corrections`` sets its
    deposit to the balance budget, whatever the flow generates. With an ``edep_ae`` nothing is added (the latents need
    the flow).

    ``pt_mask`` (B,) marks the events that skip the flow, ``attn_mask`` (B, L) the valid tokens; ``e_in`` [MeV] and
    ``pid_in`` are (B,), the incoming energy and pdgid.

    Used for generating events faster if the energy balance alone gives their deposit (``GenerateOut.__call__``).

    Raises:
        ValueError: ``energy_balance`` with ``model_conf.out_margin``: the balance reads the legacy log scale.
    """
    balance = gen.model.rc.solve_options.energy_balance
    if balance and gen.dp.out_margin:
        raise ValueError("odeint_conf.energy_balance decodes the outgoing energy on the legacy log scale: it does not "
                         "go with model_conf.out_margin")
    if not balance or gen.model.edep_ae is not None:
        return pt_mask
    em = (pid_in.abs() == 11) | (pid_in == 22)
    leaves_nothing = attn_mask[:, gen.n_prefix + 1:].sum(-1) == 0
    return pt_mask | (em & leaves_nothing & (gen.pen.to_scalar_e(e_in.double()) > 1e-6))


def apply_corrections(gen, sols: torch.Tensor, e_in: torch.Tensor, pid_in: torch.Tensor) -> None:
    """Applies ``odeint_conf.energy_balance``, then ``odeint_conf.exit_consistency``, to the samples ``sols`` in place.

    ``sols`` is (B, L, 8) with species indices; ``e_in`` and ``pid_in`` as in ``add_absorbed``.

    Used for keeping generated events physically possible in older studies (``GenerateOut.__call__``).
    """
    if gen.model.rc.solve_options.energy_balance:
        _balance_energy(sols, e_in, pid_in, gen.pen, gen.dp, gen.pdgids_of(_F(sols).out_p[..., -1]))
    if gen.model.rc.solve_options.exit_consistency:
        _exit_outward(sols)


def _balance_energy(sols: torch.Tensor, e_in: torch.Tensor, pid_in: torch.Tensor, pen, dp, pid: torch.Tensor) -> None:
    """Closes the kinetic balance in place: the outgoing energies change, in an absorbed e+- / gamma event the E_dep.

    ```
    balance   E_in = E_dep + sum E_out + 2 m_e (n_e+ out - n_e+ in)
    budget    sum E_out, as the balance gives it from the generated E_dep
    ```

    e+- / gamma in: every outgoing energy is scaled so that their sum is the budget; an absorbed event (nothing
    leaves) has its E_dep set to E_in, plus 2 m_e for an incoming e+. Hadron in: only a survivor changes, to the budget
    minus the other outgoing energies. A survivor is a leading outgoing particle of the incoming species that holds
    more than 90% of E_in, or has nothing but gammas / e+- beside it. Any other hadron event is a nuclear
    interaction, whose Geant4 balance is open (fragments, binding), and stays as generated.

    The second survivor rule is what a thick block needs, where a crossing proton or pion keeps less than 90%. The
    balance is only valid where the data's own balance closes (a 0.1 MeV cutoff, not 10 MeV), hence opt-in.

    ``sols`` is (B, L, 8), the samples; ``e_in`` [MeV] and ``pid_in`` are (B,), the incoming energy and pdgid; ``pid``
    (B, K) the outgoing slots' pdgids.

    Part of ``apply_corrections``, for the option ``odeint_conf.energy_balance``.
    """
    s = _F(sols)
    e = s.out_p[..., 0]                                               # (B, K): per outgoing slot
    e_in, pid_in = e_in.double()[:, None], pid_in[:, None]            # (B, 1): per event
    e_in_n = pen.to_scalar_e(e_in)
    live = (pid != 0) & e.isfinite()
    E = torch.where(live, pen.to_mev(e.double().nan_to_num(), e_in_n), 0.0)
    tot = E.sum(-1, keepdim=True)
    pair = 1.022 * ((live & (pid == -11)).sum(-1, keepdim=True) - (pid_in == -11).long())
    budget = (e_in - dp.denorm_edep_margin(s.edep.double(), e_in[:, 0], pid_in[:, 0])[:, None] - pair).clamp_min(0.0)
    em = ((pid_in.abs() == 11) | (pid_in == 22)) & (e_in_n > 1e-6)  # at the cutoff the log ratio is 0/0
    lead_e, lead = E.max(-1, keepdim=True)
    is_lead = F.one_hot(lead[:, 0], E.shape[-1]).bool()
    em_rest = ~(live & ~is_lead & (pid.abs() != 11) & (pid != 22)).any(-1, keepdim=True)  # no other hadron / ion out
    surv = ~em & (e_in_n > 1e-6) & (pid.gather(-1, lead) == pid_in) & ((lead_e > 0.9 * e_in) | em_rest)
    w = torch.where(em, E / tot, surv * is_lead)                    # each slot's share of the residual, budget - tot
    absorbed = (em & (tot == 0))[:, 0]                              # nothing leaves: the deposit is the budget
    budget_edep = dp.norm_edep_margin((e_in - pair)[:, 0], e_in[:, 0], pid_in[:, 0]).to(s.edep)
    s.edep.copy_(torch.where(absorbed, budget_edep, s.edep))
    e.copy_(torch.where(w > 0, 1 - pen.to_scalar_e(E + w * (budget - tot)) / e_in_n, e.double()))


def _exit_outward(sols: torch.Tensor) -> None:
    """Mirrors, in place, an outgoing momentum component that points into the face the particle exits through.

    The face is the one the exit position is on: the position channels hold the direction of x / cuboid_dim, whose
    dominant axis names it. Position and momentum are separate channels, so the flow can emit a particle that leaves
    through +z while moving in -z; Geant4 never does, and a chain hands such a particle to the next slab moving away
    from it.

    Part of ``apply_corrections``, for the option ``odeint_conf.exit_consistency``.
    """
    out = _F(sols).out_p
    u, m = out[..., 4:7], out[..., 1:4]
    ax = u.abs().nan_to_num(-1.0).argmax(-1, keepdim=True)
    mn = m.gather(-1, ax)
    flip = (mn * u.gather(-1, ax).sign() < 0) & (out[..., -1:] != 0)
    m.scatter_(-1, ax, torch.where(flip, -mn, mn))


@torch.no_grad()
def generate_in(gen, batch):
    """Generates the incoming particle of each event from its outgoing set.

    Used for finding out which incoming particle may have caused an event (``GenerateIn``).

    Args:
        gen:   the ``GenerateIn``.
        batch: a ``DataStruct`` or ``(f, m, am)``.

    Returns:
        The generated incoming tokens (B, 1, 8), pdgid last.
    """
    ds = DataStruct.of(batch)
    f = ds.f.full.clone()
    m = torch.zeros_like(ds.m.full)
    m[:, gen.n_prefix] = 1  # only the incoming token is generated
    ds = DataStruct(f, m, ds.am.full)
    conds = torch.column_stack([ds.f.cond(n) for n in gen.cond_names])
    pid_in_idx = inverse_pid(gen.gen_mult, *inverse_tensors(ds, conds, gen.ptypes))
    # The flow reads species indices (pdgid_is_idx): replace the PDG ids, which the multiplicity model read above.
    f[..., -1] = gen.model.convert_pdgids(f[..., -1]).to(f.dtype)
    f[:, gen.n_prefix, -1] = gen.model.convert_pdgids(gen.pdgid_in[pid_in_idx].to(f.dtype))
    sols, _, _ = gen.model(ds)
    sols[..., -1] = gen.model.pdgids_of(sols[..., -1]).to(sols.dtype)
    return _F(sols).in_p
