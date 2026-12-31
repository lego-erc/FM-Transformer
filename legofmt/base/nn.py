"""The base head's network (``base_conf.base_head_lik``): an event's features -> the parameters of its prior."""

from contextlib import contextmanager

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from legofmt.base.base_dists import BaseParams


class BaseHead(nn.Module):
    """The base head: an MLP from an event's features to every parameter of its prior, every species embedded.

    ```
    cont      = (E, chord, log thickness)    the continuous inputs, standardised
    incoming  = species emb                  the incoming species' embedding; emb (n_cls, d) holds a row per species
    outgoing  = [n, counts emb]              the outgoing set: n = log1p(its size), counts = log1p(its count per
                                             species), counts emb the embeddings summed with those weights

    h(outgoing) = mish(l0 [cont, incoming, outgoing] + k0 outer(incoming, [cont, outgoing]))
                                             the trunk; k0 holds a slope per input and embedding channel

    energy   (log_sm, log_q)_j      = (re mish(ge h(0))) emb_j + be_j           log of ``Energy``'s (s, q), per
                                                                                outgoing species j
    E_dep    (mu, log_sig)          = rd mish(gd h(outgoing))                   per event
    angles   (log_kappa, log_pw)_j  = (ra mish(ga h(outgoing))) emb_j + ba_j    per outgoing species j
    ```

    A species enters through its embedding emb_j wherever it appears: as the incoming particle, in the outgoing set,
    and as the outgoing species a parameter is for. So rare species (heavy nuclei) share what the head learns from
    common ones, and one more species adds one embedding vector and its offsets be_j, ba_j.

    The energy group does not see the outgoing set: it reads the trunk with ``outgoing`` set to zero, so the fit
    (``nn_fit.py``) gives it the energy distribution marginalised over the outgoing set.

    The head runs in IEEE fp32 whatever autocast and the matmul precision say: rounding in TF32 or bf16 moves E_dep's
    ``mu`` by a large part of its ``sig``.
    """

    def __init__(self, n_cls: int, hidden, sm0: float, kap0: float, d: int = 32):
        super().__init__()
        trunk, group       = hidden
        n_cont, n_outgoing = 3, 1 + d   # the channels of cont and of outgoing
        n_in               = n_cont + n_outgoing
        self.register_buffer("mean", torch.zeros(n_cont))
        self.register_buffer("std", torch.ones(n_cont))   # set on the training events; inf drops a constant input

        # the trunk: l0 reads every input, k0 every product of one with a channel of the incoming embedding
        self.emb = nn.Parameter(torch.randn(n_cls, d) * d**-0.5)   # |emb_j| ~ 1, as a one-hot's
        self.l0  = nn.Linear(n_in + d, trunk)
        self.k0  = nn.Linear(d * n_in, trunk, bias=False)
        # nn.Linear's own bound for n_in inputs: k0 reads each input d times, once per channel of ``incoming``, and as
        # |incoming| ~ 1 the d of them count as one input
        bound    = n_in**-0.5
        nn.init.uniform_(self.k0.weight, -bound, bound)

        # the three groups of parameters, e: energy, d: E_dep, a: angles; each a layer g and a read-out r
        self.ge, self.gd, self.ga = (nn.Sequential(nn.Linear(trunk, group), nn.Mish()) for _ in range(3))
        self.re, self.ra          = (nn.Linear(group, 2 * d, bias=False) for _ in range(2))
        self.rd                   = nn.Linear(group, 2)

        # zero read-outs, constant offsets: the head starts at s = sm0, kappa = kap0, q = pw = sig = 1 and mu = 0
        for readout in (self.re, self.rd, self.ra):
            nn.init.zeros_(readout.weight)
        nn.init.zeros_(self.rd.bias)
        self.be = nn.Parameter(torch.log(torch.tensor([[sm0], [1.0]])).repeat(1, n_cls))    # rows: log (s, q)
        self.ba = nn.Parameter(torch.log(torch.tensor([[kap0], [1.0]])).repeat(1, n_cls))   # rows: log (kappa, pw)

    def forward(self, cont: Tensor, species: Tensor, out_set: Tensor) -> BaseParams:
        """Predicts the parameters of each event's prior.

        Used for starting the flow close to the event that it has to generate (``BaseDist.run_base_head``).

        Args:
            cont:    (B, 3), ``(E, chord, log thickness)``, not yet standardised (``BaseDist._head_cont``).
            species: (B, n_cls), the incoming species' one-hot.
            out_set: (B, 1 + n_cls), log1p of (the number of outgoing particles, their count per species).

        Returns:
            ``BaseParams``: the energy and angle parameters (B, n_cls), one column per outgoing species, and E_dep's
            (B,).
        """
        with ieee_fp32(), torch.autocast(cont.device.type, enabled=False):
            n, counts   = out_set[:, :1], out_set[:, 1:]
            cont        = (cont - self.mean) / self.std
            incoming    = species @ self.emb
            outgoing    = torch.cat((n, counts @ self.emb), dim=-1)
            no_outgoing = torch.zeros_like(outgoing)
            h           = self._trunk(cont, incoming, outgoing)
            h_0         = self._trunk(cont, incoming, no_outgoing)

            energy = self.re(self.ge(h_0))
            edep   = self.rd(self.gd(h))
            angles = self.ra(self.ga(h))
            log_sm, log_q     = self._params_per_species(energy, self.be)
            mu, log_sig       = edep.unbind(-1)
            log_kappa, log_pw = self._params_per_species(angles, self.ba)

        return BaseParams(   # each parameter inside its distribution's range
            sm_scale = torch.exp(log_sm.clamp(-8, 8)),         # s      in [exp(-8), exp(8)]
            sm_pow   = torch.exp(log_q).clamp(0.25, 4.0),      # q      in [1/4, 4]
            kappa    = torch.exp(log_kappa).clamp(min=1e-3),   # kappa  >= 1e-3: a divisor in the sampler
            ang_pow  = torch.exp(log_pw).clamp(0.1, 10.0),     # pw     in [0.1, 10]
            edep_mu  = mu,
            edep_sig = torch.exp(log_sig),
        )

    def _trunk(self, cont: Tensor, incoming: Tensor, outgoing: Tensor) -> Tensor:
        """Runs the trunk that every parameter is read from: ``h(outgoing)`` of the class docstring, (B, trunk).

        Part of ``forward``, which runs it twice: with the outgoing particles and without them.
        """
        linear   = self.l0(torch.cat((cont, incoming, outgoing), dim=-1))
        bilinear = self.k0(_outer(incoming, torch.cat((cont, outgoing), dim=-1)))
        return F.mish(linear + bilinear)

    def _params_per_species(self, y: Tensor, offset: Tensor) -> tuple[Tensor, Tensor]:
        """Reads two parameters of every outgoing species j off ``y``: ``y emb_j + offset_j``, (B, n_cls) each.

        Part of ``forward``, for the energy and for the angles.
        """
        two_rows   = y.unflatten(-1, (2, -1))                # (B, 2, d), a row per parameter
        parameters = two_rows @ self.emb.mT + offset
        return parameters.unbind(1)


# ---- plumbing --------------------------------------------------------------------------------------------------------

@contextmanager
def ieee_fp32():
    """Runs float32 matmuls at full precision inside the block, whatever ``torch.set_float32_matmul_precision`` says.

    Used for keeping rounding errors from shifting the prior of the deposit (``BaseHead.forward``, ``pretrain_base``).
    """
    prec = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(prec)


def _outer(a: Tensor, b: Tensor) -> Tensor:
    """Computes the outer product of ``a`` and ``b`` per row, flattened: (B, i), (B, j) -> (B, i j).

    Part of ``BaseHead._trunk``.
    """
    return (a.unsqueeze(-1) * b.unsqueeze(1)).flatten(1)
