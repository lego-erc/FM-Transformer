"""The base head's network (``base_conf.base_head_lik``): an event's features -> the parameters of its prior."""

from contextlib import contextmanager

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from legofmt.base.base_dists import BaseParams


class BaseHead(nn.Module):
    """The base head: an MLP from an event's features to every parameter of its prior, every species embedded.

    ```
    e_s    = s emb                                   the incoming species' embedding; emb (n_cls, d), a row per species
    o      = [n, m emb]                              the outgoing set: n = log1p(its size), m = log1p(its count per
                                                     species), m emb the embeddings summed with those weights
    x      = [c, e_s, o]                             c = (E, chord, log t) standardised
    h(o)   = mish(l0 x + k0 outer(e_s, [c, o]))      the trunk; k0 holds a slope per input and embedding channel

    energy   (log_sm, log_q)_j      = (re mish(ge h(0))) emb_j + be_j    log of ``Energy``'s (s, q), outgoing species j
    E_dep    (mu, log_sig)          = rd mish(gd h(o))                   per event
    angles   (log_kappa, log_pw)_j  = (ra mish(ga h(o))) emb_j + ba_j    per outgoing species j
    ```

    A species enters through its embedding emb_j wherever it appears: as the incoming particle, in the outgoing set,
    and as the outgoing species a parameter is for. So rare species (heavy nuclei) share what the head learns from
    common ones, and one more species adds one embedding vector (and its offsets be_j, ba_j); a head with one-hot
    species (``legacy/base_nn.py``) grew with the square of their number.

    The energy group does not see the outgoing set: it reads the trunk with ``o`` set to zero, so the fit gives it
    the energy distribution marginalised over the outgoing set. The head is fitted by likelihood (``nn_fit.py``). It
    is an MLP because a transformer head had three times the seed spread at no better NLL. It runs at IEEE fp32
    whatever autocast and the matmul precision say: TF32 / bf16 moved E_dep's ``mu`` by up to 0.8 sigma (wsi16
    dataset).
    """

    def __init__(self, n_cls: int, hidden, sm0: float, kap0: float, emb: int = 32):
        super().__init__()
        trunk, group = hidden
        n_in = 3 + 1 + emb   # cont + out_set
        self.emb = nn.Parameter(torch.randn(n_cls, emb) * emb**-0.5)   # |emb_j| ~ 1, as a one-hot's
        self.l0 = nn.Linear(n_in + emb, trunk)
        self.k0 = nn.Linear(emb * n_in, trunk, bias=False)   # every input times every channel of e_s
        nn.init.uniform_(self.k0.weight, -n_in**-0.5, n_in**-0.5)   # fan-in n_in, as |e_s| ~ 1
        self.ge, self.gd, self.ga = (nn.Sequential(nn.Linear(trunk, group), nn.Mish()) for _ in range(3))
        self.re, self.ra = (nn.Linear(group, 2 * emb, bias=False) for _ in range(2))
        self.rd = nn.Linear(group, 2)
        # zero readouts, constant offsets: the head starts at s = sm0, kappa = kap0, q = pw = sig = 1 and mu = 0
        for r in (self.re, self.rd, self.ra):
            nn.init.zeros_(r.weight)
        nn.init.zeros_(self.rd.bias)
        self.be = nn.Parameter(torch.log(torch.tensor([[sm0], [1.0]])).repeat(1, n_cls))    # rows: log (s, q)
        self.ba = nn.Parameter(torch.log(torch.tensor([[kap0], [1.0]])).repeat(1, n_cls))   # rows: log (kappa, pw)
        self.register_buffer("mean", torch.zeros(3))
        self.register_buffer("std", torch.ones(3))   # both set on the training events; std = inf drops a constant input

    def forward(self, cont: Tensor, species: Tensor, out_set: Tensor) -> BaseParams:
        """Predicts the parameters of each event's prior.

        Args:
            cont:    (B, 3), ``(E, chord, log t)``, not yet standardised (``BaseDist._head_inputs``).
            species: (B, n_cls), the incoming species' one-hot.
            out_set: (B, 1 + n_cls), log1p of (the number of outgoing particles, their count per species).

        Returns:
            ``BaseParams``: the energy and angle parameters (B, n_cls), one column per outgoing species, and E_dep's
            (B,).
        """
        B = len(species)
        with ieee_fp32(), torch.autocast(cont.device.type, enabled=False):
            c, s, o = _seen_then_blind((cont - self.mean) / self.std, species, out_set)   # rows [B:]: o zeroed
            e_s = s @ self.emb
            o   = torch.cat((o[:, :1], o[:, 1:] @ self.emb), dim=-1)
            h   = F.mish(
                self.l0(torch.cat((c, e_s, o), dim=-1))
                + self.k0(_outer(e_s, torch.cat((c, o), dim=-1)))
            )
            energy = self.re(self.ge(h)).unflatten(-1, (2, -1)) @ self.emb.mT + self.be   # (2B, 2, n_cls)
            e_dep  = self.rd(self.gd(h))
            angles = self.ra(self.ga(h)).unflatten(-1, (2, -1)) @ self.emb.mT + self.ba

        log_sm, log_q     = energy[B:].unbind(1)   # the energy group: from the blind rows
        mu, log_sig       = e_dep[:B].unbind(-1)
        log_kappa, log_pw = angles[:B].unbind(1)
        return BaseParams(   # each parameter inside its distribution's range
            sm_scale = torch.exp(log_sm.clamp(-8, 8)),         # s      in [exp(-8), exp(8)]
            sm_pow   = torch.exp(log_q).clamp(0.25, 4.0),      # q      in [1/4, 4]
            kappa    = torch.exp(log_kappa).clamp(min=1e-3),   # kappa  >= 1e-3: a divisor in the sampler
            ang_pow  = torch.exp(log_pw).clamp(0.1, 10.0),     # pw     in [0.1, 10]
            edep_mu  = mu,
            edep_sig = torch.exp(log_sig),
        )


# ---- plumbing --------------------------------------------------------------------------------------------------------

@contextmanager
def ieee_fp32():
    """Runs float32 matmuls at full precision inside the block, whatever ``torch.set_float32_matmul_precision`` says."""
    prec = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(prec)


def _seen_then_blind(c: Tensor, s: Tensor, o: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Stacks the batch twice, the second copy with ``o`` zeroed, so that one pass computes ``h(o)`` and ``h(0)``."""
    return c.repeat(2, 1), s.repeat(2, 1), torch.cat((o, torch.zeros_like(o)))


def _outer(a: Tensor, b: Tensor) -> Tensor:
    """Computes the outer product of ``a`` and ``b`` per row, flattened: (B, i), (B, j) -> (B, i j)."""
    return (a.unsqueeze(-1) * b.unsqueeze(1)).flatten(1)
