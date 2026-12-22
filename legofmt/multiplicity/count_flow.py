"""``CountFlow``: the multiplicity model as a flow on the counts (``mm_conf.kind: count_flow``).

It takes noise to the event's counts, all species at once; ``MultModel`` draws them one species after the other. The
incoming token, the pass-through flag, validation, data and optimizer are ``MultModel``'s.

```
classes        k = count_class(n)          of a count n: exact below 32, 16 classes per octave above
               g_k = log(1 + n)            its log-count, at the middle of the class
state          z_s = r g_k + eps_s         a noisy log-count per outgoing species s, k the class of n_s, eps_s ~ N(0, 1)
               r = signal(tau)             0 at tau = 0 (noise alone), unbounded towards tau = 1 (the counts)
evidence       E_sk = -(z_s - r g_k)^2 / 2     log N(z_s; r g_k, 1): what z_s alone says about its class, exact

network        h_in: the incoming token (MultModel's) + a linear map of sin, cos(2 pi 2^j e), e its energy scalar
               u_s = sum_k softmax_k(E_s)_k U_sk                          each species' token
               h_0, h_1 .. h_S = Encoder([h_in, u_1 .. u_S] | h_in + emb(tau))

counts         P(k_1 .. k_S | z) = sum_m pi_m prod_s P_m(k_s)             M event types m: a joint distribution
               pi        = softmax(h_0 A)
               P_m(k_s)  = softmax_k(f_msk + E_sk)                        the network adds what the others imply
               v_ms      = h_s (1 + a_ms) + b_ms                          a_ms, b_ms: linear in h_0, plus a table (m, s)
               f_msk     = v_ms W_sk + w_sk + alpha_ms g_k - softplus(beta_ms) g_k^2 / 2     alpha, beta: linear in v

loss           L = -mean_b log P(event b) / S
               log P(event) = log P(k | z_tau) + log Bernoulli(pass-through | sigmoid(pt_head(h_0 at tau = 0)))
                              the first term without the pass-through events the head covers, the second for the
                              species it covers (log_prob's terms)
               tau = 0 for a share AT_START of the events, else uniform. The second term needs tau = 0, where the
               network has seen no counts: every covered pass-through event trains there; of the other covered events
               those of the share do, with the weight 1 / AT_START
sampling       N = mm_conf.steps draws of all the counts, at tau_j = (j / N)^(3/2), j < N: a type m ~ pi, then every
               k_s ~ P_m; between two draws the state takes in the last one, with fresh noise (bayes_step):
                   z' = (r z + D g_k + D^(1/2) eps) / r',   D = r'^2 - r^2
               the last draw is the event's: n_s uniform in its class (a species' last class reaches up to 1/16 beyond
               count_max)
log P          log P(k | z at tau = 0) - sum_s log(counts in class k_s)   of a sample of N = 1: exact
```

With one step the noise says nothing, and the model is the mixture alone; each further step draws the counts again,
given a sharper view of the last draw. The number of steps is free at sampling. The Gaussian term in ``f`` lets the
distribution fall off away from its bulk: without it 1 event in ~10^4 drew hundreds of particles where Geant4 has a few.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from x_transformers import Encoder

from legofmt.compat import fp32_attention, needs_fp32_attention
from legofmt.multiplicity.model import DECODE_SLOTS, MultModel, bernoulli_log_prob, count_log_prob
from legofmt.rng import (COUNT, COUNT_BIN, COUNT_NOISE, EVENT_TYPE, SYM_COUNT, categorical, normal_like, rng_sub,
                         uniform_like)

AT_START = 0.25   # the share of the training events at tau = 0, where every sample starts
TAU_MAX  = 0.999  # the last training time: r = 300, where neighbouring classes are at least 9 standard deviations apart
N_FREQS  = 8      # the incoming energy's frequencies


def count_class(n: Tensor) -> Tensor:
    """Returns the class of the counts ``n``: ``n`` below 32, ``16 e + n // 2 ** e`` for ``n`` in [16, 32) 2 ** e."""
    e = (torch.frexp(n.float()).exponent - 5).clamp(min=0)
    return 16 * e + (n >> e)


def class_counts(k: Tensor) -> tuple[Tensor, Tensor]:
    """Returns the smallest count of the classes ``k`` and how many counts they hold."""
    e = (k // 16 - 1).clamp(min=0)
    return (k - 16 * e) << e, 1 << e


def signal(tau: Tensor) -> Tensor:
    """Returns ``r = 3 (tau / (1 - tau))^(2/3)``.

    Equal steps in ``tau`` decide about equal shares of the counts' information: none against one particle at
    ``tau`` ~ 1/2, where ``r log 2`` is two standard deviations of the noise, neighbouring large counts last.
    """
    return 3 * (tau / (1 - tau)) ** (2 / 3)


def evidence(z: Tensor, r: Tensor, g: Tensor) -> Tensor:
    """Returns ``log N(z_s; r g_k, 1)`` up to a constant, (B, S, V), of the states ``z`` (B, S)."""
    return -(z.unsqueeze(-1) - r.unsqueeze(-1) * g) ** 2 / 2


def bayes_step(z: Tensor, r: Tensor, r_next: Tensor, g: Tensor, eps: Tensor) -> Tensor:
    """Returns the state at ``r_next`` from ``z`` at ``r``, for the log-counts ``g`` and new noise ``eps``.

    ``r z = r^2 g + r eps'`` is a Brownian motion with drift ``g`` in the time ``r^2``: this is its next increment.
    """
    D = r_next ** 2 - r ** 2
    return (r * z + D * g + D ** 0.5 * eps) / r_next


class CountNet(nn.Module):
    """The network of ``CountFlow`` (module docstring): from the state to the counts' joint distribution.

    Args:
        rc:        the resolved config.
        n_classes: (S,), the classes each species can take; the others have probability 0.
    """

    def __init__(self, rc, n_classes: Tensor):
        super().__init__()
        # one class more than any species can take, so that a larger count has a class too: an impossible one
        S, h, M, V = len(n_classes), rc.h_dim, rc.event_types, int(n_classes.max()) + 1
        low, width = class_counts(torch.arange(V))
        self.register_buffer("g", torch.log1p(low + (width - 1) / 2), persistent=False)                    # g_k
        self.register_buffer("possible", torch.arange(V) < n_classes.unsqueeze(-1), persistent=False)      # (S, V)
        # the species in two groups, so that those with few counts do not cost V classes each
        self.register_buffer("few", (n_classes < 32).nonzero().squeeze(-1), persistent=False)
        self.register_buffer("many", (n_classes >= 32).nonzero().squeeze(-1), persistent=False)
        self.register_buffer("freqs", h * 1e-4 ** (torch.arange(h // 2) / (h // 2)), persistent=False)     # emb(tau)

        # the adaptive norms bring in the time and the incoming particle
        self.trunk = Encoder(dim=h, depth=rc.n_layers, heads=rc.n_heads, attn_dropout=rc.dropout, ff_dropout=rc.dropout,
                             dim_condition=h, **{"use_adaptive_rmsnorm": True, **rc.model_args})
        if needs_fp32_attention(rc.model_args):
            fp32_attention(self.trunk)
        self.count_in  = nn.Parameter(torch.randn(S, V, h) / h ** 0.5)       # U
        self.type_out  = nn.Linear(h, M)                                     # A
        self.film      = nn.Linear(h, M * 2 * h, bias=False)                 # a_ms, b_ms: the part linear in h_0
        self.film_s    = nn.Parameter(0.02 * torch.randn(M, S, 2 * h))       # and the table
        self.count_out = nn.Parameter(0.01 * torch.randn(S, V, h))           # W
        self.bias_out  = nn.Parameter(torch.zeros(S, V))                     # w
        self.shape_out = nn.Parameter(torch.zeros(S, 2, h))                  # alpha, beta
        nn.init.normal_(self.film.weight, std=0.02 / h ** 0.5)

    def forward(self, h_in: Tensor, z: Tensor, tau: Tensor, k: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """Runs the network on the states ``z`` (B, S) at the times ``tau`` (B, 1).

        Returns:
            ``(h, E)``: the encoder's states (B, 1 + S, h_dim) and the evidence (B, S, V), which ``draw`` reads; with
            the classes ``k`` (B, S), log P(k | z), (B,), in place of ``E``: one graph for ``torch.compile`` to fuse.
        """
        E     = torch.where(self.possible, evidence(z, signal(tau), self.g), float("-inf"))
        u     = torch.einsum("bsk,skh->bsh", torch.softmax(E, dim=-1), self.count_in)
        phase = tau * self.freqs
        emb   = torch.cat((torch.sin(phase), torch.cos(phase)), dim=-1)
        h     = self.trunk(torch.cat((h_in.unsqueeze(1), u), dim=1), condition=h_in + emb)
        return h, E if k is None else self.log_prob(h, E, k)

    def log_prob(self, h: Tensor, E: Tensor, k: Tensor) -> Tensor:
        """Returns ``log sum_m pi_m prod_s P_m(k_s)``, (B,)."""
        log_p = torch.log_softmax(self.type_out(h[:, 0]), dim=-1)                                          # (B, M)
        for s, V in self._groups():
            k_s   = k[:, s].clamp(max=V - 1).unsqueeze(1).expand(-1, log_p.shape[1], -1)
            log_p = log_p + count_log_prob(self._logits(h, E, s, V), k_s).sum(-1)
        return torch.logsumexp(log_p, dim=-1)

    def classes(self, counts: Tensor) -> Tensor:
        """Returns the counts' classes; a count beyond every species' largest gets the last class, an impossible one."""
        return count_class(counts).clamp(max=len(self.g) - 1)

    def draw(self, h: Tensor, E: Tensor, rng, step: int) -> Tensor:
        """Samples the classes (B, S) of all species: a type, then each species given it."""
        m = categorical(torch.softmax(self.type_out(h[:, 0]), dim=-1), rng, EVENT_TYPE, step)
        k = torch.empty(E.shape[:2], dtype=torch.long, device=E.device)
        for s, V in self._groups():
            probs   = torch.softmax(self._logits(h, E, s, V, m).squeeze(1), dim=-1)
            k[:, s] = categorical(probs, rng, COUNT, step * E.shape[1] + s, n_ids=E.shape[2])
        return k

    def _logits(self, h: Tensor, E: Tensor, s: Tensor, V: int, m: Tensor | None = None) -> Tensor:
        """Returns ``f_msk + E_sk`` of the species ``s`` (S',) and their first ``V`` classes: (B, M, S', V); of each
        event's type ``m`` (B,) alone: (B, 1, S', V)."""
        film = self.film(h[:, 0]).unflatten(-1, (-1, 1, 2 * h.shape[-1]))   # (B, M, 1, 2 h_dim)
        if m is None:
            film = film + self.film_s[:, s]
        else:
            film = torch.take_along_dim(film, m.reshape(-1, 1, 1, 1), 1) + self.film_s[m][:, s].unsqueeze(1)
        a, b        = film.split(h.shape[-1], dim=-1)
        v           = h[:, 1 + s].unsqueeze(1) * (1 + a) + b
        alpha, beta = torch.einsum("bmsh,soh->bmso", v, self.shape_out[s]).unsqueeze(-2).unbind(-1)
        g           = self.g[:V]
        f = (torch.einsum("bmsh,skh->bmsk", v, self.count_out[s, :V]) + self.bias_out[s, :V]
             + alpha * g - F.softplus(beta) * g ** 2 / 2)
        return f + E[:, s, :V].unsqueeze(1)

    def _groups(self):
        """Yields the species with fewer than 32 classes and the others, each with the number of classes to compute: the
        last one is impossible for all of them."""
        for s, V in ((self.few, min(32, len(self.g))), (self.many, len(self.g))):
            if len(s):
                yield s, V


class CountFlow(MultModel):
    """The multiplicity model as a flow on the counts (module docstring).

    Args:
        full_config: ``{"config": ..., "state_dict": ...}`` as a checkpoint stores it, or the config alone.
    """

    def _build(self) -> None:
        """Builds the network: ``MultModel``'s incoming token and pass-through head, the energy's frequencies and
        ``CountNet``, whose classes start at their frequencies in the training data."""
        rc = self.rc
        count_max     = torch.tensor(rc.count_max or [rc.max_particles - 1] * rc.max_seq_len)
        self.model    = CountNet(rc, count_class(count_max) + 1)
        self.proj_in_ = nn.Linear(rc.in_dim, rc.h_dim)
        self.embd_pp_ = nn.Embedding(rc.n_ptypes_in, rc.h_dim)
        self.proj_e_  = nn.Linear(2 * N_FREQS, rc.h_dim, bias=False)
        self.register_buffer("e_freqs", 2 * torch.pi * 2.0 ** torch.arange(N_FREQS), persistent=False)
        self._build_passthrough()
        self.pt_on_trunk, self.inv = True, None   # the legacy options are MultModel's alone
        if rc.data is not None:
            for s, bias in enumerate(self.model.bias_out.data):
                k = count_class(rc.data.counts[:, s].long())
                bias.copy_(torch.log(torch.bincount(k, minlength=len(bias)) / len(k) + 1e-9))

    def proj_in(self, x: Tensor, rng=None, stream: int = SYM_COUNT) -> Tensor:
        """Embeds the incoming token as ``MultModel.proj_in``, plus its energy's sines and cosines; in fp32, which the
        directions need."""
        with torch.autocast(x.device.type, enabled=False):
            phase = self.e_freqs * x[:, -7:-6]
            waves = torch.cat((torch.sin(phase), torch.cos(phase)), dim=-1)
            return super().proj_in(x, rng, stream) + self.proj_e_(waves)

    def training_step(self, batch: tuple, batch_idx) -> Tensor:
        """Returns the loss of a ``MultLoader`` batch (module docstring). The batch is shuffled, so an event's place in
        it is a random draw: the times are spread evenly over the places."""
        in_tok, counts, pdgid_in_idx = batch[:3]
        B, S    = counts.shape
        covered = self._pt_pdgid_allowed[pdgid_in_idx] & (self.pt_head is not None)
        passed  = covered & batch[-1].bool()   # without a head nothing is covered, and the batch has no flag

        place = (torch.arange(B, device=in_tok.device) + torch.rand(B, device=in_tok.device)) / B
        tau   = ((place - AT_START) / (1 - AT_START)).clamp(0, TAU_MAX)
        tau   = torch.where(passed, 0.0, tau)
        r     = signal(tau).unsqueeze(-1)
        k     = self.model.classes(counts)
        z     = r * self.model.g[k] + torch.randn_like(k, dtype=in_tok.dtype)
        h_in  = self.proj_in(in_tok) + self.embd_pp_(pdgid_in_idx)
        h, log_p = self.model(h_in, z, tau.unsqueeze(-1), k)

        loss_count = total = -torch.where(passed, 0.0, log_p).mean() / S
        loss_pt = None
        if self.pt_head is not None:
            weight  = torch.where(passed, 1.0, covered * (tau == 0) / AT_START)
            loss_pt = -(weight * bernoulli_log_prob(self._pt_logit(h[:, 0], h_in), passed)).mean() / S
            total   = loss_count + loss_pt
        self._log_losses(total, counts=loss_count, passthrough=loss_pt)
        return total

    def passthrough_prob(self, in_tok: Tensor, pdgid_in_idx: Tensor, rng=None) -> Tensor:
        """Returns ``MultModel.passthrough_prob``, running the network on the events the head covers alone."""
        on = self._pt_pdgid_allowed[pdgid_in_idx]
        p  = in_tok.new_zeros(len(in_tok))
        p[on] = super().passthrough_prob(in_tok[on], pdgid_in_idx[on], rng_sub(rng, on))
        return p

    def _decode(self, in_tok: Tensor, pdgid_in_idx: Tensor, rng=None) -> Tensor:
        """Samples the counts (B, S) in ``mm_conf.steps`` steps (module docstring), at most ``DECODE_SLOTS`` events x
        species at once, as ``MultModel._decode``: the keyed draws do not depend on the chunks."""
        n = DECODE_SLOTS // self.rc.max_seq_len
        if len(in_tok) > n:
            parts = (slice(a, a + n) for a in range(0, len(in_tok), n))
            return torch.cat([self._decode(in_tok[p], pdgid_in_idx[p], rng_sub(rng, p)) for p in parts])
        S, N  = self.rc.max_seq_len, self.rc.steps
        slots = torch.arange(S, device=in_tok.device)
        h_in  = self.proj_in(in_tok, rng) + self.embd_pp_(pdgid_in_idx)
        times = (torch.arange(N, device=in_tok.device) / N) ** 1.5
        z     = in_tok.new_zeros(len(in_tok), S)   # at tau = 0 the state is not read: E is the same for every class
        for j in range(N):
            if j > 0:
                eps = normal_like(z, rng, COUNT_NOISE, j * S + slots)
                z   = bayes_step(z, signal(times[j - 1]), signal(times[j]), self.model.g[k], eps)
            h, E = self.model(h_in, z, times[j].expand(len(z), 1))
            k    = self.model.draw(h, E, rng, j)
        low, width = class_counts(k)
        u = uniform_like(z.double(), rng, COUNT_BIN, slots)   # below 1 in float64; rounded to float32 it can reach 1
        return low + (u * width).long()

    # ---- what MultModel asks of its network --------------------------------------------------------------------------

    def _start(self, h_in: Tensor, k: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """Runs the network at ``tau = 0``."""
        zeros = h_in.new_zeros(len(h_in), self.rc.max_seq_len)
        return self.model(h_in, zeros, zeros[:, :1], k)

    def _slot0(self, h_in: Tensor) -> Tensor:
        """Returns the pass-through head's input: ``h_0`` at ``tau = 0``."""
        return self._start(h_in)[0][:, 0]

    def _counts_log_prob(self, in_tok: Tensor, counts: Tensor, pdgid_in_idx: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Returns log P(counts | incoming) of one step, and the pass-through head's inputs, as ``MultModel``'s."""
        h_in = self.proj_in(in_tok) + self.embd_pp_(pdgid_in_idx)
        k    = self.model.classes(counts)
        h, log_p = self._start(h_in, k)
        return log_p - torch.log(class_counts(k)[1]).sum(-1), h[:, 0], h_in

    def _check_scorable(self) -> None:
        """Raises NotImplementedError as ``MultModel``'s, and for more than one step: their samples have no closed-form
        probability."""
        super()._check_scorable()
        if self.rc.steps > 1:
            raise NotImplementedError(f"log_prob of the count flow is exact for mm_conf.steps 1, not {self.rc.steps}")

    def _count_params(self) -> list[nn.Parameter]:
        """Returns the parameters that map to and from the counts: ``CountNet``'s without the trunk's."""
        trunk = {id(p) for p in self.model.trunk.parameters()}
        return [p for p in self.model.parameters() if id(p) not in trunk]


def mult_model(full_config: dict) -> MultModel:
    """Constructs the multiplicity model that ``mm_conf.kind`` names: ``ar`` (``MultModel``, the default) or
    ``count_flow`` (``CountFlow``)."""
    kind = full_config.get("config", full_config).get("mm_conf", {}).get("kind", "ar")
    return (CountFlow if kind == "count_flow" else MultModel)(full_config)   # the config's check refuses another kind
