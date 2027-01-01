"""``CountFlow``: the multiplicity model as a flow on the counts (``mm_conf.kind: count_flow``).

It takes noise to the event's counts, all species at once; ``MultModel`` samples them one species after the other. The
incoming token, the pass-through flag and log P of an event are ``MultModelBase``'s (``model_base.py``).

```
classes        k = count_class(n)          of a count n: exact below 32, 16 classes per octave above
               g_k = log(1 + n)            its log-count, at the middle of the class
state          z_s = r g_k + eps_s         a noisy log-count per outgoing species s, k the class of n_s, eps_s ~ N(0, 1)
               r = signal(tau)             0 at tau = 0 (noise alone), unbounded towards tau = 1 (the counts)
evidence       E_sk = -(z_s - r g_k) ** 2 / 2     log N(z_s; r g_k, 1): what z_s says about its own class, exact

network        h_in: the incoming token (MultModelBase's) + a projection of sin, cos(2 pi 2 ** j e), e its energy scalar
               u_s = sum_k softmax(E_s)_k U_sk                            each species' token
               h_0, h_1 .. h_S = Encoder([h_in, u_1 .. u_S] | h_in + emb(tau))

counts         P(k | z) = sum_m pi_m prod_s P_m(k_s)                      M event types m: a joint distribution
               pi        = softmax(h_0 A + a)
               P_m(k_s)  = softmax_k(f_msk + E_sk)                        f: what the incoming particle and the other
                                                                          species say about it, from the network
               v_ms      = h_s (1 + scale_ms) + shift_ms                  scale, shift: linear in h_0, plus a table
               f_msk     = v_ms W_sk + w_sk                               free in every class
                           + slope_ms g_k - softplus(curve_ms) g_k ** 2 / 2
                                                                          a Gaussian in g_k; both linear in v_ms

loss           L = -mean_b log P(event b) / S
               log P(event) =   log Bernoulli(passed through | sigmoid(pt_head(h_0 at tau = 0)))
                                                                          only of the species that the head covers
                              + log P(k | z_tau)                          unless such an event passed through
               tau = 0 for a share AT_START of the events, else uniform. The first term needs tau = 0, where the
               network has seen no counts: every covered event that passed through trains there; of the other covered
               events those of the share do, with the weight 1 / AT_START
sampling       all the counts N = mm_conf.steps times, at tau_j = (j / N) ** 1.5, j < N: a type m ~ pi, then every
               k_s ~ P_m; between two of these samples the state takes in the last one, with fresh noise (bayes_step):
                   z' = (r z + gain g_k + gain ** 0.5 eps) / r',   gain = r' ** 2 - r ** 2
               the last sample is the event's: n_s uniform in its class (a species' last class reaches up to 1/16
               beyond count_max)
log P          log P(n | incoming) = log P(k | z at tau = 0) - sum_s log(counts in class k_s)
               exact for the counts that one step (N = 1) samples
```

With one step the noise says nothing, and the model is the mixture alone; each further step samples the counts again,
given a sharper view of the last sample. The number of steps is free at sampling. The Gaussian lets the distribution
fall off away from its bulk: without it, hundreds of particles keep a small probability where Geant4 has a few.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from x_transformers import Encoder

from legofmt.compat import fp32_attention_if_needed
from legofmt.data.load.counts import MultBatch
from legofmt.multiplicity.model import MultModel
from legofmt.multiplicity.model_base import MultModelBase, log_softmax_at
from legofmt.rng import COUNT, COUNT_BIN, COUNT_NOISE, EVENT_TYPE, SYM_COUNT, categorical, normal_like, uniform_like

PER_OCTAVE = 16              # classes per octave of counts
EXACT      = 2 * PER_OCTAVE  # the counts below are a class each

AT_START = 0.25   # the share of the training events at tau = 0, where every sample starts
TAU_MAX  = 0.999  # the last training time: r = 300, where neighbouring classes are at least 9 standard deviations apart
N_FREQS  = 8      # the incoming energy's frequencies


def count_class(n: Tensor) -> Tensor:
    """Returns the class of the counts ``n``: ``n`` itself below 32, then 16 classes per octave.

    ```
    n   0 .. 31     32, 33    34, 35  ..  62, 63    64 .. 67    68 .. 71  ..
    k   0 .. 31     32        33      ..  47        48          49        ..
    ```

    Used for keeping the network small although an event can have hundreds of particles (e.g. ``CountNet.classes``).
    """
    octave = torch.frexp(n / EXACT).exponent.clamp(min=0)   # 0 below 32, 1 in [32, 64), 2 in [64, 128), ...
    return PER_OCTAVE * octave + (n >> octave)              # from 32 on, n >> octave runs over 16 .. 31


def class_range(k: Tensor) -> tuple[Tensor, Tensor]:
    """Returns the lowest count of the classes ``k`` and how many counts they hold.

    Used for getting exact counts from a network that only predicts classes of them (e.g. ``CountFlow._decode``).
    """
    octave = (k // PER_OCTAVE - 1).clamp(min=0)   # as in count_class
    lowest = (k - PER_OCTAVE * octave) << octave
    width  = 1 << octave
    return lowest, width


def signal(tau: Tensor) -> Tensor:
    """Returns the weight ``r`` of the log-count in the state at time ``tau``: ``r = 3 (tau / (1 - tau)) ** (2/3)``.

    With this exponent, equal steps in ``tau`` reveal about equal shares of what there is to know about the counts.
    First comes whether a species has a particle at all: the states of 0 and of 1 particle are ``r log 2`` apart, two
    standard deviations of the noise at ``tau = 1/2``. Which of two neighbouring large counts it is comes last.

    Used for training the network on counts as noisy as those it meets in sampling (e.g. ``CountFlow.losses``).
    """
    return 3 * (tau / (1 - tau)) ** (2 / 3)


def training_times(B: int, device) -> Tensor:
    """Samples the times ``tau`` (B,) of a batch: 0 for a share ``AT_START`` of it, the others uniform.

    They cover a batch evenly: event i's comes from the i-th of ``B`` equal intervals. The loader has shuffled the
    events, so which of them gets which time is random.

    Used for training the network for every step of sampling, above all the first (``CountFlow.losses``).
    """
    u = (torch.arange(B, device=device) + torch.rand(B, device=device)) / B
    return ((u - AT_START) / (1 - AT_START)).clamp(0, TAU_MAX)


def class_evidence(z: Tensor, r: Tensor, g: Tensor) -> Tensor:
    """Returns the log-likelihood of the states ``z`` (B, S) under every class, (B, S, V), up to a constant.

    ``log N(z_s; r g_k, 1)``, with ``r`` the state's signal and ``g`` the log-counts of the classes.

    Used for computing what a noisy count reveals, so that the network need not learn it (``CountNet.forward``).
    """
    return -(z.unsqueeze(-1) - r.unsqueeze(-1) * g) ** 2 / 2


def bayes_step(z: Tensor, r: Tensor, r_next: Tensor, g: Tensor, eps: Tensor) -> Tensor:
    """Returns the state at ``r_next``: ``z``, the state at ``r``, combined with a new noisy observation of ``g``.

    ``g`` holds the log-counts of the last sample, ``eps`` is N(0, 1). As observations of ``g``, ``z = r g + eps'`` has
    the precision ``r ** 2`` and ``gain ** 0.5 g + eps`` the precision ``gain = r_next ** 2 - r ** 2``. By Bayes' rule
    the precisions add up, which gives the state ``z_next`` with ``r_next z_next = r z + gain g + gain ** 0.5 eps``.

    Used for refining the sampled counts in further steps (``CountFlow._decode``).
    """
    gain = r_next ** 2 - r ** 2
    return (r * z + gain * g + gain ** 0.5 * eps) / r_next


class CountNet(nn.Module):
    """The network of ``CountFlow`` (module docstring): from the state to the counts' joint distribution.

    Args:
        rc:        the resolved config.
        n_classes: (S,), the classes each species can take; the others have probability 0.
    """

    def __init__(self, rc, n_classes: Tensor):
        super().__init__()
        h = rc.h_dim
        S = len(n_classes)             # species
        M = rc.event_types
        V = int(n_classes.max()) + 1   # classes; larger counts go to the last one, impossible for every species

        lowest, width = class_range(torch.arange(V))
        self.register_buffer("log_count", torch.log1p(lowest + (width - 1) / 2), persistent=False)         # g_k
        self.register_buffer("possible", torch.arange(V) < n_classes.unsqueeze(-1), persistent=False)      # (S, V)
        # the species in two groups, so that those with few classes do not cost V each
        has_few = n_classes < EXACT
        self.register_buffer("few_class_species", has_few.nonzero().squeeze(-1), persistent=False)
        self.register_buffer("many_class_species", (~has_few).nonzero().squeeze(-1), persistent=False)
        self.register_buffer("freqs", h * 1e-4 ** (torch.arange(h // 2) / (h // 2)), persistent=False)     # emb(tau)

        # the adaptive norms bring in the time and the incoming particle
        self.trunk = Encoder(dim=h, depth=rc.n_layers, heads=rc.n_heads, attn_dropout=rc.dropout, ff_dropout=rc.dropout,
                             dim_condition=h, **{"use_adaptive_rmsnorm": True, **rc.model_args})
        fp32_attention_if_needed(self.trunk, rc.model_args)
        self.count_in  = nn.Parameter(torch.randn(S, V, h) / h ** 0.5)       # U
        self.type_out  = nn.Linear(h, M)                                     # A, a
        self.film      = nn.Linear(h, M * 2 * h, bias=False)                 # scale, shift: the part linear in h_0
        self.film_s    = nn.Parameter(0.02 * torch.randn(M, S, 2 * h))       # and the table
        self.count_out = nn.Parameter(0.01 * torch.randn(S, V, h))           # W
        self.bias_out  = nn.Parameter(torch.zeros(S, V))                     # w
        self.shape_out = nn.Parameter(torch.zeros(S, 2, h))                  # slope, curve
        nn.init.normal_(self.film.weight, std=0.02 / h ** 0.5)

    def forward(self, h_in: Tensor, z: Tensor, tau: Tensor, k: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """Runs the network on the states ``z`` (B, S) at the times ``tau`` (B, 1).

        Used for predicting how many particles of each species leave, all species at once (``CountFlow``).

        Returns:
            ``(h, evidence)``, which ``sample`` takes: the encoder's output (B, 1 + S, h_dim), the evidence (B, S, V).
            With the classes ``k`` (B, S), ``(h, log P(k | z))``: computed in here, one graph for ``torch.compile``.
        """
        evidence     = torch.where(self.possible, class_evidence(z, signal(tau), self.log_count), float("-inf"))
        count_tokens = torch.einsum("bsk,skh->bsh", torch.softmax(evidence, dim=-1), self.count_in)        # u_s
        phase        = tau * self.freqs
        time_emb     = torch.cat((torch.sin(phase), torch.cos(phase)), dim=-1)
        h = self.trunk(torch.cat((h_in.unsqueeze(1), count_tokens), dim=1), condition=h_in + time_emb)
        if k is None:
            return h, evidence
        return h, self.log_prob(h, evidence, k)

    def log_prob(self, h: Tensor, evidence: Tensor, k: Tensor) -> Tensor:
        """Returns ``log P(k | z) = log sum_m pi_m prod_s P_m(k_s)``, (B,).

        Used for learning from the data which counts occur together in an event (``forward``).
        """
        log_joint = torch.log_softmax(self.type_out(h[:, 0]), dim=-1)              # log pi_m, (B, M)
        n_types   = log_joint.shape[1]
        for species, n_classes in self._species_groups():
            logits    = self._logits(h, evidence, species, n_classes)              # (B, M, S', V')
            k_s       = k[:, species].clamp(max=n_classes - 1)                     # a larger one: the impossible class
            k_ms      = k_s.unsqueeze(1).expand(-1, n_types, -1)
            log_joint = log_joint + log_softmax_at(logits, k_ms).sum(-1)           # + sum_s log P_m(k_s)
        return torch.logsumexp(log_joint, dim=-1)

    def sample(self, h: Tensor, evidence: Tensor, rng, step: int) -> Tensor:
        """Samples the classes (B, S) of all species: an event type, then each species given it.

        Used for generating counts that fit together across the species of an event (``CountFlow._decode``).
        """
        B, S, V = evidence.shape
        p_type  = torch.softmax(self.type_out(h[:, 0]), dim=-1)
        types   = categorical(p_type, rng, EVENT_TYPE, step)
        k       = torch.empty(B, S, dtype=torch.long, device=evidence.device)
        for species, n_classes in self._species_groups():
            logits        = self._logits(h, evidence, species, n_classes, types).squeeze(1)
            p_class       = torch.softmax(logits, dim=-1)
            k[:, species] = categorical(p_class, rng, COUNT, step * S + species, n_ids=V)
        return k

    def _logits(self, h: Tensor, evidence: Tensor, species: Tensor, n_classes: int,
                types: Tensor | None = None) -> Tensor:
        """Returns every event type's logits for the classes of the ``species`` (S',): (B, M, S', V').

        ``f_msk + E_sk`` (module docstring) for the first ``V' = n_classes`` classes. With ``types`` (B,), for each
        event's own type alone: (B, 1, S', V').

        Shared by ``log_prob`` and ``sample``.
        """
        scale, shift = self._scale_shift(h[:, 0], species, types)
        v            = h[:, 1 + species].unsqueeze(1) * (1 + scale) + shift                 # (B, M, S', h_dim)
        slope, curve = torch.einsum("bmsh,soh->bmso", v, self.shape_out[species]).split(1, dim=-1)
        per_class    = torch.einsum("bmsh,skh->bmsk", v, self.count_out[species, :n_classes])
        log_count    = self.log_count[:n_classes]
        return (per_class + self.bias_out[species, :n_classes]                              # free in every class
                + slope * log_count - F.softplus(curve) * log_count ** 2 / 2                # a Gaussian in g_k
                + evidence[:, species, :n_classes].unsqueeze(1))                            # what the state says

    # ---- plumbing ----------------------------------------------------------------------------------------------------

    def _scale_shift(self, h_0: Tensor, species: Tensor, types: Tensor | None) -> tuple[Tensor, Tensor]:
        """Returns ``scale_ms`` and ``shift_ms`` (B, M, S', h_dim) of the ``species``; ``types`` as in ``_logits``.

        Part of ``_logits``.
        """
        h_dim    = h_0.shape[-1]
        from_h_0 = self.film(h_0).unflatten(-1, (-1, 2 * h_dim))             # (B, M, 2 h_dim)
        table    = self.film_s[:, species]                                   # (M, S', 2 h_dim)
        if types is None:
            film = from_h_0.unsqueeze(2) + table                             # (B, M, S', 2 h_dim)
        else:   # each event's own type alone
            events = torch.arange(len(types), device=types.device)
            film   = from_h_0[events, types].unsqueeze(1) + table[types]     # (B, S', 2 h_dim)
            film   = film.unsqueeze(1)
        return film.split(h_dim, dim=-1)

    def classes(self, counts: Tensor) -> Tensor:
        """Wraps ``count_class``: a count above every species' classes gets the last class, an impossible one.

        Used for scoring any count, also one that the network has no class for (e.g. ``CountFlow.losses``).
        """
        return count_class(counts).clamp(max=len(self.log_count) - 1)

    def _species_groups(self):
        """Yields the species that can take fewer than 32 classes, then the others, as ``(species, n_classes)``.

        ``n_classes`` is at least one more than any species of the group can take: the last class has probability 0 for
        all of them, and larger counts go there.

        Saves time and memory on species that are never numerous. Shared by ``log_prob`` and ``sample``.
        """
        V = len(self.log_count)
        for species, n_classes in ((self.few_class_species, min(EXACT, V)), (self.many_class_species, V)):
            if len(species):
                yield species, n_classes


class CountFlow(MultModelBase):
    """The multiplicity model as a flow on the counts, ``mm_conf.kind: count_flow`` (module docstring)."""

    def _build(self) -> None:
        """Constructs ``CountNet`` and the incoming token's embedding.

        This model's part of ``MultModelBase.__init__``.
        """
        rc = self.rc
        self.model = CountNet(rc, count_class(torch.tensor(rc.count_max)) + 1)
        self._build_incoming()
        self.proj_e_ = nn.Linear(2 * N_FREQS, rc.h_dim, bias=False)
        self.register_buffer("e_freqs", 2 * torch.pi * 2.0 ** torch.arange(N_FREQS), persistent=False)
        self._build_passthrough()
        if rc.data is not None:   # a fresh model: w starts at the log of each class's frequency in the training data
            for counts, bias in zip(rc.data.events.counts.unbind(1), self.model.bias_out.data):
                n_events  = torch.bincount(count_class(counts.long()), minlength=len(bias))   # per class
                frequency = n_events / len(counts)
                bias.copy_(torch.log(frequency + 1e-9))

    def proj_in(self, x: Tensor, rng=None, stream: int = SYM_COUNT) -> Tensor:
        """Embeds the incoming token: wraps ``MultModelBase.proj_in`` and adds its energy's sines and cosines.

        In fp32, which the directions need.

        Used for predicting counts that change quickly with the incoming energy (``MultModelBase._embed_incoming``).
        """
        with torch.autocast(x.device.type, enabled=False):
            _, energy, _ = x.tensor_split((-7, -6), dim=-1)   # scalars | energy | mom (3), pos (3)
            phase = self.e_freqs * energy
            waves = torch.cat((torch.sin(phase), torch.cos(phase)), dim=-1)
            return super().proj_in(x, rng, stream) + self.proj_e_(waves)

    # ---- the counts' distribution ------------------------------------------------------------------------------------

    def losses(self, batch: MultBatch) -> dict[str, Tensor]:
        """Returns the loss terms by log name: ``counts`` and, with the head, ``passthrough``.

        They are the two parts of the loss in the module docstring: ``counts`` that of ``log P(k | z_tau)``,
        ``passthrough`` that of the Bernoulli.

        Used for learning the counts and the pass-through events from the data (``MultTraining.training_step``).
        """
        in_tok  = batch.in_tok
        B, S    = batch.counts.shape
        covered = self._pt_covered[batch.pdgid_in_idx]   # by the pass-through head; all False without a head
        passed  = torch.zeros_like(covered) if self.pt_head is None else covered & batch.passed

        tau = torch.where(passed, 0.0, training_times(B, in_tok.device)).unsqueeze(-1)
        k   = self.model.classes(batch.counts)
        z   = signal(tau) * self.model.log_count[k] + torch.randn_like(k, dtype=in_tok.dtype)
        h, log_p = self.model(self._embed_incoming(in_tok, batch.pdgid_in_idx), z, tau, k)

        terms = {"counts": -torch.where(passed, 0.0, log_p).mean() / S}
        if self.pt_head is not None:
            at_start = covered & (tau.squeeze(-1) == 0)   # every passed event, a share AT_START of the others
            weight   = torch.where(passed, 1.0, at_start / AT_START)
            log_flag = self._passthrough_log_prob(h[:, 0], passed)
            terms["passthrough"] = -(weight * log_flag).mean() / S
        return terms

    def _counts_log_prob(self, in_tok: Tensor, counts: Tensor, pdgid_in_idx: Tensor) -> tuple[Tensor, Tensor]:
        """Returns log P(counts | incoming) of one step, (B,), and ``h_0``, (B, h_dim).

        This model's part of ``MultModelBase.log_prob``.
        """
        k = self.model.classes(counts)
        h, log_p = self._run_at_start(self._embed_incoming(in_tok, pdgid_in_idx), k)
        _, width = class_range(k)   # a count is uniform in its class
        return log_p - torch.log(width).sum(-1), h[:, 0]

    def _decode(self, in_tok: Tensor, pdgid_in_idx: Tensor, rng=None) -> Tensor:
        """Samples the counts (B, S) in ``mm_conf.steps`` steps (module docstring).

        This model's part of ``MultModelBase._sample_in_chunks``.
        """
        S, N    = self.rc.n_ptypes, self.rc.steps
        species = torch.arange(S, device=in_tok.device)
        h_in    = self._embed_incoming(in_tok, pdgid_in_idx, rng)
        tau     = (torch.arange(N, device=in_tok.device) / N) ** 1.5
        z       = in_tok.new_zeros(len(in_tok), S)   # any value: at tau = 0 the evidence is the same for every class
        for j in range(N):
            if j > 0:   # the state takes in the last sample
                eps = normal_like(z, rng, COUNT_NOISE, j * S + species)
                z   = bayes_step(z, signal(tau[j - 1]), signal(tau[j]), self.model.log_count[k], eps)
            h, evidence = self.model(h_in, z, tau[j].expand(len(z), 1))
            k           = self.model.sample(h, evidence, rng, step=j)

        lowest, width = class_range(k)
        u = uniform_like(z.double(), rng, COUNT_BIN, species)   # below 1 in float64; rounded to float32 it can reach 1
        return lowest + (u * width).long()

    # ---- plumbing ----------------------------------------------------------------------------------------------------

    def _run_at_start(self, h_in: Tensor, k: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """Runs ``CountNet`` at ``tau = 0``, where a sample starts: the state says nothing about the counts yet.

        A wrapper around ``self.model``. Shared by ``_first_output`` and ``_counts_log_prob``.
        """
        z   = h_in.new_zeros(len(h_in), self.rc.n_ptypes)
        tau = h_in.new_zeros(len(h_in), 1)
        return self.model(h_in, z, tau, k)

    def _first_output(self, h_in: Tensor) -> Tensor:
        """Returns ``h_0`` at ``tau = 0``, from the incoming token alone.

        This model's part of ``MultModelBase.passthrough_prob``.
        """
        h, _ = self._run_at_start(h_in)
        return h[:, 0]

    def _check_scorable(self) -> None:
        """Raises NotImplementedError where ``MultModelBase`` does, and for several steps: their P has no closed form.

        Overrides ``MultModelBase._check_scorable``.
        """
        super()._check_scorable()
        if self.rc.steps > 1:
            raise NotImplementedError(f"log_prob of the count flow is exact for mm_conf.steps 1, not {self.rc.steps}")

    def _no_decay(self) -> list[nn.Parameter]:
        """Returns the parameters that train under AdamW without weight decay: all of ``CountNet``'s but the trunk's.

        This avoids rare events with far more particles than Geant4 ever gives.

        This model's part of ``Trainable._init_optimizer``.
        """
        trunk = {id(p) for p in self.model.trunk.parameters()}
        return [p for p in self.model.parameters() if id(p) not in trunk]


def is_count_flow(full_config: dict) -> bool:
    """Returns whether ``mm_conf.kind`` names the ``CountFlow``; the config's check refuses an unknown kind.

    Used for picking the same kind of multiplicity model in training and in generation (``build_mult_model``,
    ``build_mult_ltng``).
    """
    return full_config.get("config", full_config).get("mm_conf", {}).get("kind") == "count_flow"


def build_mult_model(full_config: dict) -> MultModelBase:
    """Constructs the multiplicity model that ``mm_conf.kind`` names: ``MultModel`` (``ar``, default) or ``CountFlow``.

    Used for generating events with either kind of multiplicity model (``GenerateOut``).
    """
    Model = CountFlow if is_count_flow(full_config) else MultModel
    return Model(full_config)


def mult_model(full_config: dict) -> MultModelBase:   # temporary: the name in scripts/train.py and scripts/preflight.py
    from legofmt.multiplicity.training import build_mult_ltng
    return build_mult_ltng(full_config)
