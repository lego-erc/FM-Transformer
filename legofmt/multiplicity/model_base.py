"""``MultModelBase``, the base class of the multiplicity models: how many particles of each species leave the cuboid.

Two models build on it and differ in the network that models the counts: ``MultModel`` (``model.py``) goes from
species to species, ``CountFlow`` (``count_flow.py``) takes all of them at once.

```
incoming       h_in = proj_in([scalars, e, mom, pos on the cuboid]) + embd_pp[incoming species]
               the directions in the canonical frame: the position on the +x face (canon_sym), with a random
               symmetry of that face on top (sym_aug); a cuboid's Size swapped like the axes
counts         log P(n | incoming)         of n = (n_1 .. n_S), one count per species of ptypes: the network's part
pass-through   P(no interaction | incoming) = sigmoid(pt_head(h_0))           for the species the head covers
               h_0: the network's first output, which has seen no count

log P          log P(n | incoming) + log Bernoulli(pass-through | sigmoid(pt_head(h_0)))
               a pass-through event: the Bernoulli term alone; a species the head does not cover: the counts alone
loss           each model's own, from the two terms of log P
sampling       the pass-through flag first: such an event keeps its incoming particle and has nothing else;
               the others sample their counts
```

An event is covered when the pass-through head covers its incoming species.
"""

import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from legofmt.config import ResolvedMultConfig, resolve_mult_config
from legofmt.data.struct import cond_columns, size_is_cuboid, vocab_index
from legofmt.geometry.geom_trafos import on_cuboid
from legofmt.geometry.symmetry_projections import canon_symmetry, canonicalize, canonicalize_size
from legofmt.legacy.mult_model import ResidualHead
from legofmt.rng import PASSTHROUGH, SYM_COUNT, SYM_PT, rng_sub, uniform_like

# at most so many counts, events x species, are sampled at once, ~37 kB each; with fewer species more events fit: faster
COUNTS_PER_CHUNK = 2 ** 20


def log_softmax_at(logits: Tensor, index: Tensor) -> Tensor:
    """Returns ``log softmax(logits)[index]`` along the last dimension: (..., S, P), (..., S) -> (..., S).

    Used for the log-probability that a network gives each species' count, or its class (``MultModel``, ``CountNet``).
    """
    return torch.log_softmax(logits, dim=-1).gather(-1, index.unsqueeze(-1)).squeeze(-1)


class MultModelBase(nn.Module):
    """The base class of ``MultModel`` and ``CountFlow``: all but the network that models the counts (module docstring).

    A model brings its network:

    ```
    _build              constructs it; calls _build_incoming and _build_passthrough on the way
    losses              the terms of the training loss, by log name
    _counts_log_prob    log P(n | incoming), and h_0
    _first_output       h_0 alone
    _decode             a sample of the counts
    _no_decay           the parameters trained without weight decay: the count heads (CountFlow: CountNet but its trunk)
    ```

    Args:
        full_config: ``{"config": ..., "state_dict": ...}`` as a checkpoint stores it, or the config alone.
    """

    def __init__(self, full_config: dict):
        super().__init__()
        self.rc = rc = resolve_mult_config(full_config)
        self.register_buffer("ptypes", rc.ptypes)
        self.register_buffer("ptypes_in", rc.ptypes_in)
        self.register_buffer("pos_scale", rc.pos_scale, persistent=False)
        self.sym = canon_symmetry(size_is_cuboid()) if rc.canon_sym else None
        size_cols = torch.tensor(cond_columns("Size"), dtype=torch.long)
        self.register_buffer("size_cols", size_cols, persistent=False)

        self._build()
        if rc.state_dict:
            self._load_checkpoint(rc.state_dict)

    # ---- the incoming particle ---------------------------------------------------------------------------------------

    def _embed_incoming(self, in_tok: Tensor, pdgid_in_idx: Tensor, rng=None, stream: int = SYM_COUNT) -> Tensor:
        """Returns ``h_in``, (B, h_dim): the incoming token's embedding (``proj_in``) plus its species'.

        Used for making the counts depend on the incoming particle and the material (e.g. ``MultModel._decode``).
        """
        return self.proj_in(in_tok, rng, stream) + self.embd_pp_(pdgid_in_idx)

    def proj_in(self, x: Tensor, rng=None, stream: int = SYM_COUNT) -> Tensor:
        """Embeds the incoming token: the layer ``proj_in_`` on its canonical directions and its place on the cuboid.

        Without the species, which ``embd_pp_`` adds. The cuboid has one size for every event (``mm_conf.pos_scale``),
        whatever its ``Size``. Out of place throughout: ``log_prob`` differentiates through it.

        Used for making the counts depend on the particle's energy, its path and the material (``_embed_incoming``).

        Args:
            x:      (B, in_dim), ``[*cond_scalars, e, mom (3), pos (3)]``.
            rng:    keys the ``sym_aug`` symmetry on the event (``legofmt.rng.EventRNG``), or None.
            stream: which of the event's random numbers a keyed symmetry reads (``legofmt/rng.py``): those of the
                counts, or ``SYM_PT``, those of the pass-through head.

        Returns:
            (B, h_dim), the embedding.
        """
        scalars, mom, pos = x.split((x.shape[-1] - 6, 3, 3), dim=-1)
        if self.sym is not None:
            scalars, mom, pos = self._to_canonical_frame(scalars, mom, pos, rng, stream)
        return self.proj_in_(torch.cat((scalars, mom, on_cuboid(pos, self.pos_scale)), dim=-1))

    def _to_canonical_frame(self, scalars: Tensor, mom: Tensor, pos: Tensor, rng,
                            stream: int) -> tuple[Tensor, Tensor, Tensor]:
        """Takes the two directions, and a cuboid's Size among the scalars, into the canonical frame.

        Part of ``proj_in``.
        """
        canon_matrix = self.sym.sample(pos, rng, stream) if self.rc.sym_aug else self.sym(pos)
        mom, pos     = canonicalize(torch.stack((mom, pos), dim=-2), canon_matrix).unbind(-2)
        if self.sym.cuboid:
            size    = canonicalize_size(scalars[:, self.size_cols], canon_matrix)
            scalars = scalars.index_copy(-1, self.size_cols, size)
        return scalars, mom, pos

    # ---- log P -------------------------------------------------------------------------------------------------------

    def log_prob(self, in_tok: Tensor, counts: Tensor, pdgid_in_idx: Tensor, pt_mask: Tensor | None = None) -> Tensor:
        """Returns the log-probability, (B,), that the model samples these ``counts`` and pass-through flags.

        The formula is in the module docstring. Differentiable in ``in_tok``, which holds the material: a sampled count
        has no gradient, but its log-probability has one (the score function). The counts are scored without
        ``sample_tail``'s cut (at most that much probability per species). A count of probability 0 scores -inf;
        ``MultModel`` raises for one of ``mm_conf.max_count`` or more. Puts the module in eval mode.

        Used for optimising a material by gradient (called from outside the package).

        Args:
            in_tok:       (B, in_dim), ``[*cond_scalars, e, mom (3), pos (3)]`` per incoming particle.
            counts:       (B, S), the counts, as ``forward`` returned them.
            pdgid_in_idx: (B,), the incoming species' index into ``ptypes_in``.
            pt_mask:      (B,), the pass-through flags, as ``sample_passthrough`` returned them; None: none passed.

        Raises:
            NotImplementedError: under ``sym_aug``, where ``proj_in`` samples a new cube symmetry per call and would
                score the counts under another one than they were sampled with; for the count flow with
                ``mm_conf.steps`` above 1, whose P has no closed form.
        """
        self._check_scorable()
        self._to_eval()
        log_p, h_0 = self._counts_log_prob(in_tok, counts, pdgid_in_idx)
        if self.pt_head is None:
            return log_p
        covered  = self._pt_covered[pdgid_in_idx]
        passed   = torch.zeros_like(covered) if pt_mask is None else pt_mask
        log_flag = self._passthrough_log_prob(h_0, passed) * covered
        return torch.where(passed, log_flag, log_p + log_flag)   # a pass-through event has no counts to score

    def _passthrough_log_prob(self, h_0: Tensor, passed: Tensor) -> Tensor:
        """Returns the log-probability that the pass-through head gives each event's flag ``passed``, (B,).

        ``log Bernoulli(passed | sigmoid(pt_head(h_0)))``.

        Shared by ``log_prob`` and both models' ``losses``.
        """
        logit = self.pt_head(h_0).squeeze(-1)
        return torch.where(passed, F.logsigmoid(logit), F.logsigmoid(-logit))

    # ---- sampling ----------------------------------------------------------------------------------------------------

    @torch.no_grad()
    def passthrough_prob(self, in_tok: Tensor, pdgid_in_idx: Tensor, rng=None) -> Tensor:
        """Returns each event's probability, (B,), that the incoming particle passes through unchanged.

        0 for a species the pass-through head does not cover, and without a head. ``rng`` keys the ``sym_aug``
        symmetry of ``proj_in``.

        Used for letting particles pass through as often as in the data (e.g. ``sample_passthrough``).
        """
        p = in_tok.new_zeros(len(in_tok))
        if self.pt_head is None:
            return p
        rows  = self._pt_covered[pdgid_in_idx].nonzero().squeeze(-1)   # the network runs on the covered events alone
        h_in  = self._embed_incoming(in_tok[rows], pdgid_in_idx[rows], rng_sub(rng, rows), SYM_PT)
        logit = self.pt_head(self._first_output(h_in)).squeeze(-1)
        p[rows] = torch.sigmoid(logit).to(p)
        return p

    def sample_passthrough(self, in_tok: Tensor, pdgid_in_idx: Tensor, rng=None) -> Tensor:
        """Samples each event's pass-through flag, (B,), by ``passthrough_prob``; puts the module in eval mode.

        Used for leaving the particle unchanged in events without an interaction (e.g. ``GenerateOut.sample_counts``).
        """
        self._to_eval()
        p = self.passthrough_prob(in_tok, pdgid_in_idx, rng)
        return uniform_like(p, rng, PASSTHROUGH) < p

    @torch.no_grad()
    def forward(self, in_tok: Tensor, pdgid_in_idx: Tensor, pt_mask: Tensor | None = None, rng=None) -> Tensor:
        """Samples the counts per species; puts the module in eval mode.

        Used for telling the flow which particles to generate, and how many (e.g. ``GenerateOut.sample_counts``).

        Args:
            in_tok:       (B, in_dim), ``[*cond_scalars, e, mom (3), pos (3)]`` per incoming particle.
            pdgid_in_idx: (B,), the incoming species' index into ``ptypes_in``.
            pt_mask:      (B,), the pass-through events (``sample_passthrough``): each gets one particle of its
                incoming species and nothing else.
            rng:          keys every count on the event (``legofmt.rng.EventRNG``), or None.

        Returns:
            (B, S), the counts per species of ``ptypes``.
        """
        self._to_eval()
        if pt_mask is None or not pt_mask.any():
            return self._sample_in_chunks(in_tok, pdgid_in_idx, rng)

        counts     = self._passthrough_counts(in_tok, pdgid_in_idx, pt_mask)
        interacted = ~pt_mask
        if interacted.any():
            counts[interacted] = self._sample_in_chunks(in_tok[interacted], pdgid_in_idx[interacted],
                                                        rng_sub(rng, interacted))
        return counts

    def _sample_in_chunks(self, in_tok: Tensor, pdgid_in_idx: Tensor, rng=None) -> Tensor:
        """Samples the counts (B, S) chunk by chunk, which bounds the memory.

        A wrapper around ``_decode``, which takes a batch as it comes: gives it at most ``COUNTS_PER_CHUNK`` events x
        species at a time. With ``rng`` the counts do not depend on the chunks.

        Part of ``forward``.
        """
        max_events = COUNTS_PER_CHUNK // self.rc.n_ptypes
        if len(in_tok) <= max_events:
            return self._decode(in_tok, pdgid_in_idx, rng)
        chunks = (slice(a, a + max_events) for a in range(0, len(in_tok), max_events))
        return torch.cat([self._decode(in_tok[c], pdgid_in_idx[c], rng_sub(rng, c)) for c in chunks])

    def _passthrough_counts(self, in_tok: Tensor, pdgid_in_idx: Tensor, pt_mask: Tensor) -> Tensor:
        """Returns the counts (B, S) of the pass-through events: the incoming particle once. The other events get 0.

        Part of ``forward``.
        """
        counts     = in_tok.new_zeros(len(in_tok), self.rc.n_ptypes, dtype=torch.long)
        species, _ = vocab_index(self.ptypes, self.ptypes_in[pdgid_in_idx[pt_mask]])
        counts[pt_mask, species] = 1
        return counts

    # ---- plumbing ----------------------------------------------------------------------------------------------------

    def _build_incoming(self) -> None:
        """Builds the incoming particle's embedding: its token's and its species'.

        Shared by ``MultModel._build`` and ``CountFlow._build``.
        """
        self.proj_in_ = nn.Linear(self.rc.in_dim, self.rc.h_dim)
        self.embd_pp_ = nn.Embedding(self.rc.n_ptypes_in, self.rc.h_dim)

    def _build_passthrough(self) -> None:
        """Builds the pass-through head (``mm_conf.passthrough_head``) and the table of the incoming species it covers.

        Shared by ``MultModel._build`` and ``CountFlow._build``.

        Raises:
            ValueError: a species it covers is none of the outgoing ones: such an event could not keep its particle.
        """
        rc = self.rc
        self.pt_head = _pt_head(rc)
        pdgids  = rc.passthrough_pdgids if rc.passthrough_head else ()
        covered = torch.isin(rc.ptypes_in, rc.ptypes_in.new_tensor(pdgids))
        self.register_buffer("_pt_covered", covered, persistent=False)   # (n_ptypes_in,)
        if not torch.isin(rc.ptypes_in[covered], rc.ptypes).all():
            raise ValueError("a pass-through species is missing from ptypes: its event could not keep its particle")

    def _load_checkpoint(self, state_dict: dict) -> None:
        """Wraps ``load_state_dict``: warns about parameters that only the model has, or only ``state_dict``.

        Part of ``__init__``.
        """
        missing, unknown = self.load_state_dict(state_dict, strict=False)
        if missing:
            warnings.warn(f"{type(self).__name__} checkpoint lacks {missing}: those parameters keep a random init",
                          stacklevel=3)
        if unknown:
            warnings.warn(f"{type(self).__name__} has no {unknown}: the checkpoint was trained with other code, and "
                          "these parameters are left out", stacklevel=3)

    def _to_eval(self) -> None:
        """Puts the module in eval mode: without dropout, whose random numbers no ``rng`` keys.

        A model that trains switches its schedule-free optimizer here too (``ScheduleFreeSwitch``, legacy).

        Shared by ``forward``, ``sample_passthrough`` and ``log_prob``.
        """
        self.eval()

    def _check_scorable(self) -> None:
        """Raises NotImplementedError where ``log_prob`` cannot score a sample (see its Raises).

        Separate from ``log_prob`` so that ``CountFlow`` can override it.
        """
        if self.rc.sym_aug:
            raise NotImplementedError("log_prob under sym_aug: proj_in samples a new cube symmetry per call, so the "
                                      "counts would be scored under another one than they were sampled with")


def _pt_head(rc: ResolvedMultConfig) -> nn.Module | None:
    """Builds the pass-through head; None without ``mm_conf.passthrough_head``.

    Part of ``MultModelBase._build_passthrough``.
    """
    if not rc.passthrough_head: return None
    if rc.passthrough_depth: return ResidualHead(rc.h_dim, rc.passthrough_dim, rc.passthrough_depth)   # legacy
    return nn.Sequential(nn.Linear(rc.h_dim, rc.passthrough_dim), nn.Mish(), nn.Linear(rc.passthrough_dim, 1))
