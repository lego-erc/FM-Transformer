"""``MultModel``: the autoregressive multiplicity model, which counts one outgoing species after the other.

```
sequence       S slots, one per outgoing species s = 0 .. S-1 in ptypes order; the tokens are
               [incoming, n_0, ..., n_{S-2}], and slot s reads the incoming token and the counts before n_s
count token    embd_in[s, n_s]: the count of species s, read by the slots after it
trunk          a causal Decoder over the sequence, h_in also its adaptive-norm condition;  out_s at slot s, h_0 = out_0
counts         P(n_s | n_<s, incoming) = softmax(out_s W_s + b_s)             one linear head per slot; the counts
               above species s's largest in the training data (count_max) masked
               log P(n | incoming) = sum_s log softmax(out_s W_s + b_s)[n_s]
loss           L_count = sum_b w_b nll_b / sum_b w_b    nll_b = -log P(n | incoming) / S;  w_b = 0 for a pass-through
                                                        event that the head covers, else 1
               L_pt    = -mean log Bernoulli(pass-through | sigmoid(pt_head(h_0))), over the events the head covers
               L       = L_count + L_pt                 (L = mean_b nll_b without the head)
sampling       slot by slot, each count fed back as the next token (KV cache); a slot's least likely counts that
               together hold at most sample_tail are never sampled
```

The incoming token ``h_in``, the pass-through flag and log P of an event are ``MultModelBase``'s (``model_base.py``).

Why the mask, the tail and AdamW (``_no_decay``): under Muon with weight decay the counts a species never reaches keep
logits only a few nats below the others', so that now and then one of them would be sampled.

Superseded (``legacy/mult_model.py``): the inverse-species model ``InvModel``, the residual and ``in_embd``
pass-through heads.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from x_transformers import ContinuousTransformerWrapper, Decoder

from legofmt.compat import fp32_attention_if_needed
from legofmt.data.load.counts import MultBatch
from legofmt.legacy.mult_model import InvModel
from legofmt.multiplicity.model_base import MultModelBase, log_softmax_at
from legofmt.numerics import masked_mean
from legofmt.rng import COUNT, categorical


def without_tail(probs: Tensor, tail: float) -> Tensor:
    """Cuts the tail off ``probs``: the least likely counts, which together hold at most ``tail``, get probability 0.

    Used for avoiding rare events with far more particles than Geant4 ever gives (``MultModel._decode``).
    """
    ascending, order = probs.sort(dim=-1)
    in_tail = ascending.cumsum(-1) <= tail
    kept    = torch.where(in_tail, 0.0, ascending)
    return probs.scatter(-1, order, kept)   # back in the order of the counts


class MultModel(MultModelBase):
    """The autoregressive multiplicity model, ``mm_conf.kind: ar`` (module docstring).

    The other kind is ``CountFlow``; what the two share is ``MultModelBase``.
    """

    def _build(self) -> None:
        """Constructs the trunk, its embeddings and the count heads. This model's part of ``MultModelBase.__init__``."""
        rc = self.rc
        S, P, h = rc.n_ptypes, rc.n_counts, rc.h_dim
        self.model = ContinuousTransformerWrapper(
            max_seq_len=S, emb_dropout=rc.dropout, use_abs_pos_emb=rc.use_abs_pos_emb, post_emb_norm=rc.post_emb_norm,
            attn_layers=Decoder(dim=h, depth=rc.n_layers, heads=rc.n_heads, attn_dropout=rc.dropout,
                                ff_dropout=rc.dropout, dim_condition=h, **rc.model_args),
        )
        fp32_attention_if_needed(self.model, rc.model_args)
        self._build_incoming()
        self.embd_in_ = nn.Embedding((S - 1) * P, h)   # one table with an embedding for every (slot, count)
        self.register_buffer("_in_offsets", torch.arange(S - 1) * P, persistent=False)
        self._build_passthrough()
        self.pt_on_trunk = rc.passthrough_on == "trunk"   # in_embd: legacy

        # the count heads: one Linear(h, P) per slot, stacked in one tensor
        self.proj_out_w = nn.Parameter(torch.empty(S, h, P))
        self.proj_out_b = nn.Parameter(torch.empty(S, P))
        self._init_count_heads()
        possible = torch.arange(P) <= torch.tensor(rc.count_max).unsqueeze(-1)   # (S, P)
        self.register_buffer("_possible", possible, persistent=False)

        self.inv = InvModel(rc) if rc.train_inverse else None   # legacy: its own parameters, trained on every step

    # ---- the counts' distribution ------------------------------------------------------------------------------------

    def losses(self, batch: MultBatch) -> dict[str, Tensor]:
        """Returns the loss terms by log name: ``counts`` (``L_count``) and, with the head, ``passthrough`` (``L_pt``).

        The module docstring has their formulas. Legacy ``train_inverse`` adds ``pid_in``.

        Used for learning the counts and the pass-through events from the data (``MultTraining.training_step``).
        """
        log_p, h_0 = self._counts_log_prob(batch.in_tok, batch.counts, batch.pdgid_in_idx)
        nll = -log_p / self.rc.n_ptypes
        if self.pt_head is None:
            terms = {"counts": nll.mean()}
        else:
            covered = self._pt_covered[batch.pdgid_in_idx]
            terms   = {"counts":      masked_mean(nll, ~(covered & batch.passed)),
                       "passthrough": masked_mean(-self._passthrough_log_prob(h_0, batch.passed), covered)}
        if self.inv is not None:   # legacy
            terms["pid_in"] = F.cross_entropy(self.inv(*batch.inverse), batch.pdgid_in_idx)
        return terms

    def _counts_log_prob(self, in_tok: Tensor, counts: Tensor, pdgid_in_idx: Tensor) -> tuple[Tensor, Tensor]:
        """Returns log P(counts | incoming), (B,), and ``h_0``, (B, h_dim).

        This model's part of ``MultModelBase.log_prob``; ``losses`` uses it too.
        """
        logits, h_0 = self._teacher_logits(in_tok, counts, pdgid_in_idx)
        return log_softmax_at(logits, counts).sum(-1), h_0

    def _teacher_logits(self, in_tok: Tensor, counts: Tensor, pdgid_in_idx: Tensor) -> tuple[Tensor, Tensor]:
        """Runs the trunk over the true counts (teacher forcing); returns the count logits (B, S, P) and ``h_0``.

        Part of ``_counts_log_prob``.
        """
        h_in         = self._embed_incoming(in_tok, pdgid_in_idx)
        count_tokens = self.embd_in_(counts[:, :-1] + self._in_offsets)
        sequence     = torch.cat((h_in.unsqueeze(1), count_tokens), dim=1)
        out          = self.model(sequence, mask=None, condition=h_in)
        bias         = torch.where(self._possible, self.proj_out_b, float("-inf"))
        logits       = torch.einsum("bsh,shp->bsp", out, self.proj_out_w) + bias
        h_0          = out[:, 0] if self.pt_on_trunk else h_in   # legacy: in_embd
        return logits, h_0

    def _decode(self, in_tok: Tensor, pdgid_in_idx: Tensor, rng=None) -> Tensor:
        """Samples the counts (B, S) slot by slot, each fed back as the next token.

        This model's part of ``MultModelBase._sample_in_chunks``.
        """
        S      = self.rc.n_ptypes
        h_in   = self._embed_incoming(in_tok, pdgid_in_idx, rng)
        counts = in_tok.new_zeros(len(in_tok), S, dtype=torch.long)
        token  = h_in.unsqueeze(1)   # the incoming token first
        cache  = None
        for s in range(S):
            out, cache = self._trunk_step(token, h_in, cache)
            n_possible = self.rc.count_max[s] + 1
            W, b       = self.proj_out_w[s, :, :n_possible], self.proj_out_b[s, :n_possible]
            probs      = torch.softmax(out[:, -1] @ W + b, dim=-1)
            if self.rc.sample_tail:
                probs = without_tail(probs, self.rc.sample_tail)
            counts[:, s] = categorical(probs, rng, COUNT, s, n_ids=self.rc.n_counts)
            if s < S - 1:   # the count token of species s, read by the slots after it
                token = self.embd_in_(counts[:, s] + self._in_offsets[s]).unsqueeze(1)
        return counts

    # ---- plumbing ----------------------------------------------------------------------------------------------------

    def _first_output(self, h_in: Tensor) -> Tensor:
        """Returns ``h_0`` from the incoming token alone.

        The trunk is causal: slot 0 has the same output on this one-token sequence as on a whole one.

        This model's part of ``MultModelBase.passthrough_prob``.
        """
        if not self.pt_on_trunk: return h_in   # legacy
        return self.model(h_in.unsqueeze(1), mask=None, condition=h_in)[:, 0]

    def _trunk_step(self, token: Tensor, h_in: Tensor, cache) -> tuple:
        """Runs the trunk on the new ``token`` with the KV cache of the slots before it (None: the first slot).

        A wrapper around ``self.model``, the trunk. Part of ``_decode``.

        Returns:
            ``(out, cache)``: the outputs, and the cache grown by the token.
        """
        return self.model(token, mask=None, condition=h_in, return_intermediates=True, cache=cache,
                          input_not_include_cache=cache is not None)

    def _init_count_heads(self) -> None:
        """Initialises each slot's count head as ``nn.Linear(h_dim, n_counts)`` would, slot by slot.

        Part of ``_build``.
        """
        bound = 1.0 / self.rc.h_dim ** 0.5
        for s in range(self.rc.n_ptypes):
            nn.init.kaiming_uniform_(self.proj_out_w[s].mT, a=5 ** 0.5)
            nn.init.uniform_(self.proj_out_b[s], -bound, bound)

    def _no_decay(self) -> list[nn.Parameter]:
        """Returns the count heads, which train under AdamW without weight decay (module docstring).

        This model's part of ``Trainable._init_optimizer``.
        """
        return [self.proj_out_w, self.proj_out_b]
