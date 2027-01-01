"""Multiplicity-model paths that are not the recipe's, kept so that older configs and checkpoints still run unchanged:

```
InvModel        ``mm_conf.train_inverse``: the incoming species predicted from the outgoing set, which backs
                ``GenerateIn`` (``inverse_tensors``: its inputs, ``inverse_pid``: its inference). Its Encoder is
                bidirectional, which ``rotary_xpos`` does not allow
ResidualHead    ``passthrough_depth > 0``: the pass-through head as residual blocks
in_embd head    ``passthrough_on: in_embd`` (the config default): the pass-through head reads the incoming
                embedding instead of the trunk's first output; ``MultModel.pt_on_trunk``
```

The models reach each in one line.
"""

import torch
import torch.nn as nn
from x_transformers import ContinuousTransformerWrapper, Encoder

from legofmt.compat import fp32_attention_if_needed
from legofmt.geometry.geom_trafos import GeomTrafos


class ResidualHead(nn.Module):
    """The pass-through head as ``depth`` pre-norm residual blocks, each ``x + Linear(Mish(Linear(RMSNorm(x))))``.

    The read-out is ``Linear(RMSNorm(x))`` to one logit. It has the shape of the trunk's own computation at slot 0.
    """

    def __init__(self, h: int, d: int, depth: int):
        super().__init__()
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.RMSNorm(h), nn.Linear(h, d), nn.Mish(), nn.Linear(d, h))
            for _ in range(depth)
        ])
        self.out = nn.Sequential(nn.RMSNorm(h), nn.Linear(h, 1))

    def forward(self, x):
        for b in self.blocks:
            x = x + b(x)
        return self.out(x)


class InvModel(nn.Module):
    """The inverse model: a transformer that predicts the incoming species from the outgoing set and E_dep."""

    def __init__(self, rc):
        super().__init__()
        self.geom_trafos = GeomTrafos()
        self.register_buffer("pos_scale", rc.pos_scale, persistent=False)

        self.model = ContinuousTransformerWrapper(
            max_seq_len=rc.mm_conf.get("max_out_particles", 0) + 1,
            emb_dropout=rc.dropout,
            use_abs_pos_emb=rc.use_abs_pos_emb,
            post_emb_norm=rc.post_emb_norm,
            attn_layers=Encoder(
                dim=rc.inv_h_dim,
                depth=rc.inv_n_layers,
                heads=rc.inv_n_heads,
                attn_dropout=rc.dropout,
                ff_dropout=rc.dropout,
                dim_condition=rc.inv_h_dim,
                **rc.inv_model_args,
            ),
        )
        fp32_attention_if_needed(self.model, rc.inv_model_args)

        self.proj_in_ = nn.Linear(rc.in_dim, rc.inv_h_dim)
        self.embd_out_ = nn.Embedding(rc.ptypes.shape[0], rc.inv_h_dim)
        self.proj_cond_ = nn.Linear(1, rc.inv_h_dim)
        self.embd_query_ = nn.Parameter(torch.randn(rc.inv_h_dim) * 0.02)
        self.proj_pid_ = nn.Linear(rc.inv_h_dim, rc.n_ptypes_in)

    def proj_in(self, x):
        """Embeds the outgoing tokens, with their positions on the cuboid. Part of ``forward``."""
        return self.proj_in_(torch.cat((x[..., :-6], self.geom_trafos.to_cuboid(x[..., -6:], d=self.pos_scale)), -1))

    def forward(self, out_tok, out_pid_idx, out_mask, edep):
        """Predicts the logits of the incoming species.

        Used for generating an incoming particle, whose species has to be known first (e.g. ``inverse_pid``).

        Args:
            out_tok:     (B, K, in_dim), each outgoing token behind its event's conditioning scalars.
            out_pid_idx: (B, K), the outgoing species indices.
            out_mask:    (B, K) bool, the valid outgoing slots.
            edep:        (B,), the E_dep token.

        Returns:
            (B, n_ptypes_in).
        """
        tok = self.proj_in(out_tok) + self.embd_out_(out_pid_idx)
        out = self.model(
            tok, mask=out_mask, condition=self.proj_cond_(edep.unsqueeze(-1)),
            prepend_embeds=self.embd_query_.expand(tok.shape[0], 1, -1),
            prepend_mask=out_mask.new_ones(tok.shape[0], 1),
        )
        return self.proj_pid_(out[:, 0])


def inverse_tensors(ds, conds: torch.Tensor, ptypes: torch.Tensor) -> tuple:
    """Returns ``InvModel``'s inputs ``(out_tok, out_pid_idx, out_mask, edep)`` from the padded events ``ds``.

    Padding may be NaN, as in generated events: it is set to 0, for the encoder would spread it to every token.
    ``conds`` is (N, n_cond), the events' conditioning scalars; ``ptypes`` the sorted outgoing pdgids.

    Used for inferring the incoming species from the outgoing particles, in training (``_load_events``) and in
    generation (``generate_in``).
    """
    out_cc      = ds.f.out_cc.nan_to_num()
    out_tok     = torch.cat((conds.unsqueeze(1).expand(-1, out_cc.shape[1], -1), out_cc), dim=-1)
    out_pid_idx = torch.searchsorted(ptypes, ds.f.out_pid.long()).clamp(max=len(ptypes) - 1)
    return out_tok, out_pid_idx, ds.am.out_p.bool().clone(), ds.f.edep.clone()


@torch.no_grad()
def inverse_pid(model, out_tok, out_pid_idx, out_mask, edep) -> torch.Tensor:
    """Returns the incoming species index that the ``InvModel`` of a ``MultModel`` picks for an outgoing set.

    A wrapper around ``InvModel.forward``, with its arguments: returns the likeliest species.

    Used for generating an incoming particle, as the flow does not generate its species (``generate_in``).

    Raises:
        RuntimeError: a model without ``mm_conf.train_inverse``.
    """
    inv = getattr(model, "inv", None)   # a CountFlow has none
    if inv is None:
        raise RuntimeError("the multiplicity model was built without mm_conf.train_inverse, so it cannot predict the "
                           "incoming species: retrain it with train_inverse: true")
    return inv(out_tok, out_pid_idx, out_mask, edep).argmax(-1)
