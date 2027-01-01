"""The flow's network: a transformer over the event's tokens that predicts their velocity.

```
tokens     x_0 .. x_(L-1)                                       the event's tokens (data/struct.py)

time       emb(t, d) = sinusoid(t) + step_gain sin(d freqs_d)   t, d: the event's time and step size
           emb_i     = emb(t, d) on a generated token, emb(1, 0) on a conditioning one

embed      h_i = mean_k(W_k[c_ik] x_i + b_k[c_ik]) + emb_i      c_i1, c_i2, c_i3: token i's mask value, its type and
                                                                its species index; W_k and b_k hold
                                                                one projection into h_dim for each value of c_ik

encoder    h   = Encoder(h | emb)                               every block's adaptive RMSNorm / layer scale reads emb_i

read-out   v_i = mean_k(V_k[c_ik] h_i + a_k[c_ik])              on a generated token, 0 on a conditioning one

project    v_i onto the tangent space at x_i                    by ``ProjectModel`` around it (project_model.py)
```

A generated token (``mask == 1``) is one the flow moves: the outgoing tokens, the E_dep token. A conditioning token
holds data and is not moved, so its time embedding is that of ``t = 1, d = 0``: the conditioning scalar tokens, the
incoming token.

The embedding and the read-out use no matmul: in TF32 or bf16 one is off by ~1e-3 of its input, as much as the smallest
difference between two inputs that the network can resolve.

Five parts are optional, each with its key of ``model_conf.model_args``:

```
step_cond      the d term of emb(t, d)                          a flow map's step (flow_map.py)
energy_feats   h_i = h_i + EnergyEmbed(x)_i                     an outgoing token's energy in MeV (energy_embed.py)
cond_pool      h_0 = CondPool(scalars) + emb(1, 0)              the conditioning scalars as one token, in token 0's
                                                                place; their other tokens leave (cond_pool.py)
geom_encoder   h_g = GeomEncoder() + emb(1, 0)                  K conditioning tokens in front of the event's, a summary
                                                                of a layered stack (geom_encoder.py); by default the
                                                                scalars' tokens are masked out; not with cond_pool
lat_dim        h_z = lat_in z + emb(t, d)                       one generated token in front of all: the event's latent
               v_z = lat_out h_z                                z (edep_ae.py)

sequence       [h_z | h_g1 .. h_gK | h_0, h_1 .. h_(L-1)]       what the encoder runs on; the last part with cond_pool:
                                                                [h_0, E_dep, incoming, outgoing_1 ..]
```

The encoder is an x-transformers ``Encoder``. With ``len_mode: pack`` it runs on rows that hold several events each,
with attention only within an event (``_packed``, ``packing.py``). The options ``time_cond: false``, ``dim_in_out``,
``grad_ckpt`` and per-token times are legacy (``legacy/cfm_trafo_x.py``).
"""

from __future__ import annotations

from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from x_transformers import ContinuousTransformerWrapper, Encoder

from legofmt.cfm.cond_pool import CondPool
from legofmt.cfm.energy_embed import EnergyEmbed
from legofmt.cfm.event_cond import patch_adaptive_norms, per_event_condition, slot_condition
from legofmt.cfm.geom_encoder import GeomEncoder
from legofmt.cfm.packing import token_slots
from legofmt.compat import fp32_attention_if_needed, rename_legacy_params
from legofmt.data.struct import EDEP_TOKEN, n_prefix
from legofmt.legacy.cfm_trafo_x import init_options, legacy_forward, needs_legacy

_IN, _OUT = 0, 1   # ``cond_w_*`` holds a value's two projections along its second axis: W into h_dim, V out of it


class CFMTrafo_x(nn.Module):
    """The flow's network: a transformer over the event's tokens (module docstring).

    Its arguments are the config's ``model_conf.model_args``; those it does not name go to the x-transformers
    ``Encoder``, which needs an adaptive norm or layer scale (e.g. ``use_adaptive_rmsnorm: true``) to read the time.
    The README lists them except ``nvtypes``, the number of mask values (2: conditioning and generated),
    ``xavier_gain``, a factor on the initial projections, ``lat_dim``, which the config sets to the ``edep_ae``'s K, and
    the legacy options. The token layout (``struct.set_layout``) must be the model's when it is built.
    """

    def __init__(
        self,
        h_dim: int = 256,
        *,
        nlayers: int = 4,
        nhead: int = 8,
        ff_mult: int = 1,
        dropout: float = 0.1,
        max_seq_l: int = 9,
        in_dim: int = 7,
        nvtypes: int = 2,
        ntypes: int | None = 4,
        npdgids: int = 1,
        xavier_gain: float = 1.0,
        step_cond: bool = False,
        energy_feats: dict | None = None,
        cond_pool: bool = False,
        geom_encoder: dict | None = None,
        lat_dim: int = 0,
        time_cond: bool = True,
        dim_in_out: int | None = None,
        grad_ckpt: bool = False,
        **kwargs,
    ) -> None:
        super().__init__()
        self.h_dim    = h_dim
        self.ntypes   = max_seq_l if ntypes is None else ntypes
        self.npdgids  = npdgids
        self.n_prefix = n_prefix()
        scalar_tokens = [i for i in range(self.n_prefix) if i != EDEP_TOKEN]
        self.register_buffer("scalar_tokens", torch.tensor(scalar_tokens), persistent=False)

        # The parts, in the order that fixes the initial weights a seed gives.
        self.geom      = GeomEncoder(h_dim=h_dim, **geom_encoder) if geom_encoder else None
        self.cond_pool = CondPool(len(scalar_tokens), h_dim) if cond_pool else None

        # the encoder; ``vf`` is a checkpoint key, and in ``ProjectModel`` the name of this whole network
        self.vf = ContinuousTransformerWrapper(
            dim_in=dim_in_out, dim_out=dim_in_out,   # legacy; None: no projection into and out of the encoder
            max_seq_len=max_seq_l, emb_dropout=dropout, use_abs_pos_emb=False,
            attn_layers=Encoder(dim=h_dim, depth=nlayers, heads=nhead, ff_mult=ff_mult, dim_condition=h_dim,
                                attn_dropout=dropout, ff_dropout=dropout, **kwargs))
        fp32_attention_if_needed(self.vf, kwargs)
        # whether the encoder's norms are patched to take an event's two conditions once, not per token (event_cond.py)
        self._per_event_cond = time_cond and patch_adaptive_norms(self.vf.attn_layers)

        self.lat_dim = lat_dim
        if lat_dim:
            self.lat_in  = nn.Linear(lat_dim, h_dim)
            self.lat_out = nn.Linear(h_dim, lat_dim)
            nn.init.zeros_(self.lat_out.weight)   # an untrained latent has no velocity
            nn.init.zeros_(self.lat_out.bias)
        self.energy = EnergyEmbed(h_dim, npdgids, **energy_feats) if energy_feats is not None else None

        # The projections into h_dim and out of it, a row per mask value, per type and per species: cond_w = [W, V],
        # (rows, 2, h_dim, in_dim), cond_bi = b, (rows, h_dim), and cond_bo = a, (rows, in_dim).
        size = (h_dim, in_dim, xavier_gain)
        self.cond_w_mask,   self.cond_bi_mask,   self.cond_bo_mask   = _in_out_projections(nvtypes, *size)
        self.cond_w_types,  self.cond_bi_types,  self.cond_bo_types  = _in_out_projections(self.ntypes, *size)
        self.cond_w_pdgids, self.cond_bi_pdgids, self.cond_bo_pdgids = _in_out_projections(npdgids, *size)
        self._register_load_state_dict_pre_hook(rename_legacy_params)

        # The time embedding: t's frequencies fall from h_dim to ~1e-4 h_dim, d's rise from 2 pi to 16 pi.
        self.register_buffer("freqs", h_dim * 1e-4 ** (torch.arange(h_dim) / h_dim))
        self.register_buffer("mask_freqs", torch.arange(h_dim) % 2)   # 1: the channel holds the sine, 0: the cosine
        self.step_cond = step_cond
        if step_cond:
            self.register_buffer("freqs_d", 2 * torch.pi * 2 ** (torch.arange(h_dim) * 3.0 / h_dim), persistent=False)
            self.step_gain = nn.Parameter(torch.zeros(1))

        init_options(self, time_cond, dim_in_out, grad_ckpt)   # legacy

    # temporary: main/modules.py still sets the energy scale by these names
    energy_lrange = property(lambda self: self.energy.log_range)
    energy_margin = property(lambda self: self.energy.margin)
    energy_zoom   = property(lambda self: self.energy.zoom, lambda self, zoom: setattr(self.energy, "zoom", zoom))

    # ---- the velocity ------------------------------------------------------------------------------------------------

    def forward(
        self,
        x: Tensor,
        mask: Tensor,
        attn_mask: Tensor,
        types: Tensor,
        pdgids: Tensor,
        t: Tensor | None = None,
        d: Tensor | None = None,
        z: Tensor | None = None,
        pack: tuple[Tensor, int] | None = None,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """Predicts the velocity ``v`` of every token.

        Used for turning a sample of the prior into an event, step by step (``ProjectModel.forward``).

        Args:
            x:         (B, L, in_dim), the tokens.
            mask:      (B, L), 1 on generated tokens.
            attn_mask: (B, L) bool, False on padding.
            types:     (1, L), each position's type index.
            pdgids:    (B, L, 1), each token's species index.
            t:         (B or 1, 1), the event's time; None only with ``time_cond: false`` (legacy).
            d:         (B or 1, 1), the event's step size; None: 0. Read only with ``step_cond``.
            z:         (B, lat_dim), the event's latent; only with ``lat_dim``.
            pack:      ``(first_slot, R)``: the encoder runs on R packed rows (``_packed``); None: on the events' own.

        Returns:
            ``v`` (B, L, in_dim), zero on conditioning tokens; with ``lat_dim`` the pair ``(v, v_z)``, ``v_z``
            (B, lat_dim) the latent's velocity.
        """
        if needs_legacy(self, t, d): return legacy_forward(self, x, mask, attn_mask, types, pdgids, t, d, z)   # legacy
        if pack is not None: return self._packed(x, mask, attn_mask, types, pdgids, t, d, *pack)
        gen              = mask == 1
        entry            = self._table_entry(mask, types, pdgids)
        emb_con, emb_gen = self._time_conditions(t, d, len(x))                    # emb(1, 0), emb(t, d)
        emb              = torch.where(gen.unsqueeze(-1), emb_gen, emb_con)

        h = self._embed(x, entry) + emb
        if self.energy is not None: h = h + self.energy(x, pdgids, gen)

        seq = EncoderInput(h, emb, gen, attn_mask)                                # the options make it [h_z | h_g | h]
        if self.cond_pool is not None:
            seq = self._pool_scalars(seq, x, emb_con)
        if self.geom is not None:
            if self.geom.hide_scalars: seq = seq.hide(self.scalar_tokens)
            seq = seq.prepend(self.geom(), emb_con, generated=False)
        if self.lat_dim:
            h_z = self.lat_in(z.to(h.dtype)).unsqueeze(1)
            seq = seq.prepend(h_z, emb_gen, generated=True)

        condition = seq.emb                                                       # per token,
        if self._per_event_cond:                                                  # or in three rows per event:
            condition = per_event_condition(seq.emb, emb_con, emb_gen, seq.gen)   # emb_con, emb_gen and gen
        h = self.vf.attn_layers(self.vf.emb_dropout(seq.h), mask=seq.attended, condition=condition)

        v = self._read_out(self._align_with_batch(h, x.shape[1]), gen, entry)
        if self.lat_dim:
            h_z = h[:, 0]   # the latent's token is the first
            return v, self.lat_out(h_z)
        return v

    def _packed(self, x: Tensor, mask: Tensor, attn_mask: Tensor, types: Tensor, pdgids: Tensor, t: Tensor,
                d: Tensor | None, first_slot: Tensor, R: int) -> Tensor:
        """Predicts the velocity as ``forward`` does, with the encoder on ``R`` rows of L slots, several events per row.

        The tokens are copied to their slots first and embedded there, as R L is well below B L. Event b's tokens take
        consecutive slots from ``first_slot[b]`` on (``packing.token_slots``); an event with ``first_slot[b] = R L`` has
        no place, and its velocity is 0. Arguments as ``forward``'s; not with ``geom_encoder`` or ``lat_dim``
        (``legofmt/config_checks.py``; generation: ``Solvers._packs_rows``).

        Part of ``forward``, for ``pack``: short events need little padding this way.
        """
        B, L             = mask.shape
        gen              = mask == 1
        entry            = self._table_entry(mask, types, pdgids)
        event            = torch.arange(1, B + 1, device=x.device).unsqueeze(1).expand(B, L)   # b, counted from 1
        emb_con, emb_gen = self._time_conditions(t, d, B)

        # where the tokens go
        in_sequence = attn_mask
        if self.cond_pool is not None:   # the scalars are one token there, their first
            in_sequence = attn_mask.index_fill(1, self.scalar_tokens[1:], False)
        slots     = token_slots(in_sequence, first_slot, R)
        per_token = torch.stack((entry, event, gen.long()), dim=-1)
        slot_entry, slot_event, slot_gen = slots.pack(per_token).unbind(-1)    # (R L + 1,) each: every slot, then the
                                                                               # extra one; all 0 in an empty slot

        # embedded there
        emb_table = torch.cat((emb_con[:1, 0], emb_gen[:, 0]))     # row 0: emb(1, 0), row b: event b's emb(t, d)
        pick      = slot_event * slot_gen                          # each slot's row: b on a generated token, else 0
        emb       = emb_table.index_select(0, pick)
        h         = self._embed(slots.pack(x), slot_entry) + emb
        if self.energy is not None:
            log_energies = self.energy.log_energies(x, pdgids, gen)
            h = h + self.energy.embed(slots.pack(log_energies))
        if self.cond_pool is not None:
            pooled = self._pooled_token(x, emb_con)[:, 0]
            h = h.index_copy(0, first_slot, pooled)            # an event's first slot is its first scalar's

        # the encoder, with attention only within an event
        row_event  = slots.rows(slot_event)                                    # (R, L)
        same_event = (row_event.unsqueeze(2) == row_event.unsqueeze(1)) & (row_event > 0).unsqueeze(1)     # (R, L, L)
        condition  = slots.rows(emb)                                           # per slot,
        if self._per_event_cond:                                               # or as the table and each slot's row
            condition = slot_condition(emb_table, pick[:-1])                   # ([:-1]: without the extra slot)
        h = self.vf.attn_layers(self.vf.emb_dropout(slots.rows(h)), attn_mask=same_event.unsqueeze(1),
                                condition=condition)

        v = self._read_out(h, slots.rows(slot_gen), slots.rows(slot_entry))
        return slots.unpack(v)

    # ---- the embeddings and the read-out -----------------------------------------------------------------------------

    def _embed(self, x: Tensor, entry: Tensor) -> Tensor:
        """Embeds the tokens ``x`` (..., in_dim): ``h_i = mean_k(W_k[c_ik] x_i + b_k[c_ik])``, (..., h_dim).

        ``entry`` (...) is each token's entry in the table of ``_look_up`` (``_table_entry``).

        Shared by ``forward``, ``_packed`` and ``legacy_forward``.
        """
        W  = self._look_up(entry, self.cond_w_mask[:, _IN], self.cond_w_types[:, _IN], self.cond_w_pdgids[:, _IN])
        b  = self._look_up(entry, self.cond_bi_mask, self.cond_bi_types, self.cond_bi_pdgids)
        Wx = (W * x.unsqueeze(-2)).sum(-1)
        return (Wx + b) / 3

    def _read_out(self, h: Tensor, gen: Tensor, entry: Tensor) -> Tensor:
        """Reads the velocity out of ``h`` (..., h_dim): ``v_i = mean_k(V_k[c_ik] h_i + a_k[c_ik])``, (..., in_dim).

        Zero outside ``gen`` (...), the generated tokens; ``entry`` as in ``_embed``.

        Shared by ``forward``, ``_packed`` and ``legacy_forward``.
        """
        V  = self._look_up(entry, self.cond_w_mask[:, _OUT], self.cond_w_types[:, _OUT], self.cond_w_pdgids[:, _OUT])
        a  = self._look_up(entry, self.cond_bo_mask, self.cond_bo_types, self.cond_bo_pdgids)
        Vh = (V * h.unsqueeze(-1)).sum(-2)   # V is stored transposed
        return gen.unsqueeze(-1) * ((Vh + a) / 3)

    def _time_emb(self, t: Tensor, d: Tensor | None) -> Tensor:
        """Computes ``emb(t, d) = sinusoid(t) + step_gain sin(d freqs_d)``: (..., h_dim) for ``t`` and ``d`` (...).

        ``d`` None is 0. Without ``step_cond`` there is no ``d`` term.

        Used for telling the network the time and step size, as the velocity depends on both
        (e.g. ``_time_conditions``).
        """
        phase   = t.unsqueeze(-1) * self.freqs
        use_sin = self.mask_freqs.bool()
        emb     = torch.where(use_sin, torch.sin(phase), torch.cos(phase))
        if self.step_cond and d is not None:
            emb = emb + self.step_gain * torch.sin(d.unsqueeze(-1) * self.freqs_d)
        return emb

    # ---- the encoder's sequence --------------------------------------------------------------------------------------

    @property
    def seq_delta(self) -> int:
        """The change in an event's number of tokens from the batch to the encoder's sequence; 0 without ``cond_pool``.

        ``cond_pool`` makes the conditioning scalars' tokens one: -3 for density, Z, A and size. The latent and geometry
        tokens in front do not count.

        Used for packing as many events into one row as really fit (e.g. ``Solvers._groups``).
        """
        return 1 - len(self.scalar_tokens) if self.cond_pool is not None else 0

    def _pooled_token(self, x: Tensor, emb_con: Tensor) -> Tensor:
        """Pools the conditioning scalars of an event (density, Z, A, size, ...) into one token: (B, 1, h_dim).

        A wrapper around ``CondPool``: picks the scalars, each channel 0 of its own token in ``x``, and adds the time
        embedding ``emb_con``. Shared by ``_pool_scalars`` and ``_packed``.
        """
        return self.cond_pool(x[:, self.scalar_tokens, 0]).to(emb_con.dtype) + emb_con

    def _pool_scalars(self, seq: EncoderInput, x: Tensor, emb_con: Tensor) -> EncoderInput:
        """Replaces the sequence's conditioning scalar tokens by the pooled token, which takes token 0's place.

        Part of ``forward``.
        """
        h = torch.cat((self._pooled_token(x, emb_con), seq.h[:, 1:]), dim=1)
        return seq._replace(h=h).without(EDEP_TOKEN + 1, self.n_prefix)

    def _align_with_batch(self, h: Tensor, L: int) -> Tensor:
        """Lines the encoder's output up with the batch's ``L`` tokens again: (B, L, h_dim).

        The tokens put in front (latent, geometry) are cut off. The scalar tokens that ``_pool_scalars`` took out get 0:
        no velocity is read from a conditioning token.

        Part of ``forward``.
        """
        if self.cond_pool is None:
            return h[:, -L:]
        n_own      = L + self.seq_delta
        own        = h[:, -n_own:]   # [pooled, E_dep, incoming, outgoing ..]: the others stood after E_dep
        up_to_edep = own[:, :EDEP_TOKEN + 1]
        after_edep = own[:, EDEP_TOKEN + 1:]
        taken_out  = own.new_zeros(len(own), L - n_own, own.shape[-1])
        return torch.cat((up_to_edep, taken_out, after_edep), dim=1)

    # ---- plumbing ----------------------------------------------------------------------------------------------------

    def _table_entry(self, mask: Tensor, types: Tensor, pdgids: Tensor) -> Tensor:
        """Returns each token's entry in the table of all (mask value, type, species) combinations (``_look_up``).

        (B, L) int64, from ``forward``'s arguments. The species index is 0 on a prefix token, on an unknown species and
        on padding.

        Shared by ``forward``, ``_packed`` and ``legacy_forward``.
        """
        species = pdgids.reshape(mask.shape).long()
        return (mask.long() * self.ntypes + types.long()) * self.npdgids + species

    def _look_up(self, entry: Tensor, by_mask: Tensor, by_type: Tensor, by_species: Tensor) -> Tensor:
        """Looks up each token's combination of mask value, type and species in the embedding table.

        The table has a row for every combination, ``by_mask[c_i1] + by_type[c_i2] + by_species[c_i3]``, and ``entry``
        is the number of the token's row. A row is a projection, ``W`` or ``V`` (h_dim, in_dim), or its bias, ``b`` or
        ``a``.

        One lookup in the table of all combinations, not one in each of the three: the backward would then add thousands
        of tokens' gradients to the 2 rows of ``by_mask``, which serialises them on the GPU.

        Shared by ``_embed`` and ``_read_out``.
        """
        by_mask = by_mask.unsqueeze(1).unsqueeze(1)                    # (masks, 1, 1, *row)
        by_type = by_type.unsqueeze(1)                                 # (types, 1, *row)
        table   = (by_mask + by_type + by_species).flatten(0, 2)       # (entries, *row), in _table_entry's order
        return F.embedding(entry, table.flatten(1)).unflatten(-1, table.shape[1:])

    def _time_conditions(self, t: Tensor, d: Tensor | None, B: int) -> tuple[Tensor, Tensor]:
        """Returns ``emb(1, 0)``, the conditioning tokens' time embedding, and ``emb(t, d)``, the generated ones'.

        Each is (B, 1, h_dim).

        Shared by ``forward`` and ``_packed``.
        """
        t_data  = t.new_ones(1, 1)
        emb_con = self._time_emb(t_data, None)
        emb_gen = self._time_emb(t, d)
        return emb_con.expand(B, 1, -1), emb_gen.expand(B, 1, -1)


class EncoderInput(NamedTuple):
    """The encoder's input, ``n`` tokens per event."""
    h:        Tensor   # (B, n, h_dim), the embedded tokens
    emb:      Tensor   # (B, n, h_dim), their time embeddings, which h includes: the condition of the encoder's norms
    gen:      Tensor   # (B, n) bool, the generated tokens
    attended: Tensor   # (B, n) bool, the tokens that are attended to

    def prepend(self, tokens: Tensor, emb: Tensor, generated: bool) -> EncoderInput:
        """Puts ``tokens`` (B or 1, K, h_dim) in front of the sequence and adds their time embedding ``emb`` to them.

        ``emb`` is (B, 1, h_dim); ``generated`` tells whether the flow generates these tokens.

        Used for layered targets, which need extra tokens for the layers and their deposits (``CFMTrafo_x.forward``).
        """
        K   = tokens.shape[1]
        emb = emb.expand(-1, K, -1)
        return EncoderInput(h=torch.cat((tokens.to(self.h.dtype) + emb, self.h), dim=1),
                            emb=torch.cat((emb, self.emb), dim=1),
                            gen=F.pad(self.gen, (K, 0), value=generated),
                            attended=F.pad(self.attended, (K, 0), value=True))

    def without(self, start: int, end: int) -> EncoderInput:
        """Takes the tokens ``start`` .. ``end - 1`` out.

        Used for not spending time on tokens that the encoder can do without (``CFMTrafo_x._pool_scalars``).
        """
        return EncoderInput(*(torch.cat((s[:, :start], s[:, end:]), dim=1) for s in self))

    def hide(self, tokens: Tensor) -> EncoderInput:
        """Masks the tokens at the positions ``tokens`` out of the attention; they stay in the sequence.

        Used for describing a layered target by its layers, not by one material (``CFMTrafo_x.forward``).
        """
        return self._replace(attended=self.attended.index_fill(1, tokens, False))


def _in_out_projections(n: int, h_dim: int, in_dim: int, gain: float) -> tuple[nn.Parameter, ...]:
    """Creates a projection into ``h_dim``, ``W x + b``, and one out of it, ``V h + a``, for each of ``n`` values.

    Returns ``[W, V]`` (n, 2, h_dim, in_dim), ``b`` (n, h_dim) and ``a`` (n, in_dim). ``W`` and ``V`` have ``3 ** 0.5``
    times Xavier's std, so that the mean of three projections has Xavier's; the biases start at zero.

    Part of ``CFMTrafo_x.__init__``: one call each for the mask values, the types and the species.
    """
    xavier_std = (2.0 / (in_dim + h_dim)) ** 0.5
    W_and_V    = torch.empty(n, 2, h_dim, in_dim).normal_(std=gain * 3 ** 0.5 * xavier_std)
    return nn.Parameter(W_and_V), nn.Parameter(torch.zeros(n, h_dim)), nn.Parameter(torch.zeros(n, in_dim))
