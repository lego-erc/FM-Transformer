"""Packed rows (``dl_conf.len_mode: pack``): several events share one row of the encoder's sequence.

```
batch    random events of at most len_pack tokens, until their sequence tokens fill PACK_FILL of
         len_max_tokens // len_pack rows of len_pack slots (``LengthBucketBatchSampler`` with ``pack_delta``);
         longer events are batched by length bucket, as in len_mode group, and placed in rows of their bucket's
         length (about one per row): the flow-map teacher's random subsets of a batch (``flow_map._rung_targets``)
         then come in padded shapes too, where unpadded each new size compiled a new graph (~15 s, 08.12.2026)
place    first-fit decreasing of the events' sequence lengths into the rows (``ffd``), on the CPU from the lengths the
         transfer hook keeps there (~1.4 ms for 2900 events)
field    each event's tokens are copied into its slots, embedded there, the encoder runs on the rows with attention
         only within an event, the velocities are copied back (``CFMTrafo_x._packed``)
shapes   rows and events are padded up to multiples of about PAD_SLOTS / L and PAD_TOKENS / L (L 64: 16 and 256): a few
         compiled graphs per L, little padding at any
generate odeint_conf.len_mode pack: a batch's events of at most len_pack tokens, in pieces of at most
         ``solvers.GEN_SLOTS`` slots (``Solvers._solve_by_length``); the longer ones by length bucket
```

A sequence token is a token the encoder runs on: with ``cond_pool`` the conditioning scalars are one pooled token
(``CFMTrafo_x.seq_delta``). Rows of 64 measured fastest (Ar, H100, 08.12.2026): rows of 48 and 80 ran 6 % and 11 %
fewer real tokens per second, rows of 128 on P3 35 % fewer.
"""

from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor

PAD_SLOTS, PAD_TOKENS = 2048, 16384   # a placement is padded up to multiples of about this many slots / event tokens
PACK_FILL = 0.97                      # a pack batch's tokens fill at most this share of its rows' slots


def ffd(n: np.ndarray, L: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Places events of ``n`` (B,) tokens into rows of ``L`` slots, first-fit decreasing.

    The events of one length are placed together: each open row takes as many as fit, from the first row on, and the
    rest open new rows. In numpy: torch's per-op overhead makes the ~60 small steps 3x slower (VOCABULARY.md).

    Returns:
        ``(row, start, R)``: each event's row and first slot in it, and the number of rows.
    """
    order = np.argsort(-n, kind="stable")
    s, B = n[order], len(n)
    row, start, cap, R = np.empty(B, np.int64), np.empty(B, np.int64), np.zeros(B, np.int64), 0
    edges = np.flatnonzero(np.diff(s)) + 1
    for f0, f1 in zip(np.r_[0, edges], np.r_[edges, B]):        # the events of one length, longest first
        l, c = int(s[f0]), int(f1 - f0)
        fits = cap[:R] // l
        take = np.clip(c - (np.cumsum(fits) - fits), 0, fits)   # how many of them each open row takes
        placed = int(take.sum())
        if placed:
            bins = np.repeat(np.arange(R), take)
            k = np.arange(placed) - np.repeat(np.cumsum(take) - take, take)
            row[f0:f0 + placed], start[f0:f0 + placed] = bins, L - cap[bins] + k * l
            cap[:R] -= take * l
        rest = c - placed
        if rest:                                                # the others open new rows
            q, k = L // l, np.arange(rest)
            nb = -(-rest // q)
            row[f0 + placed:f1], start[f0 + placed:f1] = R + k // q, (k % q) * l
            cap[R:R + nb] = L - np.bincount(k // q, minlength=nb) * l
            R += nb
    r, st = np.empty(B, np.int64), np.empty(B, np.int64)
    r[order], st[order] = row, start
    return r, st, R


def upload(t: Tensor, device: torch.device) -> Tensor:
    """Copies the CPU tensor ``t`` to ``device`` without making the CPU wait for the GPU (pinned, non-blocking).

    A plain ``.to(device)`` waits for every kernel queued before it: one such wait per training step cost packed
    training 30 % of its steps per second (08.12.2026).
    """
    return t.pin_memory().to(device, non_blocking=True) if device.type == "cuda" else t.to(device)


class Packer:
    """The field on a batch's events placed in rows: called as ``ProjectModel`` is, on (B, L) per-event tensors.

    ```
    at       (Bp,): each event's first slot, row * L + start; R L for the Bp - B padding events (copies of the last)
    R        the rows and Bp the events, padded up (``PAD_SLOTS``, ``PAD_TOKENS``)
    ```

    Args:
        model:   the field (``ProjectModel``, compiled or not).
        n:       (B,) numpy, the events' sequence tokens.
        L:       the row length, the batch's length.
        device:  the batch's device.
    """

    def __init__(self, model, n: np.ndarray, L: int, device: torch.device) -> None:
        row, start, R = ffd(n, L)
        b = len(n)
        # at least 2 rows: the encoder tells the slot form of the condition by its single row (``event_cond.py``)
        rows, events = min(16, max(2, PAD_SLOTS // L)), min(256, max(8, PAD_TOKENS // L))
        Bp = -(-b // events) * events
        self.model, self.n, self.L, self.device = model, n, L, device
        self.R = -(-R // rows) * rows
        at = np.full(Bp, self.R * L, np.int64)
        at[:b] = row * L + start
        self.at = upload(torch.from_numpy(at), device)
        self.fill = torch.arange(Bp, device=device).clamp(max=b - 1)

    def on(self, idx: Tensor) -> "Packer":
        """Returns the field on the events ``idx`` (CPU indices) of this batch, placed anew."""
        return Packer(self.model, self.n[idx.numpy()], self.L, self.device)

    def __call__(self, x: Tensor, t: Tensor, mask: Tensor, attn_mask: Tensor, types: Tensor, pdgids: Tensor | None = None,
                 d: Tensor | None = None) -> Tensor:
        b = len(self.n)
        pad = lambda q: q.index_select(0, self.fill) if torch.is_tensor(q) and q.dim() and len(q) == b else q
        v = self.model(pad(x), pad(t), mask=pad(mask), attn_mask=pad(attn_mask), types=types, pdgids=pad(pdgids),
                       d=pad(d), pack=(self.at, self.R))
        return v[:b]


class Slots(NamedTuple):
    """Holds the slot of each of a batch's (B, L) tokens in ``R`` rows of ``L`` slots.

    One extra slot past the rows, number R L, takes every token that is not in the encoder's sequence, such as the
    padding. What ``pack`` puts there is never used.
    """
    slot: Tensor   # (B L,), each token's slot
    R: int
    L: int

    def pack(self, tokens: Tensor) -> Tensor:
        """Copies ``tokens`` (B, L, C) to their slots: (R L + 1, C), 0 in an empty slot.

        Used for not spending time on padding inside the network (``CFMTrafo_x._packed``).
        """
        extra_slot = self.R * self.L
        slots      = tokens.new_zeros(extra_slot + 1, tokens.shape[-1])
        return slots.index_copy(0, self.slot, tokens.flatten(0, 1))

    def rows(self, slots: Tensor) -> Tensor:
        """Shapes the ``slots`` (R L + 1, ...) into rows, (R, L, ...), without the extra slot.

        Used for running an ordinary transformer on several events per row (``CFMTrafo_x._packed``).
        """
        return slots[:-1].unflatten(0, (self.R, self.L))

    def unpack(self, rows: Tensor) -> Tensor:
        """Copies ``rows`` (R, L, C) back to the tokens: (B, L, C), 0 for a token outside the sequence.

        Used for handing the loss and the solver each event on its own again (``CFMTrafo_x._packed``).
        """
        zeros = rows.new_zeros(1, rows.shape[-1])   # the extra slot, which the tokens outside the sequence read
        slots = torch.cat((rows.flatten(0, 1), zeros))
        return slots.index_select(0, self.slot).unflatten(0, (-1, self.L))


def token_slots(in_sequence: Tensor, first_slot: Tensor, R: int) -> Slots:
    """Returns the slot of each token of a batch: an event's tokens take consecutive slots from its first one on.

    Used for letting several events share a row without mixing up their tokens (``CFMTrafo_x._packed``).

    Args:
        in_sequence: (B, L) bool, the tokens the encoder runs on; the others go to the extra slot (``Slots``).
        first_slot:  (B,), each event's first slot; R L for an event without a place (``PackedRows``).
        R:           the number of rows.
    """
    L          = in_sequence.shape[1]
    extra_slot = R * L
    has_place  = in_sequence & (first_slot < extra_slot).unsqueeze(1)
    nth        = in_sequence.cumsum(1) - 1     # a token's number in its event's sequence
    slot       = torch.where(has_place, first_slot.unsqueeze(1) + nth, extra_slot)
    return Slots(slot.flatten(), R, L)
