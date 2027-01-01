"""Packed rows (``len_mode: pack``): several events share one row of the encoder's sequence.

```
row 0    | event 5, 40 tokens      | event 2, 24 |
row 1    | event 0, 33 tokens  | event 7, 30  |..|       rows of L = 64 slots; .: an empty slot
row 2    | event 3 | event 1 | event 6 |.........|

place     an event takes consecutive slots of one row (``first_fit_decreasing``)
network   every token is copied to its slot and embedded there, the encoder runs on the rows with attention only within
          an event, and the velocities are copied back (``CFMTrafo_x._packed``)
shapes    a compiled field sees a few shapes per L: the rows are padded up to a multiple of PAD_SLOTS / L (at least 2,
          at most 16), the events to a multiple of PAD_TOKENS / L (at least 8, at most 256); for L = 64: 16 and 256
```

Which events share rows:

```
training      (dl_conf) a batch of random events of at most len_pack tokens, whose tokens fill the share ``PACK_FILL``
              of len_max_tokens // len_pack rows (data/load/loader.py). The longer events are batched by length bucket.
              They are placed in rows too, of their bucket's length, about one per row, so that the flow-map teacher's
              random subsets of a batch (``flow_map.map_targets``) come in a few padded shapes
generation    (odeint_conf) those events of a batch that have at most len_pack tokens (``bucketing.group_events``)
```

An event has two lengths. ``len_pack`` is compared with its number of tokens in the batch; the rows are filled by its
number of tokens in the encoder's sequence, where with ``cond_pool`` the conditioning scalars are one token
(``CFMTrafo_x.seq_delta``). Of the row lengths tried, 64 slots ran the most tokens per second.

This is how the encoder runs the events. A ``PackedData``, a dataset stored without its padding, is something else
(``data/load/packed.py``).
"""

from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor

from legofmt.cfm.state import upload
from legofmt.numerics import ceil_div

PAD_SLOTS, PAD_TOKENS = 2048, 16384   # divided by L: the multiples that rows and events are padded up to


def first_fit_decreasing(lengths: np.ndarray, L: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Places events of ``lengths`` (B,) tokens into rows of ``L`` slots, first-fit decreasing.

    The events of one length are placed together, the longest first: each row, from the first on, takes as many as still
    fit. In numpy: torch's per-op overhead makes the many small steps 3x slower.

    Used for packing events tightly, as every empty slot costs computing time (``PackedRows``, ``_packed_groups``).

    Returns:
        ``(row, start, n_rows)``: each event's row and first slot in it, and the number of rows.
    """
    longest_first = np.argsort(-lengths, kind="stable")
    new_length_at = np.flatnonzero(np.diff(lengths[longest_first])) + 1

    B      = len(lengths)
    row    = np.empty(B, np.int64)
    start  = np.empty(B, np.int64)
    free   = np.full(B, L, np.int64)   # each row's empty slots; an event per row at worst
    n_rows = 0                         # the rows in use
    for events in np.split(longest_first, new_length_at):   # the events of one length
        length, count = int(lengths[events[0]]), len(events)
        n_open = n_rows + ceil_div(count, L // length)      # the rows in use, and enough new ones

        # e.g. 5 events of 20 tokens, and one row in use that has 30 of its 64 slots free:
        #   free [30, 64, 64]   fits [1, 3, 3]   left [5, 4, 1]   takes [1, 3, 1]
        #   own_row [0, 1, 1, 1, 2]   nth [0, 0, 1, 2, 0]   used [34, 0, 0, 0, 0]
        # per row
        fits  = free[:n_open] // length                     # how many of the events it has room for,
        left  = count - _sum_before(fits)                   # how many the rows before it leave over,
        takes = np.clip(left, 0, fits)                      # how many it takes

        # per event
        own_row = np.repeat(np.arange(n_open), takes)
        nth     = np.arange(count) - _sum_before(takes)[own_row]   # its number among those its row takes
        used    = L - free[own_row]                                # the row's slots taken by longer events
        row[events]   = own_row
        start[events] = used + nth * length

        free[:n_open] -= takes * length
        n_rows = max(n_rows, int(own_row[-1]) + 1)
    return row, start, n_rows


class PackedRows:
    """The layout of a batch (``state.BatchField``) whose events share rows of ``L`` slots.

    ```
    R              the number of rows, rounded up (module docstring)
    padded_events  (B',), the batch's events, then the last one again until B' is a round number too
    first_slot     (B',), each event's first slot, row * L + start; the extra slot R L (``Slots``) for the repeated ones
    ```

    Args:
        lengths: (B,), the events' lengths in the encoder's sequence, on the CPU.
        L:       the row length, the batch's length.
        device:  the batch's device.
    """

    def __init__(self, lengths: Tensor, L: int, device: torch.device) -> None:
        self.lengths, self.L, self.device = lengths, L, device
        B = len(lengths)
        row, start, n_rows = first_fit_decreasing(lengths.numpy(), L)
        # at least 2 rows: the encoder knows the condition's slot form by its batch size of 1 (``event_cond.py``)
        rows_multiple   = min(16, max(2, PAD_SLOTS // L))
        events_multiple = min(256, max(8, PAD_TOKENS // L))
        self.R   = _round_up(n_rows, to=rows_multiple)
        n_events = _round_up(B, to=events_multiple)

        extra_slot         = self.R * L
        first_slot         = np.full(n_events, extra_slot)
        first_slot[:B]     = row * L + start
        self.first_slot    = upload(torch.from_numpy(first_slot), device)
        self.padded_events = torch.arange(n_events, device=device).clamp(max=B - 1)

    def subset(self, events: Tensor) -> "PackedRows":
        """Returns the layout of the batch's ``events`` (indices on the CPU), placed anew.

        Used for not computing on empty slots when only some of a batch's events are needed (``BatchField.subset``).
        """
        return PackedRows(self.lengths[events], self.L, self.device)

    def run(self, model, x: Tensor, t: Tensor, mask: Tensor, attn_mask: Tensor, types: Tensor, pdgids: Tensor,
            d: Tensor | None = None) -> Tensor:
        """Runs ``model`` (``ProjectModel``) on the packed rows; the arguments and the velocity are the batch's.

        Used for faster training and generation when many events are short (``BatchField.__call__``).
        """
        def pad(a):
            is_per_event = a is not None and a.dim() > 0   # False: one time for the whole batch, or no step size
            return a.index_select(0, self.padded_events) if is_per_event else a
        v = model(pad(x), pad(t), mask=pad(mask), attn_mask=pad(attn_mask), types=types, pdgids=pad(pdgids), d=pad(d),
                  pack=(self.first_slot, self.R))
        return v[:len(self.lengths)]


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


# ---- plumbing --------------------------------------------------------------------------------------------------------

def _sum_before(n: np.ndarray) -> np.ndarray:
    """Returns, for each element of ``n``, the sum of those before it. Part of ``first_fit_decreasing``."""
    return np.cumsum(n) - n


def _round_up(n: int, to: int) -> int:
    """Rounds ``n`` up to a multiple of ``to``.

    Part of ``PackedRows.__init__``: batches then come in only a few shapes, which saves compile time.
    """
    return ceil_div(n, to) * to


# ---- temporary: old names that files still use until they change too -------------------------------------------------

class Packer:
    """What ``main/train_step.py`` and ``cfm/flow_map.py`` still call: the field on packed rows."""

    def __init__(self, model, lengths, L, device):
        self.model, self.rows = model, PackedRows(torch.as_tensor(lengths), L, device)

    def on(self, events):
        return Packer(self.model, self.rows.lengths[events], self.rows.L, self.rows.device)

    def __call__(self, x, t, **batch):
        return self.rows.run(self.model, x, t, **batch)
