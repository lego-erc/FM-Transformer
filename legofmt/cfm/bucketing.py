"""Length buckets: how the field runs events of different lengths on little padding, and on few shapes.

The field takes a rectangle of events x tokens; an event has between ``n_prefix + 1`` and ``max_seq_l`` tokens. So a
batch is cut to a bucket length, the smallest one that holds its longest event, and then run in a layout:

```
training   (dl_conf.len_mode)
  group    as it is: the sampler batches events of one bucket together     data/load/loader.py
  split    sorted by length, in len_split pieces, each at its own bucket   ``Pieces``
  pack     several events to a row                                         ``PackedRows`` (packing.py)

generation (odeint_conf)
  a batch is cut to groups of events of similar length (``group_events``), which are solved one after the other
  (``Solvers._solve``) and put together again (``merge_groups``)
```
"""

from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor

from legofmt.cfm.packing import PackedRows, first_fit_decreasing
from legofmt.cfm.state import State, upload
from legofmt.config import resolve_len_buckets
from legofmt.data.struct import DataStruct, smallest_bucket
from legofmt.numerics import ceil_div

# ``len_buckets: auto``: the fixed cost of one more solve, in the tokens it could have processed instead
# (``cheapest_groups``). On the 256 x 6 network, generation time is flat for values from 2000 to 8000, eager and
# compiled.
SOLVE_COST = 4_000
# ``len_mode: pack``: the most slots of one packed solve, which bound its memory.
GEN_SLOTS = 2 ** 18


# ---- training: a batch in pieces -------------------------------------------------------------------------------------

class Pieces:
    """The layout of a batch (``state.BatchField``) in pieces, each run at its own length.

    Args:
        pieces: per piece its events (a slice of the batch) and its length.
    """

    def __init__(self, pieces: list[tuple[slice, int]]) -> None:
        self.pieces = pieces

    def subset(self, events: Tensor) -> None:
        """Returns None, no layout: the pieces are slices of the whole batch, so a part of its events runs as it is.

        Used for running only some events of a batch, as the flow-map loss has to (``BatchField.subset``).
        """
        return None

    def run(self, model, x: Tensor, t: Tensor, mask: Tensor, attn_mask: Tensor, types: Tensor, pdgids: Tensor,
            d: Tensor | None = None) -> Tensor:
        """Runs ``model`` (``ProjectModel``) once per piece; the velocities are padded back to the batch's length.

        Used for training faster, as short events are not padded to the longest of the batch (``BatchField.__call__``).
        """
        out = []
        for events, L in self.pieces:
            def cut(a):
                return a[events, :L].contiguous()
            v = model(cut(x), t[events], mask=cut(mask), attn_mask=cut(attn_mask), types=types[:, :L],
                      pdgids=cut(pdgids), d=None if d is None else d[events])
            out.append(F.pad(v, (0, 0, 0, x.shape[1] - v.shape[1])))   # to the batch's length, which L can exceed
        return torch.cat(out)


def cut_in_pieces(ds_t: DataStruct, k: int, buckets) -> tuple[DataStruct, Pieces]:
    """Sorts the batch by length and cuts it into ``k`` pieces of equally many events.

    Used for saving the time that padding costs in training (``TrainStep._length_bucket``).

    Returns:
        The batch in length order, cut to its longest event's bucket, and the pieces, each at its longest event's.
    """
    lengths, by_length = ds_t.lengths.sort(stable=True)
    n       = len(lengths) // k      # the events of a piece
    longest = lengths[n - 1::n]      # of each piece: its last event's
    Ls      = smallest_bucket(longest, buckets).tolist()
    pieces  = [(slice(j * n, (j + 1) * n), L) for j, L in enumerate(Ls)]
    ds_t    = ds_t[upload(by_length, ds_t.f.full.device)]
    return ds_t.trim(Ls[-1]), Pieces(pieces)


# ---- generation: a batch in groups -----------------------------------------------------------------------------------

class Group(NamedTuple):
    """A group of events that are solved together."""
    events: Tensor              # their indices in the batch, on the CPU: n_real events, then copies that fill it up
    n_real: int
    L:      int                 # the length they are cut to
    layout: PackedRows | None   # several to a row, or each on its own


def group_events(lengths: Tensor, L_max: int, device: torch.device, buckets=None, split_size: int | None = None,
                 batch_sizes=None, len_pack: int | None = None, seq_delta: int = 0) -> list[Group]:
    """Divides the events of a batch into groups, which ``Solvers._solve`` solves one after the other.

    ```
    buckets     "auto"   by length, in the buckets of ``resolve_len_buckets``; neighbouring buckets share a group
                         wherever a solve of their own would cost more than the padding (``cheapest_groups``)
                a list   by length, one group for each of these buckets that holds events
                None     one group at the batch's length, in the batch's order
    split_size  a group of more events is cut into groups of split_size
    batch_sizes a group is filled up, with copies of its events, to the smallest of these sizes that holds it (a larger
                group stays as it is), which bounds the shapes a compiled field sees
    len_pack    the events of at most len_pack tokens leave the buckets: they share rows of len_pack slots (of L_max
                if the batch is shorter), in groups of about GEN_SLOTS slots (split_size rows if fewer)
    ```

    Used for saving the time that padding costs in generation (``Solvers._groups``); without ``buckets`` it puts the
    whole batch into one group (``Solvers._solve``).

    Args:
        lengths:   (B,), each event's number of tokens, on the CPU, where the groups' indices stay too, whatever default
            device a caller has set.
        L_max:     the batch's length.
        device:    the batch's device.
        seq_delta: the tokens an event has in the encoder's sequence minus its length (``CFMTrafo_x.seq_delta``).
    """
    if buckets is None:
        in_order = torch.arange(len(lengths), device=lengths.device)
        return _chunks(in_order, L_max, split_size, batch_sizes)

    by_length = lengths.argsort()
    groups    = []
    n_packed  = 0
    if len_pack is not None:
        L        = min(len_pack, L_max)
        n_packed = int((lengths <= L).sum())
        groups   = _packed_groups(by_length[:n_packed], lengths + seq_delta, L, device, split_size)
    for events, L in _by_bucket(by_length[n_packed:], lengths, L_max, buckets):
        groups += _chunks(events, L, split_size, batch_sizes)
    return groups


def merge_groups(solved: list[State], groups: list[Group], L: int) -> State:
    """Puts the groups' solutions together again as one batch, in its order and padded to its length ``L``.

    ``solved`` holds each group's (n, g.L, 7) and (n, K), or with a leading axis of times.

    Used for returning events in the caller's order, however they were grouped (``Solvers._solve``).
    """
    x, z, events = [], [], []
    for s, g in zip(solved, groups):   # without the copies that fill a group up
        x.append(F.pad(s.x, (0, 0, 0, L - g.L))[..., :g.n_real, :, :])
        z.append(s.z[..., :g.n_real, :])
        events.append(g.events[:g.n_real])
    x, z          = torch.cat(x, dim=-3), torch.cat(z, dim=-2)
    back_in_order = upload(torch.cat(events).argsort(), x.device)
    return State(x.index_select(-3, back_in_order), z.index_select(-2, back_in_order))


def _packed_groups(by_length: Tensor, seq_lengths: Tensor, L: int, device: torch.device,
                   split_size: int | None) -> list[Group]:
    """Groups the events ``by_length`` (indices, the shortest first) for solves in rows of ``L`` slots.

    ``seq_lengths`` are the batch's lengths in the encoder's sequence. Of k groups each takes every k-th event: its
    short events fill the rows that its events of over L / 2 tokens leave half empty.

    Part of ``group_events``, for ``len_pack``.
    """
    if not len(by_length):
        return []
    # the rows are counted by placing the events: 33-token events, say, half fill rows of 64 slots
    _, _, n_rows = first_fit_decreasing(seq_lengths[by_length].numpy(), L)
    max_slots    = min(GEN_SLOTS, split_size * L) if split_size else GEN_SLOTS
    k            = ceil_div(n_rows * L, max_slots)
    groups       = []
    for i in range(k):
        events = by_length[i::k]
        groups.append(Group(events, len(events), L, PackedRows(seq_lengths[events], L, device)))
    return groups


def _by_bucket(by_length: Tensor, lengths: Tensor, L_max: int, spec) -> list[tuple[Tensor, int]]:
    """Cuts the events ``by_length`` (indices, the shortest first) at the length buckets ``spec``.

    Returns ``(events, length)`` per group.

    Part of ``group_events``, for ``buckets``.
    """
    if not len(by_length):
        return []
    buckets   = lengths.new_tensor(resolve_len_buckets(spec, L_max))
    bucket_of = torch.searchsorted(buckets, lengths[by_length])
    counts    = torch.bincount(bucket_of, minlength=len(buckets))      # the events per bucket
    used      = counts > 0
    buckets, counts = buckets[used], counts[used]
    if spec == "auto":
        last_bucket = cheapest_groups(counts, buckets, SOLVE_COST)     # of each group
    else:
        last_bucket = torch.arange(len(buckets), device=lengths.device)   # every bucket is a group
    group_ends = counts.cumsum(0)[last_bucket]
    events     = by_length.tensor_split(group_ends[:-1])
    return list(zip(events, buckets[last_bucket].tolist()))


def _chunks(events: Tensor, L: int, split_size: int | None, batch_sizes) -> list[Group]:
    """Cuts the ``events`` into groups of ``split_size``, each filled up to one of the ``batch_sizes``.

    Part of ``group_events``, for ``split_size`` and ``batch_sizes``.
    """
    groups = []
    for own in events.split(split_size or max(len(events), 1)):
        n_real    = len(own)
        that_hold = [size for size in batch_sizes or () if size >= n_real]
        size      = min(that_hold, default=n_real)
        repeated  = own[torch.arange(size, device=own.device) % n_real]   # its events, over and over
        groups.append(Group(repeated, n_real, L, layout=None))
    return groups


def cheapest_groups(counts: Tensor, buckets: Tensor, solve_cost: int) -> Tensor:
    """Returns the buckets to solve at: the grouping of neighbouring buckets that costs the fewest tokens.

    ```
    cost = sum over groups ( solve_cost + L * n )       L: the group's longest bucket, n: its events
    ```

    A solve has a fixed cost whatever it holds, so a few short events are cheaper padded up to the next group than
    solved on their own.

    Used for saving time when events of different lengths are generated together (``_by_bucket``).

    Args:
        counts:     (K,), the events per bucket, none empty.
        buckets:    (K,), their lengths, ascending.
        solve_cost: the fixed cost of a solve, in tokens.

    Returns:
        The index of each group's last bucket, its longest, ascending. A group holds the buckets after the previous
        group's index, up to its own.
    """
    K       = len(counts)
    n_below = F.pad(counts.cumsum(0), (1, 0))      # the events in the buckets below each one
    # the cheapest grouping of the buckets below ``end``: its cost, and the first bucket of its last group
    best_cost, last_start = counts.new_zeros(2, K + 1)
    for end in range(1, K + 1):
        # the last group holds the buckets start .. end - 1; for each start = 0 .. end - 1:
        n    = n_below[end] - n_below[:end]                          # its events
        cost = best_cost[:end] + solve_cost + buckets[end - 1] * n   # the cheapest grouping below start, and this group
        best_cost[end], last_start[end] = cost.min(0)

    last_bucket = []                               # from the last group back
    end         = K
    while end > 0:
        last_bucket.append(end - 1)
        end = int(last_start[end])
    return counts.new_tensor(last_bucket[::-1])
