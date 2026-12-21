"""A dataset without its padding (each event's real tokens plus where they start), and reading it from its file.

    load_dataset       a dataset directory or file -> PackedData, on the model scale
    PackedData         the events; ``dataset[idx]`` pads a batch of them to a ``DataStruct``
    EventView          some of a dataset's events, by index: the train / validation split, ``without``
    without            the view without the pass-through events, the absorbed events or both
                       (``model_conf.exclude_passthrough``, ``model_conf.exclude_absorbed``)
    event_heads        every event cut to its prefix and incoming tokens, without padding it
    is_packed          whether a loaded object is a packed dataset

Everything in a padded ``(f, m, am)`` but its particle tokens follows from a few numbers per event and two template
tokens:

```
prefix tokens    [prefix[i, j], *prefix_token[1:]]           a token holds one value each
                 [*prefix[i, j, :W], *prefix_token[W:]]      a conditioning token holds several: W the most
am               True on the first n_prefix + 1 + n_out tokens
m                am, with its first n_prefix + 1 entries [0, 1, 0, ...]
padding tokens   [pad_e0[i], *pad_token[1:]]
```

Packing (``legofmt.data.write.pack``) copies those values, so ``unpack`` gives the padded tensors back bit for bit;
it refuses tensors for which that would not hold.
"""

from __future__ import annotations

import json
import os
import warnings
from dataclasses import dataclass, fields
from functools import cached_property

import torch
import torch.nn.functional as F
from torch import Tensor

from legofmt.data.struct import DataStruct, cond_channels, cond_slot, loss_mask, n_prefix
from legofmt.legacy.dataset import PaddedData, token_names

PACKED_FORMAT = "lego-packed"
PACKED_VERSION = 1


def is_packed(obj) -> bool:
    """Returns whether ``obj`` is a packed dataset as ``torch.load`` gives it (``PackedData.to_dict``)."""
    return isinstance(obj, dict) and obj.get("format") == PACKED_FORMAT


@dataclass
class PackedData:
    """A prepped dataset of N events without its padding; ``unpack`` pads events back to ``L`` tokens.

    ``dataset[idx]`` with a batch of event indices gives a ``DataStruct``. The per-event accessors (``lengths``,
    ``n_out``, ``edep``, ...) answer without padding anything; ``data`` materialises the whole padded dataset. Every
    energy is in MeV as the file stores it, and on the model scale once ``norm_e`` has run; a file from before stores
    the outgoing energy on the legacy log scale already (``out_energy_mev`` false).
    """

    prefix: Tensor         # (N, n_prefix) channel 0 of the prefix tokens; (N, n_prefix, W) their first W channels,
                           # when a conditioning token holds W > 1 values
    tokens: Tensor         # (R, 8) the incoming and outgoing tokens of all events, back to back
    offsets: Tensor        # (N + 1,) event i's tokens are tokens[offsets[i]:offsets[i + 1]]
    pad_e0: Tensor         # (N,) channel 0 of the event's padding tokens (NaN: the event has none)
    pad_token: Tensor      # (8,) channels 1: of every padding token (channel 0: ``pad_e0``)
    prefix_token: Tensor   # (8,) channels 1: (W:) of every prefix token (channel 0, 0:W: ``prefix``)
    n_prefix: int          # the number of prefix tokens
    L: int                 # the tokens per event in the padded layout
    edep_layers: Tensor | None = None   # (N, n_layers) the per-layer E_dep, when the dataset carries it
    out_energy_mev: bool = False        # the outgoing energy is in MeV, until norm_e; false: a file from before
    pdgid: Tensor | None = None         # (R,) int32 every token's exact PDG id (float32 rounds a nucleus' 10 digits)
    shuffled: bool = False              # the events are in random order, so its first events are a random subset
    # The training's length buckets (``dl_conf.len_buckets``), set by the LightningModule; no field, so no file stores
    # it. ``unpack`` pads a batch to the shortest of them that holds its longest event, the length the training trims
    # it to, instead of to L. None: to L.
    len_buckets = None

    def __len__(self) -> int:
        return self.prefix.shape[0]

    def __getitem__(self, idx: int | Tensor) -> DataStruct:
        return DataStruct(*self.unpack(idx))

    @cached_property
    def data(self) -> DataStruct:
        """The whole dataset as padded tensors, materialised here, once."""
        gb = len(self) * self.L * 41 / 1e9   # bytes per token of the padded tensors: f 8 * 4, m 8, am 1
        warnings.warn(f"materialising the packed dataset as padded tensors (~{gb:.1f} GB); "
                      "index it or use its accessors instead", UserWarning, stacklevel=3)
        return DataStruct(*self.unpack())

    # ---- per-event fields, without padding anything ------------------------------------------------------------

    @property
    def lengths(self) -> Tensor:
        """Tokens per event in the padded layout (prefix + incoming + outgoing), (N,)."""
        return self.n_prefix + self.offsets.diff()

    @property
    def n_out(self) -> Tensor:
        """Outgoing particles per event, (N,)."""
        return self.offsets.diff() - 1

    @property
    def prefix_values(self) -> Tensor:
        """The prefix tokens' values of every event, (N, n_prefix, W): ``prefix`` as a view, W = 1 for a 2-D one."""
        return torch.atleast_3d(self.prefix)

    @property
    def edep(self) -> Tensor:
        """The E_dep token's value of every event, (N,)."""
        return self.prefix_values[:, 1, 0]

    def cond(self, name: str) -> Tensor:
        """Returns the conditioning value(s) ``name`` of every event, (N,) or (N, cond_dim)."""
        return self.prefix_values[:, cond_slot(name), cond_channels(name)]

    @property
    def incoming(self) -> Tensor:
        """The incoming particle's token of every event, (N, 8)."""
        return self.tokens[self.offsets[:-1]]

    @property
    def pdgids(self) -> Tensor:
        """Every token's PDG id, (R,): the exact ``pdgid``, or channel 7 of a file without it."""
        return self.tokens[:, 7] if self.pdgid is None else self.pdgid

    def species_counts(self, ptypes: Tensor) -> Tensor:
        """Counts the outgoing particles of each species per event, ``(N, len(ptypes))`` int16.

        ```
        counts[i, j] = the number of event i's outgoing tokens with pdgid ptypes[j]
        ```

        Raises:
            ValueError: ``ptypes`` holds pdgid 0, which is the padding's.
        """
        ptypes = torch.as_tensor(ptypes)
        if (ptypes == 0).any():
            raise ValueError("pdgid 0 is the padding's: a padded file would count its padded tokens")
        event, pid = self._outgoing()
        return torch.stack([torch.bincount(event[pid == p], minlength=len(self)).to(torch.int16) for p in ptypes], -1)

    def select(self, idx: Tensor) -> "PackedData":
        """Returns the events ``idx`` (a 1-D index, repeats allowed) as a packed dataset of their own.

        ```
        lens[k]                   = offsets[idx[k] + 1] - offsets[idx[k]]        new event k is old event idx[k]
        offsets'[k + 1]           = offsets'[k] + lens[k]
        tokens'[offsets'[k] + r]  = tokens[offsets[idx[k]] + r]                   r < lens[k]
        ```

        Every tensor is a copy, the two template tokens too: none keeps a mapped file (``load_dataset``'s ``frac``) in
        use.
        """
        idx = torch.as_tensor(idx, dtype=torch.long)
        lens = self.offsets[idx + 1] - self.offsets[idx]
        offsets = F.pad(lens.cumsum(0), (1, 0))
        src = (self.offsets[idx] - offsets[:-1]).repeat_interleave(lens) + torch.arange(int(offsets[-1]))
        return PackedData(prefix=self.prefix[idx], tokens=self.tokens[src], offsets=offsets, pad_e0=self.pad_e0[idx],
                          pad_token=self.pad_token.clone(), prefix_token=self.prefix_token.clone(),
                          n_prefix=self.n_prefix, L=self.L,
                          edep_layers=None if self.edep_layers is None else self.edep_layers[idx],
                          out_energy_mev=self.out_energy_mev, pdgid=None if self.pdgid is None else self.pdgid[src])

    def unpack(self, idx=slice(None)) -> tuple:
        """Pads the events ``idx`` to ``L`` tokens; with ``len_buckets``, to the shortest bucket that holds them all.

        ```
        f[i, j]    = [prefix[i, j], *prefix_token[1:]]       j < n_prefix
                   = tokens[offsets[i] + j - n_prefix]       then the event's own lens[i] tokens
                   = [pad_e0[i], *pad_token[1:]]             then padding, up to L
        am[i, j]   = j < n_prefix + lens[i]                  lens[i] = offsets[i + 1] - offsets[i]
        m          = loss_mask(am, n_prefix)
        ```

        Args:
            idx: an index into the event axis (an int, a slice, an index tensor); what it selects is the batch shape.

        Returns:
            ``(f, m, am)``: (..., L, 8) float32, (..., L) int64 and (..., L) bool; the events' ``edep_layers`` as a
            4th tensor when the dataset carries it.
        """
        P, L, W = self.n_prefix, self.L, self.prefix_values.shape[-1]
        start = self.offsets[:-1][idx]
        lens = self.offsets[1:][idx] - start
        if self.len_buckets is not None:
            buckets = torch.as_tensor(self.len_buckets)
            L = min(L, int(buckets[torch.searchsorted(buckets, (lens + P).max())]))
        f = torch.empty(*lens.shape, L, 8)
        f[..., :P, :] = self.prefix_token                  # the prefix
        f[..., :P, :W] = self.prefix_values[idx]
        f[..., P:, :] = self.pad_token                     # the rest as padding ...
        f[..., P:, 0] = self.pad_e0[idx].unsqueeze(-1)
        am = torch.arange(L) < (lens + P).unsqueeze(-1)
        valid = am[..., P:]                                # ... except the event's own tokens
        f[..., P:, :][valid] = self.tokens[(start.unsqueeze(-1) + torch.arange(L - P))[valid]]
        out = (f, loss_mask(am, P), am)
        return out if self.edep_layers is None else out + (self.edep_layers[idx],)

    def norm_e(self, prep) -> None:
        """Applies ``prep.norm_e`` to all events at once, in place: what it gives the padded tensors.

        ``prep.norm_e`` gets only the prefix and incoming tokens, padded, and the E_dep token, the incoming energy and
        ``edep_layers`` are written back. The outgoing energy, in MeV, takes ``prep.norm_out_energy`` here, before the
        incoming energy is written back: it reads it in MeV.
        """
        P, W = self.n_prefix, self.prefix_values.shape[-1]
        pid_in = self.pdgids[self.offsets[:-1]]   # int32: exact (float32 merges d and t); a file without it: channel 7
        f, _, _, *edep_layers = prep.norm_e(self._prefix_and_incoming(), inplace=True, out_mev=self.out_energy_mev,
                                            pid_in=pid_in)
        if self.out_energy_mev:
            self._norm_out_energy(prep)
        self.prefix = f[:, :P, :W].reshape(self.prefix.shape).clone()
        self.tokens[self.offsets[:-1], 0] = f[:, P, 0]   # the incoming energy
        if edep_layers:
            self.edep_layers = edep_layers[0]

    def to_dict(self) -> dict:
        """Returns the fields plus format and version: what a packed file stores."""
        stored = {f.name: getattr(self, f.name) for f in fields(self)   # not the cached ``data``; ``shuffled`` only
                  if f.name != "shuffled" or self.shuffled}               # when true, so older checkouts read the rest
        return {"format": PACKED_FORMAT, "version": PACKED_VERSION, **stored}

    @classmethod
    def from_dict(cls, d: dict) -> "PackedData":
        """Constructs the dataset from a packed file's dict.

        Raises:
            ValueError: not a packed file of this version.
        """
        if not is_packed(d) or d.get("version") != PACKED_VERSION:
            raise ValueError(f"not a {PACKED_FORMAT} v{PACKED_VERSION} file: "
                             f"format={d.get('format')!r} version={d.get('version')!r}")
        d = token_names(d)   # legacy: a file that names the fields ``rows`` / ``pad_row`` / ``prefix_row``
        return cls(**{k: v for k, v in d.items() if k not in ("format", "version")})

    # ---- plumbing ------------------------------------------------------------------------------------------------

    def _norm_out_energy(self, prep, block: int = 1 << 22) -> None:
        """Puts every outgoing token's energy on the model scale, in place (``prep.norm_out_energy``), ``block`` events
        at a time: its float64 temporaries stay a few GB for a 100M-event file."""
        for a in range(0, len(self), block):
            off = self.offsets[a:a + block + 1]
            lo, hi = int(off[0]), int(off[-1])
            tok, pid, first = self.tokens[lo:hi], self.pdgids[lo:hi], off[:-1] - lo   # views of this block's tokens
            out = torch.ones(hi - lo, dtype=torch.bool)
            out[first] = False   # an event's first token is its incoming particle
            e_in, pid_in = (v.repeat_interleave(off.diff() - 1) for v in (tok[first, 0], pid[first]))
            tok[out, 0] = prep.norm_out_energy(tok[out, 0], e_in, pid_in, pid[out])
        self.out_energy_mev = False

    def _outgoing(self) -> tuple[Tensor, Tensor]:
        """Returns each outgoing token's event index and pdgid, in token order."""
        ev = torch.arange(len(self)).repeat_interleave(self.offsets.diff())
        out = torch.ones(self.tokens.shape[0], dtype=torch.bool)
        out[self.offsets[:-1]] = False   # an event's first token is its incoming particle
        return ev[out], self.pdgids[out]

    def _prefix_and_incoming(self) -> tuple:
        """Returns every event's prefix and incoming tokens as a padded batch ``(f, None, None[, edep_layers])``.

        ``f`` is (N, n_prefix + 1, 8). The masks are None: ``norm_e`` does not read them, and for 20M events they
        take a GiB.
        """
        N, P, W = len(self), self.n_prefix, self.prefix_values.shape[-1]
        v = torch.empty(N, P + 1, 8)
        v[:, :P] = self.prefix_token
        v[:, :P, :W] = self.prefix_values
        v[:, P] = self.incoming
        return (v, None, None) + (() if self.edep_layers is None else (self.edep_layers,))


class EventView:
    """The events ``idx`` of a dataset, without copying them: ``view[i]`` is ``ds[idx[i]]``."""

    def __init__(self, ds, idx: Tensor) -> None:
        self.ds, self.idx = ds, idx

    def __len__(self) -> int:
        return len(self.idx)

    def __getitem__(self, i):
        return self.ds[self.idx[i]]


def without(ds, passthrough: bool = False, absorbed: bool = False) -> EventView:
    """Returns the view of ``ds`` without the events the flow does not train on.

    ```
    passthrough   no deposit and exactly one outgoing particle      model_conf.exclude_passthrough
    absorbed      no outgoing particle                               model_conf.exclude_absorbed
    ```
    """
    keep = torch.ones(len(ds), dtype=torch.bool)
    if passthrough:
        keep &= (ds.edep.flatten() > 0) | (ds.n_out != 1)
    if absorbed:
        keep &= ds.n_out > 0
    return EventView(ds, keep.nonzero(as_tuple=True)[0])


def event_heads(ds) -> DataStruct:
    """Returns every event of ``ds`` cut to its prefix and incoming tokens, ``(N, n_prefix + 1)``: the batch of all
    its events trimmed to them, without padding an event to its outgoing tokens. For an ``EventView``, of its events.
    """
    if isinstance(ds, EventView):
        return event_heads(ds.ds)[ds.idx]
    if not isinstance(ds, PackedData):
        return ds.trim(n_prefix() + 1)   # a padded dataset (legacy) holds them already
    f, _, _, *edep_layers = ds._prefix_and_incoming()
    am = torch.ones(f.shape[:2], dtype=torch.bool)
    return DataStruct(f, loss_mask(am, ds.n_prefix), am, *edep_layers)


def load_dataset(data: str | dict | tuple, *, prep=None, frac=None, device="cpu", shard=None, **cut_args) -> PackedData:
    """Loads a dataset file, puts its MeV values on the model scale and keeps a fixed fraction of its events.

    Args:
        data:     a dataset directory (its packed file) or a ``.pt`` file, stored in MeV. Legacy: a padded file, the
            padded tensors in memory, or a raw dict (cut with ``cut_args``).
        prep:     the ``DataPrep`` whose ``norm_e`` puts the MeV values on the model scale; None: read as stored.
        frac:     the fraction of the events to keep, the same random subset every run (a ``shuffled`` file: its first
            events, read in one piece); None: all of them.
        device:   of ``frac``'s generator.
        shard:    of a sharded directory (meta.json ``shards``: files ``data_packed_00.pt`` ...), the shard to load.
        cut_args: ``GetLEGOData``'s arguments, for a legacy raw dict; a packed file ignores them.

    Returns:
        The events; a legacy input gives a ``PaddedData``, which answers the same calls.

    Raises:
        TypeError: a packed dataset not read from its file, or a ``prep`` without ``norm_e``.
    """
    from_file, subset = isinstance(data, str), bool(frac and frac < 1.0)
    if from_file:
        data = torch.load(_dataset_file(data, shard), map_location="cpu", weights_only=False, mmap=subset)
    if not is_packed(data):   # legacy: padded tensors, raw particles
        return PaddedData.read(data, prep, frac, device, inplace=from_file, **cut_args)

    _check_packed_args(from_file, prep)
    events = PackedData.from_dict(data)
    if subset and events.shuffled:   # before norm_e, which writes in place: the subset's tensors are copies
        events = events.select(torch.arange(int(len(events) * frac)))   # the start of each mapped tensor only
    elif subset:
        s, order = _fixed_subset(len(events), frac, device).sort()   # read the mapped pages in file order,
        events = events.select(s).select(order.argsort())            # then put the events in the subset's order
    if prep is not None:
        events.norm_e(prep)   # MeV -> the model scale
    return events


# ---- plumbing --------------------------------------------------------------------------------------------------------

def _fixed_subset(n: int, frac: float, device) -> Tensor:
    """Returns the indices of a random fraction ``frac`` of ``n`` events, the same every run."""
    idx = torch.randperm(n, device=device, generator=torch.Generator(device=device).manual_seed(0))[:int(n * frac)]
    return idx.cpu()


def _check_packed_args(from_file: bool, prep) -> None:
    """Raises if a packed dataset was not read from its file, or if ``prep`` has no ``norm_e``.

    Raises:
        TypeError: in either case.
    """
    if not from_file:
        raise TypeError("a packed dataset is read from its file: pass the path")
    if prep is not None and not hasattr(prep, "norm_e"):
        raise TypeError("a packed dataset takes a prep with norm_e (a DataPrep) or none")


def _dataset_file(directory: str, shard: int | None = None) -> str:
    """Returns the dataset file a path names: a ``.pt`` file as it is, a sharded directory's file of ``shard``, a
    directory's packed file, else its padded one.

    Raises:
        ValueError: the packed file is stale: it sits next to a padded one whose meta.json lacks ``"format": "packed"``
            (the padded file was written after it).
    """
    if directory.endswith(".pt"):
        return directory
    if shard is not None:
        return f"{directory}/data_packed_{shard:02d}.pt"
    packed, padded = directory + "/data_packed.pt", directory + "/data_prepped.pt"
    if not os.path.exists(packed):
        return padded
    meta = directory + "/meta.json"
    if os.path.exists(padded) and os.path.exists(meta):
        with open(meta) as fh:
            if json.load(fh).get("format") != "packed":
                raise ValueError(f"{directory}: data_packed.pt is stale (meta.json was written for data_prepped.pt); "
                                 "delete it or pass the file explicitly")
    return packed
