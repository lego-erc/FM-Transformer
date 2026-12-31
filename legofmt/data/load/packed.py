"""A dataset without its padding: ``PackedData``, and ``load_dataset``, which reads one from its file.

Padded tensors ``(f, m, am)`` repeat themselves: all prefix tokens are one template but for their values, all padding
tokens another but for channel 0, and the masks follow from the number of tokens. A packed dataset holds each number
once. Event ``i`` pads to

```
        prefix tokens, j < n_prefix          the incoming and outgoing tokens     padding, up to L tokens
f       [*prefix[i, j], *prefix_token[W:]]   tokens[offsets[i]:offsets[i + 1]]    [pad_e0[i], *pad_token[1:]]
am      True                                 True                                 False
m       loss_mask(am, n_prefix)
```

``W`` is the largest number of values that a prefix token holds. ``unpack`` builds the padded tensors; ``pack``
(``data/write/pack.py``) takes them apart, and refuses any that ``unpack`` would not give back.

``dataset[idx]`` is a batch of events, padded: a ``DataStruct``. An ``EventView`` is a part of a dataset, e.g. its
validation events (``split_val``) or its events ``without`` the pass-throughs.

This is how the events are stored. The packed rows of ``len_mode: pack``, several events in one row of the encoder's
sequence, are something else (``cfm/packing.py``).
"""

from __future__ import annotations

import json
import os
import warnings
from dataclasses import dataclass, fields, replace
from functools import cached_property

import torch
import torch.nn.functional as F
from torch import Tensor

from legofmt.data.struct import DataStruct, _F, loss_mask, n_prefix, smallest_bucket   # n_prefix: temporary
from legofmt.legacy.dataset import PaddedData, rename_old_fields
from legofmt.rng import fixed_shuffle

PACKED_FORMAT  = "lego-packed"
PACKED_VERSION = 1


@dataclass
class PackedData:
    """N events with R particles in all, without their padding.

    The accessors (``lengths``, ``n_out``, ``edep``, ...) answer for all events without padding anything. Every energy
    is in MeV as the file stores it, and on the model scale once ``norm_e`` has run.
    """

    prefix: Tensor         # (N, n_prefix) the prefix tokens' values; (N, n_prefix, W) when a token holds W > 1 of them
    tokens: Tensor         # (R, 8) the incoming and outgoing tokens of all events, back to back
    offsets: Tensor        # (N + 1,) event i's tokens are tokens[offsets[i]:offsets[i + 1]]
    pad_e0: Tensor         # (N,) channel 0 of the event's padding tokens: 1 (in an older file a number that depends
                           # on E_in); NaN: the event has no padding
    pad_token: Tensor      # (8,) the token that all padding shares, but for channel 0 (``pad_e0``)
    prefix_token: Tensor   # (8,) the token that all prefix tokens share, but for their values (channels 0 .. W - 1)
    n_prefix: int          # the number of prefix tokens
    L: int                 # the length that the events are padded to, in tokens
    edep_layers: Tensor | None = None   # (N, n_layers) the per-layer E_dep, when the dataset carries it
    out_energy_mev: bool = False        # the outgoing energy is in MeV, until norm_e; an older file has it on the
                                        # legacy log scale
    pdgid: Tensor | None = None         # (R,) int32 every token's exact PDG id (float32 rounds a nucleus' 10 digits)
    shuffled: bool = False              # the events are in random order, so its first events are a random subset
    # The lengths a batch may be padded to (``dl_conf.len_buckets``), set by the LightningModule; None: L alone. It is
    # no field, so no file stores it.
    len_buckets = None

    def __len__(self) -> int:
        return len(self.prefix)

    def __getitem__(self, idx: int | Tensor) -> DataStruct:
        return DataStruct(*self.unpack(idx))

    def unpack(self, idx=slice(None)) -> tuple:
        """Pads the events ``idx`` to ``L`` tokens; with ``len_buckets``, to the shortest bucket that holds them all.

        Used for training on a dataset that is stored without its padding (e.g. ``__getitem__``).

        Args:
            idx: an index into the event axis (an int, a slice, an index tensor); what it selects is the batch shape.

        Returns:
            ``(f, m, am)``: (..., L, 8) float32, (..., L) int64 and (..., L) bool; the events' ``edep_layers`` as a
            4th tensor when the dataset carries it.
        """
        P, L, W  = self.n_prefix, self.L, self.prefix_values.shape[-1]
        start    = self.offsets[:-1][idx]
        n_tokens = P + self.offsets[1:][idx] - start
        if self.len_buckets is not None:
            L = min(L, int(smallest_bucket(n_tokens.max(), self.len_buckets)))
        am = torch.arange(L) < n_tokens.unsqueeze(-1)

        f = torch.empty(*n_tokens.shape, L, 8)
        prefix, particles = f.split((P, L - P), dim=-2)   # views
        prefix[...]       = self.prefix_token
        prefix[..., :W]   = self.prefix_values[idx]
        particles[...]    = self.pad_token                # padding everywhere ...
        particles[..., 0] = self.pad_e0[idx].unsqueeze(-1)

        is_particle = am[..., P:]
        stored_at   = start.unsqueeze(-1) + torch.arange(L - P)
        particles[is_particle] = self.tokens[stored_at[is_particle]]   # ... but on the event's own tokens

        out = (f, loss_mask(am, P), am)
        return out if self.edep_layers is None else (*out, self.edep_layers[idx])

    @cached_property
    def data(self) -> DataStruct:
        """The whole dataset as padded tensors: wraps ``unpack``, and warns of the memory they take.

        Cached, so that they are made only once.

        Used for training the legacy model that predicts the incoming species (``inverse_tensors``).
        """
        gb = len(self) * self.L * 41 / 1e9   # bytes per token of the padded tensors: f 8 * 4, m 8, am 1
        warnings.warn(f"materialising the packed dataset as padded tensors (~{gb:.1f} GB); "
                      "index it or use its accessors instead", UserWarning, stacklevel=3)
        return DataStruct(*self.unpack())

    # ---- per-event values, without padding anything ------------------------------------------------------------------

    @property
    def lengths(self) -> Tensor:
        """Each event's number of tokens without padding, (N,): its prefix, incoming and outgoing tokens.

        Used for batching events of similar length, which need little padding (``LEGOLtng``).
        """
        return self.n_prefix + self.offsets.diff()

    @property
    def n_out(self) -> Tensor:
        """Outgoing particles per event, (N,).

        Used for finding pass-through and absorbed events, which the flow need not learn (e.g. ``without``).
        """
        return self.offsets.diff() - 1

    @property
    def prefix_values(self) -> Tensor:
        """The prefix tokens' values of every event, (N, n_prefix, W): ``prefix`` as a view, W = 1 for a 2-D one.

        Used for reading datasets of cubes and of cuboids with the same code (e.g. ``unpack``).
        """
        return torch.atleast_3d(self.prefix)

    @property
    def edep(self) -> Tensor:
        """The E_dep token's value of every event, (N,), a view.

        Used for recognising pass-through events, which deposit nothing (e.g. ``passed_through``).
        """
        return _F(self.prefix_values).edep

    def cond(self, name: str) -> Tensor:
        """Returns the conditioning value(s) ``name`` of every event, (N,) or (N, cond_dim).

        Used for conditioning the models on each event's material and size (``_load_events``, ``LEGOLtng``).
        """
        return _F(self.prefix_values).cond(name)

    @property
    def incoming(self) -> Tensor:
        """The incoming particle's token of every event, (N, 8).

        Used for conditioning the models on the incoming particle (``_load_events``, ``_prefix_and_incoming``).
        """
        return self.tokens[self.offsets[:-1]]

    @property
    def cut_after_incoming(self) -> DataStruct:
        """Every event cut after its incoming token: its prefix and incoming tokens, (N, n_prefix + 1, 8).

        Used for saving memory where only an event's conditions are needed (``nn_fit._cont_of_events``).
        """
        f  = self._prefix_and_incoming()
        am = torch.ones(f.shape[:2], dtype=torch.bool)
        return DataStruct(f, loss_mask(am, self.n_prefix), am, self.edep_layers)

    @property
    def pdgids(self) -> Tensor:
        """Every token's PDG id, (R,): the exact ``pdgid``, or channel 7 of a file without it.

        Used for telling nuclei apart, whose long PDG ids are rounded in the tokens (e.g. ``species_counts``).
        """
        return self.tokens[:, 7] if self.pdgid is None else self.pdgid

    @property
    def in_pdgid(self) -> Tensor:
        """The incoming particle's PDG id of every event, (N,), as exact as ``pdgids``.

        Used for making counts and energy limits depend on the incoming species (``_load_events``, ``norm_e``).
        """
        return self.pdgids[self.offsets[:-1]]

    def species_counts(self, ptypes: Tensor) -> Tensor:
        """Counts the outgoing particles of each species per event, ``(N, len(ptypes))`` int16.

        Used for training the multiplicity models, which learn to sample these counts (``_load_events``).

        Raises:
            ValueError: ``ptypes`` holds pdgid 0, which is the padding's.
        """
        ptypes = torch.as_tensor(ptypes)
        if (ptypes == 0).any():
            raise ValueError("pdgid 0 is the padding's: a padded file would count its padded tokens")
        event  = torch.arange(len(self)).repeat_interleave(self.n_out)   # of every outgoing particle
        pid    = self.pdgids[_packed_outgoing_mask(self.offsets)]
        counts = []
        for p in ptypes:
            n_of_p = torch.bincount(event[pid == p], minlength=len(self))
            counts.append(n_of_p.to(torch.int16))
        return torch.stack(counts, dim=-1)

    # ---- some of the events ------------------------------------------------------------------------------------------

    def select(self, idx: Tensor) -> PackedData:
        """Returns the events ``idx`` (a mask, or a 1-D index, repeats allowed) as a packed dataset of their own.

        Every tensor is a copy, the two template tokens too: none keeps a mapped file (``load_dataset``'s ``frac``) in
        use.

        Used for training on a part of a large dataset with only that part in memory (e.g. ``_random_subset``).
        """
        idx       = torch.as_tensor(idx)
        start     = self.offsets[:-1][idx]
        n_own     = self.offsets[1:][idx] - start
        offsets   = F.pad(n_own.cumsum(0), (1, 0))
        # token t of the selection, one of event k's, is token t + shift[k] of ``self``
        shift     = start - offsets[:-1]
        stored_at = torch.arange(int(offsets[-1])) + shift.repeat_interleave(n_own)
        return replace(
            self,
            prefix=self.prefix[idx],
            tokens=self.tokens[stored_at],
            offsets=offsets,
            pad_e0=self.pad_e0[idx],
            pad_token=self.pad_token.clone(),
            prefix_token=self.prefix_token.clone(),
            edep_layers=None if self.edep_layers is None else self.edep_layers[idx],
            pdgid=None if self.pdgid is None else self.pdgid[stored_at],
            shuffled=False,
        )

    def in_random_order(self) -> PackedData:
        """Returns the events in the order ``rng.fixed_shuffle``, marked ``shuffled``: wraps ``select``.

        From a file in this order ``load_dataset``'s ``frac`` takes the same events as from the original one, and reads
        only its start.

        Used for loading a random part of a large dataset without reading all of it (e.g. ``scripts/gen_data.py``).
        """
        return replace(self.select(fixed_shuffle(len(self))), shuffled=True)

    # ---- from the file, and to it ------------------------------------------------------------------------------------

    @classmethod
    def from_dict(cls, d: dict) -> PackedData:
        """Constructs the dataset from a packed file's dict.

        Used for loading a dataset from disk, also an old one whose fields have other names (e.g. ``load_dataset``).

        Raises:
            ValueError: not a packed file of this version.
        """
        if not is_packed(d) or d.get("version") != PACKED_VERSION:
            raise ValueError(f"not a {PACKED_FORMAT} v{PACKED_VERSION} file: "
                             f"format={d.get('format')!r} version={d.get('version')!r}")
        d = rename_old_fields(d)   # legacy: a file that names the fields ``rows`` / ``pad_row`` / ``prefix_row``
        return cls(**{k: v for k, v in d.items() if k not in ("format", "version")})

    def norm_e(self, prep) -> None:
        """Puts the energies on the model scale, in place, as ``prep.norm_e`` does for the padded tensors.

        The outgoing energies are converted here, the others by ``prep.norm_e``, on the prefix and incoming tokens
        alone.

        Used for training models with different energy scales on the same dataset (``load_dataset``).
        """
        in_mev = self.out_energy_mev   # kept: ``_norm_out_energy`` resets the field
        if in_mev:
            self._norm_out_energy(prep)   # first, while the incoming energy they refer to is in MeV

        layers = [] if self.edep_layers is None else [self.edep_layers]
        batch  = (self._prefix_and_incoming(), None, None, *layers)   # no masks: a GiB for 20M events, and not read
        # no outgoing tokens are in it: out_energy_mev only tells norm_e whether the file is an older one
        f, _, _, *scaled_layers = prep.norm_e(batch, inplace=True, out_energy_mev=in_mev, pid_in=self.in_pdgid)

        P, W = self.n_prefix, self.prefix_values.shape[-1]
        self.prefix_values.copy_(f[:, :P, :W])
        self.tokens[self.offsets[:-1], 0] = f[:, P, 0]   # the incoming tokens
        if scaled_layers:
            self.edep_layers = scaled_layers[0]

    def to_dict(self) -> dict:
        """Returns what a packed file stores: the format, its version and the fields.

        Used for saving a dataset in a form that is recognised when it is loaded (e.g. ``scripts/gen_data.py``).
        """
        stored = {"format": PACKED_FORMAT, "version": PACKED_VERSION,
                  **{field.name: getattr(self, field.name) for field in fields(self)}}
        if not self.shuffled:
            del stored["shuffled"]   # so that an older legofmt, which does not know the field, reads the file
        return stored

    # ---- plumbing ----------------------------------------------------------------------------------------------------

    def _prefix_and_incoming(self) -> Tensor:
        """Returns every event's prefix and incoming tokens, (N, n_prefix + 1, 8).

        Shared by ``norm_e`` and ``cut_after_incoming``.
        """
        P, W = self.n_prefix, self.prefix_values.shape[-1]
        f = torch.empty(len(self), P + 1, 8)
        f[:, :P]     = self.prefix_token
        f[:, :P, :W] = self.prefix_values
        f[:, P]      = self.incoming
        return f

    def _norm_out_energy(self, prep, block: int = 1 << 22) -> None:
        """Puts every outgoing particle's energy on the model scale (``prep.norm_out_energy``), in place.

        It takes ``block`` events at a time: the float64 temporaries stay a few GB for a file of 100M events.

        Part of ``norm_e``.
        """
        for start in range(0, len(self), block):
            offsets    = self.offsets[start:start + block + 1]
            first, end = int(offsets[0]), int(offsets[-1])
            energy     = self.tokens[first:end, 0]   # a view: the block's tokens
            pid        = self.pdgids[first:end]
            is_out     = _packed_outgoing_mask(offsets)

            incoming = offsets[:-1] - first
            n_out    = offsets.diff() - 1
            e_in     = energy[incoming].repeat_interleave(n_out)   # of each outgoing particle's event
            pid_in   = pid[incoming].repeat_interleave(n_out)
            energy[is_out] = prep.norm_out_energy(energy[is_out], e_in, pid_in, pid[is_out])
        self.out_energy_mev = False


class EventView:
    """A wrapper around a dataset, or another view, that shows only its events ``idx``: ``view[i]`` is ``ds[idx[i]]``.

    Nothing is copied.
    """

    def __init__(self, ds, idx: Tensor) -> None:
        self.ds, self.idx = ds, idx

    def __len__(self) -> int:
        return len(self.idx)

    def __getitem__(self, i):
        return self.ds[self.idx[i]]

    @property
    def lengths(self) -> Tensor:
        return self.ds.lengths[self.idx]

    @property
    def cut_after_incoming(self) -> DataStruct:
        return self.ds.cut_after_incoming[self.idx]

    @property
    def edep_layers(self) -> Tensor:
        return self.ds.edep_layers[self.idx]


def passed_through(ds) -> Tensor:
    """Returns which events of a dataset are pass-throughs, (N,) bool: no deposit and exactly one outgoing particle.

    Used for leaving pass-through events to the multiplicity model (``without``, ``_load_events``).
    """
    return (ds.edep <= 0) & (ds.n_out == 1)


def without(ds, passthrough: bool = False, absorbed: bool = False):
    """Returns ``ds`` without the events that the flow does not train on, as an ``EventView`` of the others.

    ```
    passthrough   ``passed_through``         model_conf.exclude_passthrough
    absorbed      no outgoing particle       model_conf.exclude_absorbed
    ```

    With neither flag it is ``ds`` itself.

    Used for training and testing the flow only on events that it has to generate (``LEGOLtng``).
    """
    if not (passthrough or absorbed):
        return ds
    keep = torch.ones(len(ds), dtype=torch.bool)
    if passthrough:
        keep &= ~passed_through(ds)
    if absorbed:
        keep &= ds.n_out > 0
    return EventView(ds, keep.nonzero(as_tuple=True)[0])


def load_dataset(data: str | dict | tuple, *, prep=None, frac=None, device="cpu", shard=None, **cut_args) -> PackedData:
    """Loads a dataset file, puts its MeV values on the model scale and keeps a fixed fraction of its events.

    Used for training and testing both models on stored Geant4 events (e.g. ``LEGOLtng``, ``_load_events``).

    Args:
        data:     a dataset directory (its packed file) or a ``.pt`` file, stored in MeV. Legacy: a padded file, the
            padded tensors in memory, or a raw dict (cut with ``cut_args``; its energies stay in MeV).
        prep:     the ``DataPrep`` whose ``norm_e`` puts the MeV values on the model scale; None: read as stored.
            A ``DataPrep`` also sets the token layout; without one, call ``set_layout`` before using a batch's names.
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
    from_file = isinstance(data, str)
    subset    = bool(frac and frac < 1.0)
    if from_file:
        data = torch.load(dataset_file(data, shard), map_location="cpu", weights_only=False, mmap=subset)
    if not is_packed(data):   # legacy: padded tensors, raw particles
        return PaddedData.read(data, prep, frac, device, from_file=from_file, **cut_args)

    if not from_file:
        raise TypeError("a packed dataset is read from its file: pass the path")
    if prep is not None and not hasattr(prep, "norm_e"):
        raise TypeError("a packed dataset takes a prep with norm_e (a DataPrep) or none")
    events = PackedData.from_dict(data)
    if subset:
        events = _random_subset(events, int(len(events) * frac), device)
    if prep is not None:
        events.norm_e(prep)   # in place: a subset's tensors are copies, not the mapped file
    return events


def is_packed(obj) -> bool:
    """Returns whether ``obj`` is a packed dataset as ``torch.load`` gives it (``PackedData.to_dict``).

    Used for loading older kinds of datasets too, which hold padding or raw particles (e.g. ``load_dataset``).
    """
    return isinstance(obj, dict) and obj.get("format") == PACKED_FORMAT


def dataset_file(path: str, shard: int | None = None) -> str:
    """Returns the dataset file that ``path`` names, a ``.pt`` file or a dataset directory.

    A file is taken as it is. Of a directory it is the file of ``shard``, or without one the packed file, or the padded
    one where there is no packed file.

    Used for naming a dataset in a config by its directory alone (``load_dataset``, ``scripts/preflight.py``).

    Raises:
        ValueError: the packed file is stale: it sits next to a padded one whose meta.json lacks ``"format": "packed"``
            (the padded file was written after it).
    """
    if path.endswith(".pt"):
        return path
    if shard is not None:
        return f"{path}/data_packed_{shard:02d}.pt"
    packed, padded = f"{path}/data_packed.pt", f"{path}/data_prepped.pt"
    if not os.path.exists(packed):
        return padded
    meta = f"{path}/meta.json"
    if os.path.exists(padded) and os.path.exists(meta):
        with open(meta) as fh:
            if json.load(fh).get("format") != "packed":
                raise ValueError(f"{path}: data_packed.pt is stale (meta.json was written for data_prepped.pt); "
                                 "delete it or pass the file explicitly")
    return packed


# ---- plumbing --------------------------------------------------------------------------------------------------------

def _packed_outgoing_mask(offsets: Tensor) -> Tensor:
    """Returns the mask of the outgoing particles among the tokens of consecutive events: all but each event's first.

    ``offsets`` is those events' part of ``PackedData.offsets``; the mask is over ``tokens[offsets[0]:offsets[-1]]``.

    Shared by ``PackedData.species_counts`` and ``PackedData._norm_out_energy``.
    """
    n_tokens = int(offsets[-1] - offsets[0])
    incoming = offsets[:-1] - offsets[0]
    is_out   = torch.ones(n_tokens, dtype=torch.bool)
    is_out[incoming] = False
    return is_out


def _random_subset(events: PackedData, n: int, device) -> PackedData:
    """Returns ``n`` random events, the same every run; a memory-mapped file is read from front to back.

    The first ones of a ``shuffled`` file are such a subset: only the start of each stored tensor is read.

    Part of ``load_dataset``.
    """
    if events.shuffled:
        return events.select(torch.arange(n))
    chosen = fixed_shuffle(len(events), device)[:n].cpu()
    in_file_order, order = chosen.sort()
    subset = events.select(in_file_order)
    return subset.select(order.argsort())   # in the order of ``chosen``


# ---- temporary: old names that files still use until they change too -------------------------------------------------

def event_heads(ds):
    return ds.cut_after_incoming if hasattr(ds, "cut_after_incoming") else ds.trim(n_prefix() + 1)
