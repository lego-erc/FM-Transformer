"""An event as a sequence of tokens, and a batch of events: ``DataStruct(f, m, am)``.

```
f         (B, L, 8)   the tokens: L per event, padding included, of 8 channels each
m         (B, L)      the loss mask: 1 on a token the flow generates, 0 on one that is given
am        (B, L)      the attention mask: True on a real token, False on padding

token     0        1       2 .. n_prefix-1    n_prefix    n_prefix+1 ..                  .. L-1
          cond_0   E_dep   cond_1, cond_2 ..  incoming    outgoing_1, outgoing_2 ..      padding
m         0        1       0                  0           1                              0

channel           0         1:4                   4:7                   7
a particle        energy    momentum direction    position direction    pdgid
a prefix token    value     1                     1                     0
```

A particle's position is the point on the cuboid's surface where it leaves; the incoming particle's is where its
straight line would leave (``geometry/raytracing_proj.py``).

The prefix, the tokens before the incoming particle, holds E_dep and the conditioning values (``cond_scalars``: the
density, the size, ...). A conditioning token ``cond_k`` may hold several values, in channels 0, 1, ...

The parts have names: ``ds.f`` is an ``_F``, ``ds.m`` and ``ds.am`` are ``_M``.

```
ds.f.edep   ds.f.cond("Size")   ds.f.in_mom   ds.f.out_energy   ds.am.out_p      views: writing one writes the tensor
ds.f.full   ds.m.full   ds.am.full                                               the whole tensors
```

Use the names, not indices: where a token sits depends on the ``cond_scalars``. ``set_layout`` sets that layout for the
whole process; resolving a config and constructing a ``DataPrep`` or a ``GenerateOut`` call it.
"""

import torch
from torch import Tensor
from torch.utils.data._utils.collate import default_collate_fn_map   # temporary, for the last lines of this file

EDEP_TOKEN = 1   # the place of the E_dep token


class DataStruct:
    """A batch of events: the tokens ``f``, the loss mask ``m`` and the attention mask ``am``.

    Indexing, ``trim``, ``to`` and ``pin_memory`` apply to all of them and return a new ``DataStruct``. The package
    calls such a batch ``ds_t``; the ``_t`` does not stand for a time.
    """

    def __init__(self, f: Tensor, m: Tensor, am: Tensor, edep_layers: Tensor | None = None,
                 lengths: Tensor | None = None) -> None:
        self.f, self.m, self.am = _F(f), _M(m), _M(am)
        self.edep_layers = edep_layers  # (B, n_layers), the per-layer E_dep, or None; only an ``edep_ae`` flow reads it
        self._lengths    = lengths      # ``lengths``, where they are known already

    @classmethod
    def of(cls, batch: "DataStruct | tuple") -> "DataStruct":
        """Turns the tensors ``(f, m, am)`` into a ``DataStruct``, unless ``batch`` is one already.

        Used for letting callers hand over a batch as plain tensors (e.g. ``Solvers._generate_batch``).
        """
        return batch if isinstance(batch, cls) else cls(*batch)

    def __len__(self) -> int:
        return self.f.full.shape[0]

    @property
    def lengths(self) -> Tensor:
        """Each event's number of tokens, (B,), on the CPU.

        ``cut_to_bucket`` counts them, and the batch it returns keeps them: a batch that was cut on the CPU needs no
        host-device sync for them on the GPU. Any other batch counts them at every call.

        Used for running short events without the padding of long ones (``TrainStep``, ``Solvers``).
        """
        return self.am.full.sum(1).cpu() if self._lengths is None else self._lengths

    def __getitem__(self, idx: int | Tensor) -> "DataStruct":
        return self._map(lambda t: t[idx])

    def replace(self, f: Tensor | None = None, m: Tensor | None = None) -> "DataStruct":
        """Returns the batch with other tokens ``f`` or another loss mask ``m``; everything else is kept.

        Used for handing the flow a changed batch while the original stays as it was (``Frame``, ``TrainStep``).
        """
        f = self.f.full if f is None else f
        m = self.m.full if m is None else m
        return type(self)(f, m, self.am.full, self.edep_layers, self._lengths)

    def trim(self, L: int, lengths: Tensor | None = None) -> "DataStruct":
        """Cuts the token axis to its first ``L`` tokens; ``lengths`` are the result's, if they are known.

        Used for not computing on padding (e.g. ``cut_to_bucket``, ``Solvers._solve``).
        """
        return type(self)(self.f.full[:, :L], self.m.full[:, :L], self.am.full[:, :L], self.edep_layers, lengths)

    def cut_to_bucket(self, buckets) -> "DataStruct":
        """Cuts the token axis to the smallest of the sorted ``buckets`` that holds the longest event.

        Used for training with little padding, yet few batch lengths to compile for (``LEGOLtng``, ``TrainStep``).
        """
        lengths = self.lengths
        return self.trim(int(smallest_bucket(lengths.max(), buckets)), lengths)

    def pin_memory(self) -> "DataStruct":
        """Pins every tensor's memory: what a DataLoader with ``pin_memory`` calls on a batch.

        Used for copying batches to the GPU without slowing training down (PyTorch, ``LEGOLtng``).
        """
        return self._map(lambda t: t.contiguous().pin_memory(), self._lengths)

    def to(self, *args, **kwargs) -> "DataStruct":
        """Moves every tensor as ``Tensor.to`` does, non-blocking unless told otherwise.

        Used for training without waiting until a batch has reached the GPU (e.g. Lightning).
        """
        kwargs.setdefault("non_blocking", True)
        return self._map(lambda t: t.to(*args, **kwargs), self._lengths)

    def _map(self, fn, lengths: Tensor | None = None) -> "DataStruct":
        """Applies ``fn`` to every tensor; ``lengths`` are the result's, if they are known.

        Shared by ``to``, ``pin_memory`` and indexing.
        """
        edep_layers = None if self.edep_layers is None else fn(self.edep_layers)
        return type(self)(fn(self.f.full), fn(self.m.full), fn(self.am.full), edep_layers, lengths)


class _F:
    """A wrapper around the tokens ``f`` (..., L, 8) that names their parts: each is a view, so writing it writes ``f``.

    ```
    _p     all 8 channels of a token             in_ , out_   the incoming particle, the outgoing ones
    _cc    the 7 without the pdgid               non_         no particle: the prefix
    ```

    ``n_out = L - n_prefix - 1`` below: every outgoing slot, padding included. Tokens without the pdgid, (..., L, 7),
    have every name but ``pdgids``, ``in_pid`` and ``out_pid``.
    """

    def __init__(self, f: Tensor) -> None:
        self.full = f

    # every token
    energy     = property(lambda s: s.full[..., 0:1])                             # (..., L, 1)
    mom        = property(lambda s: s.full[..., 1:4])                             # (..., L, 3)
    pos        = property(lambda s: s.full[..., 4:7])                             # (..., L, 3)
    pdgids     = property(lambda s: s.full[..., -1:])                             # (..., L, 1)
    model_in   = property(lambda s: s.full[..., :7])                              # (..., L, 7), no pdgid

    # the prefix
    d          = property(lambda s: s.full[..., 0, 0])                            # (...), the first value: the density
    edep       = property(lambda s: s.full[..., EDEP_TOKEN, 0])                   # (...)
    non_p      = property(lambda s: s.full[..., :n_prefix(), :])                  # (..., n_prefix, 8)
    non_cc     = property(lambda s: s.non_p[..., :7])                             # (..., n_prefix, 7)

    # the incoming particle
    incoming   = property(lambda s: s.full[..., n_prefix(), :])                   # (..., 8)
    in_energy  = property(lambda s: s.incoming[..., 0:1])                         # (..., 1)
    in_mom     = property(lambda s: s.incoming[..., 1:4])                         # (..., 3)
    in_pos     = property(lambda s: s.incoming[..., 4:7])                         # (..., 3)
    in_pid     = property(lambda s: s.incoming[..., -1])                          # (...)
    in_p       = property(lambda s: s.incoming.unsqueeze(-2))                     # (..., 1, 8), as a set of one token
    in_cc      = property(lambda s: s.in_p[..., :7])                              # (..., 1, 7)

    # the outgoing particles
    out_p      = property(lambda s: s.full[..., n_prefix() + 1:, :])              # (..., n_out, 8)
    out_energy = property(lambda s: s.out_p[..., 0])                              # (..., n_out)
    out_mom    = property(lambda s: s.out_p[..., 1:4])                            # (..., n_out, 3)
    out_pos    = property(lambda s: s.out_p[..., 4:7])                            # (..., n_out, 3)
    out_pid    = property(lambda s: s.out_p[..., -1])                             # (..., n_out)
    out_cc     = property(lambda s: s.out_p[..., :7])                             # (..., n_out, 7)

    def cond(self, name: str) -> Tensor:
        """Returns the conditioning value ``name``, (...), or its several values, (..., cond_dim).

        Used for finding an event's size or material whichever conditions a model has (e.g. ``DataPrep.decode``).

        Raises:
            ValueError: ``name`` is not a conditioning value.
        """
        if name not in _COND_AT:
            raise ValueError(f"{name!r} not in cond_scalars {cond_scalars()}")
        token, channel, width = _COND_AT[name]
        channels = channel if width == 1 else slice(channel, channel + width)
        return self.full[..., token, channels]


class _M:
    """A wrapper around a mask (..., L), the loss mask ``m`` or the attention mask ``am``, that names its parts."""

    def __init__(self, m: Tensor) -> None:
        self.full = m.squeeze(-1) if m.dim() > 2 else m   # lego-eval passes (B, L, 1)

    edep  = property(lambda s: s.full[..., EDEP_TOKEN])        # (...)
    out_p = property(lambda s: s.full[..., n_prefix() + 1:])   # (..., n_out)
    # of ``m``, (...): the incoming particle is given. False on a legacy inverse-mask event, which generates it
    is_forward = property(lambda s: s.full[..., n_prefix()] == 0)


# ---- the layout ------------------------------------------------------------------------------------------------------

# What ``set_layout`` sets: the number of values each prefix token holds, and where each conditioning value sits,
# {name: (token, first channel, number of values)}. The default is the prefix [Density, E_dep].
_WIDTHS: tuple[int, ...] = (1, 1)
_COND_AT: dict[str, tuple[int, int, int]] = {"Density": (0, 0, 1)}


def set_layout(cond_scalars, cond_dims: dict | None = None) -> None:
    """Sets the token layout of the whole process.

    Used for letting config and dataset decide what the models are conditioned on (e.g. ``_build_flow``, ``DataPrep``).

    Args:
        cond_scalars: one entry per conditioning token, in order: a ``per_event`` name, or a list of names whose
            values the token holds side by side, e.g. ``["Density", ["Z", "A"], "Size"]``.
        cond_dims:    ``{name: number of values}`` of a name with more than one, e.g. ``{"Size": 3}``: a cuboid's
            edges. None: every name has one.

    Raises:
        ValueError: a token holds more than 7 values (the channels before the pdgid's).
    """
    global _WIDTHS, _COND_AT
    widths, at = {EDEP_TOKEN: 1}, {}   # by token: the number of values it holds
    for i, entry in enumerate(cond_scalars):
        token   = i if i < EDEP_TOKEN else i + 1   # the E_dep token stands between them
        names   = (entry,) if isinstance(entry, str) else tuple(entry)
        n_held  = 0
        for name in names:
            width    = (cond_dims or {}).get(name, 1)
            at[name] = (token, n_held, width)   # its values follow those the token holds so far
            n_held  += width
        if n_held > 7:
            raise ValueError(f"a conditioning token holds at most 7 values; got {names} with cond_dims {cond_dims}")
        widths[token] = n_held
    _WIDTHS, _COND_AT = tuple(widths[token] for token in sorted(widths)), at


def layout_of(conf: dict) -> tuple:
    """Returns the arguments of ``set_layout`` from a ``model_conf``, an ``mm_conf`` or a dataset's meta.json.

    Without ``cond_scalars`` (the first models and datasets) the density is the only one.

    Used for reading old configs and datasets too, which do not name their conditions (e.g. ``DataPrep``).
    """
    return conf.get("cond_scalars", ("Density",)), conf.get("cond_dims")


def n_prefix() -> int:
    """Returns the number of prefix tokens: the conditioning tokens and E_dep.

    Used for finding an event's particles, however many conditions stand before them (e.g. ``_F``).
    """
    return len(_WIDTHS)


def prefix_widths() -> tuple[int, ...]:
    """Returns the number of values each prefix token holds, in token order (E_dep, token 1, holds one).

    Used for giving the model several values in one token, such as a cuboid's edges (e.g. ``restore_wide_cond``).
    """
    return _WIDTHS


def cond_scalars() -> tuple[str, ...]:
    """Returns the names of the conditioning values in token order, those that share a token one after the other.

    ``("Density", "Z", "A", "Size")`` for the config's ``["Density", ["Z", "A"], "Size"]``.

    Used for giving the models their conditions in the right order (e.g. ``DataPrep.add_prefix``).
    """
    return tuple(_COND_AT)


def cond_dim(name: str) -> int:
    """Returns the number of values of ``name``: 1 for a name outside the layout.

    Used for letting a condition have several values, such as a cuboid's edges (e.g. ``size_is_cuboid``,
    ``GenerateOut``).
    """
    return _COND_AT[name][2] if name in _COND_AT else 1


def size_is_cuboid() -> bool:
    """Returns whether ``Size`` holds a cuboid's three edges, each event's own, rather than a cube's one edge.

    False with the legacy ``cuboid_dim`` too: that is one shape for all events.

    Used for running models of cubes and models of cuboids with the same code (e.g. ``Frame``).
    """
    return cond_dim("Size") == 3


def n_cond() -> int:
    """Returns the number of conditioning values: a cuboid's Size holds three.

    Used for letting a model take any number of conditioning values (``_build_mult``, ``GenerateOut``).
    """
    return sum(width for _, _, width in _COND_AT.values())


def cond_columns(name: str) -> list[int]:
    """Returns the columns of ``name`` in a (B, n_cond) table of all conditioning values, a column per value.

    ``[3, 4, 5]`` for ``Size`` where the values are ``[Density, Z, A, Size, Size, Size]``.

    Used for finding a cuboid's edges in a model's input, whichever conditions it has (e.g. ``GenerateOut``).
    """
    name_of_value = [n for n in cond_scalars() for _ in range(cond_dim(n))]   # [Density, Z, A, Size, Size, Size]
    return [i for i, n in enumerate(name_of_value) if n == name]


# ---- building and changing tokens ------------------------------------------------------------------------------------

# where a token's channels split: energy | momentum direction | position direction | pdgid (absent from ``model_in``)
CHANNELS = (1, 4, 7)

# a prefix token that holds no value yet: 1 in the direction channels, which a sphere projection can normalise
EMPTY_PREFIX_TOKEN = (0, 1, 1, 1, 1, 1, 1, 0)


def prefix_tokens(scalars: Tensor, edep: Tensor | float = 0.0) -> Tensor:
    """Builds the prefix tokens, (B, n_prefix, 8), as the layout on top of this file has them.

    Used for telling the flow an event's material and size (``DataPrep.add_prefix``, ``GenerateOut._initial_tokens``).

    Args:
        scalars: (B, n), the conditioning values in the order of ``cond_scalars``.
        edep:    (B,), the value of the E_dep token.
    """
    prefix = scalars.new_tensor(EMPTY_PREFIX_TOKEN).repeat(len(scalars), n_prefix(), 1)
    prefix[:, EDEP_TOKEN, 0] = edep
    for name, (token, channel, width) in _COND_AT.items():
        prefix[:, token, channel:channel + width] = scalars[:, cond_columns(name)]
    return prefix


def loss_mask(am: Tensor, n_prefix: int) -> Tensor:
    """Builds the loss mask ``m``: ``am`` without the prefix and the incoming particle, but with the E_dep token.

    Used for telling the flow what to generate and what is given (e.g. ``PackedData.unpack``,
    ``GenerateOut.build_batch``).
    """
    m = am.long()
    m[..., :n_prefix + 1] = 0   # given: the prefix and the incoming particle ...
    m[..., EDEP_TOKEN]    = 1   # ... but for E_dep
    return m


def outgoing_mask(x: Tensor) -> Tensor:
    """Returns the mask of the outgoing slots of ``x`` (..., L, C): (L,) bool, True after the incoming token.

    Used for magnifying the tiny deflections and energy losses of the outgoing particles only (``Frame._changes``).
    """
    return torch.arange(x.shape[-2], device=x.device) > n_prefix()


def replace_channels(x: Tensor, changed: Tensor, energy: Tensor | None = None, mom: Tensor | None = None,
                     pos: Tensor | None = None) -> Tensor:
    """Replaces the energy, momentum direction and / or position direction of the tokens ``changed``; returns a copy.

    Used for letting the flow work on events in a form that is easier to learn (``Frame``).

    Args:
        x:       (..., L, 7 or 8), the tokens.
        changed: (..., L) bool, True on the tokens that take the new values; the others keep theirs.
        energy:  (..., L, 1), the new energies, or None to keep them.
        mom:     (..., L, 3), the new momentum directions, or None to keep them.
        pos:     (..., L, 3), the new position directions, or None to keep them.
    """
    old_energy, old_mom, old_pos, pdgid = x.tensor_split(CHANNELS, dim=-1)   # 7 channels: an empty pdgid
    new = torch.cat((old_energy if energy is None else energy,
                     old_mom if mom is None else mom,
                     old_pos if pos is None else pos,
                     pdgid), dim=-1)
    return torch.where(changed.unsqueeze(-1), new, x)


def restore_wide_cond(x: Tensor, stored: Tensor) -> Tensor:
    """Puts the conditioning tokens that hold several values back as they are in ``stored``; writes and returns ``x``.

    The manifold (its projection, a step, the training path) normalises a token's channels 1:4 and 4:7 as directions.
    That suits the filler (1, 1, 1), but it changes a value that sits there, such as a cuboid's edges, and the network
    must see those as they were given.

    Used for conditioning the flow on the true material and size (e.g. ``ProjectModel``).

    Args:
        x:      (..., L, C), the tokens that the manifold changed.
        stored: (..., L, C), the tokens that still hold the values.
    """
    for token, width in enumerate(prefix_widths()):
        if width > 1:
            x[..., token, :] = stored[..., token, :]
    return x


# ---- lookups in a sorted table, and in a table per species -----------------------------------------------------------

def smallest_bucket(n: Tensor, buckets) -> Tensor:
    """Returns, for each length of ``n``, the smallest of the sorted ``buckets`` that holds it.

    Used for training with little padding, yet few lengths to compile for (e.g. ``DataStruct.cut_to_bucket``).
    """
    buckets = torch.as_tensor(buckets, device=n.device)
    return buckets[torch.searchsorted(buckets, n.contiguous())]


def vocab_index(vocab: Tensor, ids: Tensor) -> tuple[Tensor, Tensor]:
    """Returns each id's index into the sorted ``vocab`` and whether the id is in it.

    An id that is not in ``vocab`` gets its insertion point, or the last index if it lies past the end.

    Used for finding a species' own weights or table entries by its PDG id (e.g. ``Flow.convert_pdgids``).
    """
    idx = torch.searchsorted(vocab, ids.contiguous()).clamp(max=len(vocab) - 1)
    return idx, vocab[idx] == ids


def species_values(table: dict, pid: Tensor, like: Tensor) -> tuple[Tensor, Tensor]:
    """Returns each pid's value from ``table`` (``{pdgid: value}``) and whether the pid is in the table.

    A pid that is not in the table gets 0. The values take ``like``'s dtype and device.

    Used for letting some species deposit more than their kinetic energy (``EnergyScales``, ``absorbed_deposit``).
    """
    species, values = zip(*sorted(table.items()))
    index, known    = vocab_index(pid.new_tensor(species), pid)
    return torch.where(known, like.new_tensor(values)[index], 0.0), known


# ---- temporary: old names that files still use until they change too -------------------------------------------------

_M.fwd         = _M.is_forward
keep_wide_cond = restore_wide_cond


def with_dirs(x, tokens, mom=None, pos=None):
    return replace_channels(x, tokens, mom=mom, pos=pos)


def cond_slot(name: str) -> int:
    """Returns the index of the token that holds ``name``.

    The first conditioning token is token 0; the others are shifted by one, because token 1 is E_dep.

    Raises:
        ValueError: ``name`` is not a conditioning value.
    """
    if name not in _COND_AT:
        raise ValueError(f"{name!r} not in cond_scalars {cond_scalars()}")
    return _COND_AT[name][0]


def cond_channels(name: str) -> int | slice:
    """Returns the channel of ``name`` in its token, or the slice of its channels when it has several values."""
    _, c, w = _COND_AT[name]
    return c if w == 1 else slice(c, c + w)


def cond_positions() -> tuple[list[int], list[int]]:
    """Returns the token and the channel of every conditioning value, in the order of ``cond_scalars``."""
    at = [(s, c + k) for s, c, w in _COND_AT.values() for k in range(w)]
    return [s for s, _ in at], [c for _, c in at]


def _collate(batch, *, collate_fn_map=None) -> DataStruct:
    """Stacks single events to a batch: torch's default collate for a ``DataStruct``."""
    e = [s.edep_layers for s in batch]
    return DataStruct(
        torch.stack([s.f.full  for s in batch]),
        torch.stack([s.m.full  for s in batch]),
        torch.stack([s.am.full for s in batch]),
        None if e[0] is None else torch.stack(e),
    )


default_collate_fn_map[DataStruct] = _collate   # data/load/loader.py still needs it for ``batched_sampler: false``
