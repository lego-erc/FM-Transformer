"""The padded ``(B, L, 8)`` token layout, and the accessors that hide it.

```
tokens    [cond_0, E_dep, cond_1, ..., incoming, outgoing_1, ..., outgoing_n, padding]
           `------- prefix: n_prefix() ----'          cond_k: the conditioning tokens (set_layout)

channels  prefix token   [value_1, ..., value_w, 1, ..., 1, 0]   its w values, 1 up to channel 6, 0 in the pdgid's
          particle       [energy, momentum direction (3), position direction (3), pdgid]

m         (B, L)   1 on the tokens the flow generates (E_dep, the outgoing particles), 0 on the others
am        (B, L)   True on a real token, False on padding
```

Where a token sits depends on ``cond_scalars``, so never index the sequence directly: use ``_F`` (the features),
``_M`` (a mask) and ``DataStruct`` (a batch). The layout is process-global module state set by ``set_layout``, so
constructing a model or a loader mutates it. ``loss_mask`` builds ``m`` from ``am``, ``with_dirs`` replaces the
directions of some tokens, ``keep_wide_cond`` keeps a conditioning token of several values out of the manifold's
maps, ``vocab_index`` looks pdgids up in a sorted vocabulary, ``species_values`` reads a per-species table.
"""

import torch
from torch import Tensor
from torch.utils.data._utils.collate import default_collate_fn_map


# The conditioning tokens, each the ``per_event`` names whose values it holds side by side in channels 0, 1, ...; the
# default gives the prefix [Density, E_dep]. Where each name's values sit: (token, first channel, number of values).
_COND_TOKENS: tuple[tuple[str, ...], ...] = (("Density",),)
_COND_AT: dict[str, tuple[int, int, int]] = {"Density": (0, 0, 1)}

# Where a token's channels split: energy | momentum direction (3) | position direction (3) | pdgid (absent from
# ``model_in``): ``energy, mom, pos, pid = x.tensor_split(CHANNELS, dim=-1)``.
CHANNELS = (1, 4, 7)


def set_layout(cond_scalars, cond_dims: dict | None = None) -> None:
    """Sets the process-global token layout.

    Resolving a config and constructing a ``DataPrep`` or a ``GenerateOut`` call it, so each of them re-points every
    ``_F`` accessor.

    Args:
        cond_scalars: one entry per conditioning token, in order: a ``per_event`` name, or a list of names whose
            values the token holds side by side, e.g. ``["Density", ["Z", "A"], "Size"]``.
        cond_dims:    ``{name: number of values}`` of a name with more than one, e.g. ``{"Size": 3}``: a cuboid's
            edges. None: every name has one.

    Raises:
        ValueError: a token holds more than 7 values (the channels before the pdgid's).
    """
    global _COND_TOKENS, _COND_AT
    tokens, at = tuple((e,) if isinstance(e, str) else tuple(e) for e in cond_scalars), {}
    for i, token in enumerate(tokens):
        c = 0
        for n in token:
            w = (cond_dims or {}).get(n, 1)
            at[n], c = (0 if i == 0 else i + 1, c, w), c + w   # token 1 is E_dep
        if c > 7:
            raise ValueError(f"a conditioning token holds at most 7 values; got {token} with cond_dims {cond_dims}")
    _COND_TOKENS, _COND_AT = tokens, at


def cond_scalars() -> tuple[str, ...]:
    """Returns the names of the conditioning values, token by token."""
    return tuple(_COND_AT)


def cond_dim(name: str) -> int:
    """Returns the number of values of ``name``: 1 for a name outside the layout."""
    return _COND_AT[name][2] if name in _COND_AT else 1


def n_prefix() -> int:
    """Returns the number of prefix tokens: the conditioning tokens and E_dep."""
    return len(_COND_TOKENS) + 1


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


def prefix_widths() -> tuple[int, ...]:
    """Returns the number of values each prefix token holds, in token order (E_dep, token 1, holds one)."""
    w = [sum(cond_dim(n) for n in t) for t in _COND_TOKENS]
    return tuple(w[:1] + [1] + w[1:])


def cond_positions() -> tuple[list[int], list[int]]:
    """Returns the token and the channel of every conditioning value, in the order of ``cond_scalars``."""
    at = [(s, c + k) for s, c, w in _COND_AT.values() for k in range(w)]
    return [s for s, _ in at], [c for _, c in at]


class _F:
    """Named views into the features ``f`` (..., L, 8): writing through one writes ``f``.

    ```
    view                  tokens                         channels                     shape
    d                     cond_scalars[0] (token 0)      value                        (...)
    edep                  E_dep (token 1)                value                        (...)
    cond(name)            the token that holds name      its value(s)                 (...), or (..., cond_dim)
    non_p / non_cc        prefix                         all 8 / the manifold's 7     (..., n_prefix, 8 / 7)
    in_p / in_cc          incoming                       all 8 / the manifold's 7     (..., 1, 8 / 7)
    out_p / out_cc        outgoing                       all 8 / the manifold's 7     (..., n_out, 8 / 7)
    model_in              every token                    the manifold's 7             (..., L, 7)
    energy / pdgids       every token                    energy / pdgid               (..., L, 1)
    mom / pos             every token                    momentum / position dir.     (..., L, 3)
    in_energy             incoming                       energy                       (..., 1)
    in_mom / in_pos       incoming                       momentum / position dir.     (..., 3)
    in_pid                incoming                       pdgid                        (...)
    out_energy / out_pid  outgoing                       energy / pdgid               (..., n_out)
    out_mom / out_pos     outgoing                       momentum / position dir.     (..., n_out, 3)
    ```

    ``n_out = L - n_prefix - 1`` here: every outgoing slot, padding included.
    """

    def __init__(self, f: Tensor) -> None:
        self.full = f

    # The prefix values: the first conditioning token's first, E_dep, any conditioning value by name
    @property
    def d(self) -> Tensor: return self.full[..., 0, 0]
    @property
    def edep(self) -> Tensor: return self.full[..., 1, 0]
    def cond(self, name: str) -> Tensor: return self.full[..., cond_slot(name), cond_channels(name)]

    # Token groups: prefix (..., n_prefix, .), incoming (..., 1, .), outgoing (..., n_out, .); *_p with the pdgid
    # channel, *_cc the 7 channels the manifold holds
    @property
    def non_p(self) -> Tensor: return self.full[..., :n_prefix(), :]
    @property
    def in_p(self) -> Tensor: return self.full[..., n_prefix():n_prefix() + 1, :]
    @property
    def out_p(self) -> Tensor: return self.full[..., n_prefix() + 1:, :]
    @property
    def non_cc(self) -> Tensor: return self.full[..., :n_prefix(), 0:7]
    @property
    def in_cc(self) -> Tensor: return self.full[..., n_prefix():n_prefix() + 1, 0:7]
    @property
    def out_cc(self) -> Tensor: return self.full[..., n_prefix() + 1:, 0:7]

    # Channels of every token (..., L, .)
    @property
    def model_in(self) -> Tensor: return self.full[..., 0:7]
    @property
    def energy(self) -> Tensor: return self.full[..., 0:1]
    @property
    def pdgids(self) -> Tensor: return self.full[..., -1:]
    @property
    def mom(self) -> Tensor: return self.full[..., 1:4]
    @property
    def pos(self) -> Tensor: return self.full[..., 4:7]

    # A particle's channels: the incoming particle (..., .) ...
    @property
    def in_energy(self) -> Tensor: return self.full[..., n_prefix(), 0:1]
    @property
    def in_mom(self) -> Tensor: return self.full[..., n_prefix(), 1:4]
    @property
    def in_pos(self) -> Tensor: return self.full[..., n_prefix(), 4:7]
    @property
    def in_pid(self) -> Tensor: return self.full[..., n_prefix(), -1]

    # ... and the outgoing particles (..., n_out, .)
    @property
    def out_energy(self) -> Tensor: return self.full[..., n_prefix() + 1:, 0]
    @property
    def out_mom(self) -> Tensor: return self.full[..., n_prefix() + 1:, 1:4]
    @property
    def out_pos(self) -> Tensor: return self.full[..., n_prefix() + 1:, 4:7]
    @property
    def out_pid(self) -> Tensor: return self.full[..., n_prefix() + 1:, -1]


class _M:
    """Named views into a mask (..., L): the loss mask ``m`` or the attention mask ``am``."""

    def __init__(self, m: Tensor) -> None:
        self.full = m.squeeze(-1) if m.dim() > 2 else m  # accepts (B, L) or (B, L, 1); callers mix the two

    @property
    def edep(self) -> Tensor: return self.full[..., 1]
    @property
    def out_p(self) -> Tensor: return self.full[..., n_prefix() + 1:]
    @property
    def fwd(self) -> Tensor: return self.full[..., n_prefix()] == 0   # of ``m``: the incoming particle is given


def loss_mask(am: Tensor, n_prefix: int) -> Tensor:
    """Builds the loss mask ``m``: ``am`` without the prefix and incoming tokens, plus the E_dep token (token 1)."""
    m = am.long()
    m[..., :n_prefix + 1] = 0
    m[..., 1] = 1
    return m


def with_dirs(x: Tensor, tokens: Tensor, mom: Tensor | None = None, pos: Tensor | None = None) -> Tensor:
    """Returns the tokens ``x`` with the momentum and / or position directions of ``tokens`` replaced.

    Args:
        x:      (..., L, 8), the tokens.
        tokens: (..., L) bool, True on the tokens that take the new directions; the others keep theirs.
        mom:    (..., L, 3), the new momentum directions, or None to keep them.
        pos:    (..., L, 3), the new position directions, or None to keep them.
    """
    energy, mom_x, pos_x, pid = x.tensor_split(CHANNELS, dim=-1)
    new = torch.cat((energy, mom_x if mom is None else mom, pos_x if pos is None else pos, pid), dim=-1)
    return torch.where(tokens.unsqueeze(-1), new, x)


def keep_wide_cond(x: Tensor, stored: Tensor) -> Tensor:
    """Returns ``x`` with every conditioning token that holds several values as it is in ``stored``; writes ``x``.

    A map of the product manifold (the projection, a step, the training path) puts a token's channels past 0 on a
    sphere factor. That is right for a (1, 1, 1) filler and wrong for a value, so whatever such a map returns passes
    through here.

    Args:
        x:      (..., L, C), the tokens the map returned.
        stored: (..., L, C), the tokens it was given.
    """
    wide = [i for i, w in enumerate(prefix_widths()) if w > 1]
    if wide:
        x[..., wide, :] = stored[..., wide, :]
    return x


def vocab_index(vocab: Tensor, ids: Tensor) -> tuple[Tensor, Tensor]:
    """Returns each id's index into the sorted ``vocab`` and whether the id is in it.

    An id that is not in ``vocab`` gets its insertion point, or the last index if it lies past the end.
    """
    idx = torch.searchsorted(vocab, ids).clamp(max=len(vocab) - 1)
    return idx, vocab[idx] == ids


def species_values(table: dict, pid: Tensor, like: Tensor) -> tuple[Tensor, Tensor]:
    """Returns each pid's value from ``table`` (``{pdgid: value}``) and whether the pid is in the table.

    A pid that is not in the table gets 0. The values take ``like``'s dtype and device.
    """
    own = pid.unsqueeze(-1) == pid.new_tensor(list(table))   # (..., n_species), one-hot or all false
    return (own * like.new_tensor(list(table.values()))).sum(-1), own.any(-1)


class DataStruct:
    """A batch of events: the features ``f``, the loss mask ``m`` and the attention mask ``am``.

    ``f`` is an ``_F``, ``m`` and ``am`` are ``_M``: the tensor itself is ``.full``. Indexing, ``trim``, ``to`` and
    ``pin_memory`` apply to all three and return a new ``DataStruct``.
    """

    def __init__(self, f: Tensor, m: Tensor, am: Tensor, edep_layers: Tensor | None = None) -> None:
        self.f, self.m, self.am = _F(f), _M(m), _M(am)
        self.edep_layers = edep_layers  # (B, n_layers), the per-layer E_dep, or None; only an ``edep_ae`` flow reads it

    def __len__(self) -> int:
        return self.f.full.shape[0]

    def _map(self, fn) -> "DataStruct":
        """Applies ``fn`` to every tensor."""
        e = self.edep_layers
        return type(self)(fn(self.f.full), fn(self.m.full), fn(self.am.full), None if e is None else fn(e))

    def __getitem__(self, idx: int | Tensor) -> "DataStruct":
        return self._map(lambda t: t[idx])

    def trim(self, L: int) -> "DataStruct":
        """Cuts the token axis to its first ``L`` tokens."""
        return type(self)(self.f.full[:, :L], self.m.full[:, :L], self.am.full[:, :L], self.edep_layers)

    def pin_memory(self) -> "DataStruct":
        """Pins every tensor's memory: what a DataLoader with ``pin_memory`` calls on a batch."""
        return self._map(lambda t: t.contiguous().pin_memory())

    def to(self, *args, **kwargs) -> "DataStruct":
        """Moves every tensor as ``Tensor.to`` does, non-blocking unless told otherwise."""
        kwargs.setdefault("non_blocking", True)
        return self._map(lambda t: t.to(*args, **kwargs))

    @staticmethod
    def _collate(batch, *, collate_fn_map=None) -> "DataStruct":
        """Stacks single events to a batch; registered below as torch's default collate for a ``DataStruct``."""
        e = [s.edep_layers for s in batch]
        return DataStruct(
            torch.stack([s.f.full  for s in batch]),
            torch.stack([s.m.full  for s in batch]),
            torch.stack([s.am.full for s in batch]),
            None if e[0] is None else torch.stack(e),
        )


default_collate_fn_map[DataStruct] = DataStruct._collate
