"""Packing padded tensors into a ``PackedData``, the step before a ``data_packed.pt`` is written.

```
pack     padded ``(f, m, am[, edep_layers])`` -> PackedData, refusing what ``unpack`` would not give back
concat   PackedData parts -> one, as packing their padded tensors in one go would
```

The docstring of ``data/load/packed.py`` shows the two forms.
"""

from dataclasses import replace

import torch
import torch.nn.functional as F
from torch import Tensor

from legofmt.data.load.packed import PackedData
from legofmt.data.struct import prefix_widths


def pack(f: Tensor, m: Tensor, am: Tensor, n_prefix: int, edep_layers: Tensor | None = None,
         out_energy_mev: bool = True) -> PackedData:
    """Packs padded tensors, refusing any that ``unpack`` would not give back.

    Used for saving disk space and memory, as the padding is not stored (``scripts/gen_data.py``).

    Args:
        f:           (N, L, 8) float32, the tokens; float64 also keeps the PDG ids exact (``pdgid``).
        m:           (N, L) int64, the loss mask.
        am:          (N, L) bool, the attention mask.
        n_prefix:    the number of prefix tokens.
        edep_layers: (N, n_layers), the per-layer E_dep, carried along; None: the dataset has none.
        out_energy_mev: the outgoing energy is in MeV, as ``DataPrep.prep`` writes it; false: the tensors of an
            older file, on the legacy log scale.

    Raises:
        TypeError:  a mask has another dtype.
        ValueError: an event has no incoming token; ``am`` is not one block from token 0; ``m`` does not follow from
            ``am``; the prefix tokens (outside their values) or the padding tokens (outside channel 0) are not one
            template; an event's padding tokens differ in channel 0; ``f`` holds a NaN.
    """
    if m.dtype != torch.int64 or am.dtype != torch.bool:
        raise TypeError(f"expected m int64, am bool; got {m.dtype}, {am.dtype}")
    n_tokens = am.sum(1)              # the real tokens per event
    if (n_tokens <= n_prefix).any():
        raise ValueError(f"an event has no incoming token after its {n_prefix} prefix tokens")

    particles = f[:, n_prefix:][am[:, n_prefix:]]
    pdgid     = torch.round(particles[:, 7]).to(torch.int32) if f.dtype == torch.float64 else None   # float32 rounds it
    f         = f.float()
    L         = f.shape[1]
    W         = max(prefix_widths())   # the values a prefix token holds, at most
    is_padded = n_tokens < L
    last      = f[:, -1]               # each event's last token: padding if the event has any
    events = PackedData(
        prefix=f[:, :n_prefix, :W].squeeze(-1).clone(),   # W = 1: (N, n_prefix)
        tokens=particles.float(),
        offsets=F.pad((n_tokens - n_prefix).cumsum(0), (1, 0)),
        pad_e0=torch.where(is_padded, last[:, 0], torch.nan),
        pad_token=_template(last[is_padded], n_values=1),
        prefix_token=_template(f[:, 0], n_values=W),
        n_prefix=n_prefix,
        L=L,
        edep_layers=None if edep_layers is None else edep_layers.clone(),
        out_energy_mev=out_energy_mev,
        pdgid=pdgid,
    )

    _check_round_trip(events, f, m, am)   # for all the other ValueErrors: unpack gives back something else
    return events


def concat(parts: list[PackedData]) -> PackedData:
    """Joins datasets event-wise, as packing their padded tensors in one go would.

    Used for making one dataset out of parts that are simulated separately (``scripts/gen_data.py``).

    Raises:
        ValueError: the parts disagree on ``n_prefix``, ``L``, the template tokens, on carrying ``edep_layers`` or
            exact PDG ids, or on the unit of the outgoing energy.
    """
    forms = {(p.n_prefix, p.L, p.out_energy_mev, p.edep_layers is None, p.pdgid is None) for p in parts}
    if len(forms) > 1:
        raise ValueError(f"parts disagree on (n_prefix, L, out_energy_mev, no edep_layers, no pdgid): {sorted(forms)}")

    def cat(name):
        tensors = [getattr(p, name) for p in parts]
        return None if tensors[0] is None else torch.cat(tensors)

    n_own = torch.cat([p.offsets.diff() for p in parts])   # each event's incoming and outgoing tokens
    return replace(
        parts[0],
        prefix=cat("prefix"),
        tokens=cat("tokens"),
        offsets=F.pad(n_own.cumsum(0), (1, 0)),
        pad_e0=cat("pad_e0"),
        pad_token=_shared_template([p.pad_token for p in parts], "pad_token"),
        prefix_token=_shared_template([p.prefix_token for p in parts], "prefix_token"),
        edep_layers=cat("edep_layers"),
        pdgid=cat("pdgid"),
        shuffled=False,
    )


# ---- plumbing --------------------------------------------------------------------------------------------------------

def _check_round_trip(events: PackedData, f: Tensor, m: Tensor, am: Tensor) -> None:
    """Raises unless ``events`` unpack to the padded tensors ``(f, m, am)`` they were packed from.

    Part of ``pack``.

    Raises:
        ValueError: the first entry that differs, or that is NaN.
    """
    f_back, m_back, am_back = events.unpack()[:3]
    for name, given, back in (("am", am, am_back), ("m", m, m_back), ("f", f, f_back)):
        if not torch.equal(given, back):
            raise ValueError(f"{name}{(given != back).nonzero()[0].tolist()} does not come back from the packed form "
                             "(legofmt.data.load.packed), or is NaN")


def _template(tokens: Tensor, n_values: int) -> Tensor:
    """Returns the token that all ``tokens`` (n, 8) share, NaN in the first ``n_values`` channels, which differ.

    ``pack`` checks by its round trip that no other channel differs. Without any token all channels are NaN.

    Part of ``pack``.
    """
    if len(tokens) == 0:
        return tokens.new_full((8,), torch.nan)
    template = tokens[0].clone()
    template[:n_values] = torch.nan
    return template


def _shared_template(templates: list[Tensor], name: str) -> Tensor:
    """Returns the template token that the parts share; a part without such a token (all NaN) does not count.

    Part of ``concat``.

    Raises:
        ValueError: two parts have different templates.
    """
    known = [t for t in templates if not t.isnan().all()]
    if not known:
        return templates[0]
    first = known[0]
    if not all(torch.equal(t.nan_to_num(), first.nan_to_num()) for t in known):   # NaN: the tokens' own channels
        raise ValueError(f"parts disagree on {name}")
    return first
