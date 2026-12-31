"""The energy scales: MeV <-> the numbers in [0, 1] that the tokens hold.

```
incoming   log(E_in / cutoff) / log(max_energy / cutoff)       0 at the cutoff                geometry/energy_proj.py
outgoing   log(cap / E) / log(cap / cutoff)                    0 at its cap, 1 at the cutoff  ``OutEnergyScale``

E_dep      layer scale    log(E / e_min) / log(max_energy / e_min)                            ``EdepLayerScale``
           margin scale   (z - z_lo) / (z_hi - z_lo),  z = logit(E / pole)     1 at its cap   ``MarginScale``
```

The per-layer deposits (``edep_ae``) take the layer scale. So does the E_dep token, unless ``edep_margin`` puts it on
the margin scale: for every incoming species, or for those in ``edep_margin_species``.

The cap is the most energy that an outgoing particle or a deposit can have: ``E_in`` plus a margin, the largest excess
over ``E_in`` in the training data, per species.

A log gives every decade of energy the same room. The logit does so at both ends, above zero and below the cap (down to
cap / ``edep_cap_odds`` from it): a contained shower deposits nearly all of ``E_in``, a narrow peak that becomes wide.

The small classes are the scales as formulas, each with ``fwd`` (onto the scale) and ``inv`` (back). ``EnergyScales``
holds one model's constants and picks the scale of each token.
"""

from functools import cached_property
from typing import NamedTuple

import torch
from torch import Tensor

from legofmt.compat import edep_margin_keys as edep_margin_of   # temporary: compat.py's old name
from legofmt.data.struct import _F, species_values, vocab_index
from legofmt.geometry.energy_proj import EnergyProjections
from legofmt.legacy.norm import (HAND_SET_EXCESS_LAYER_SCALE, HAND_SET_EXCESS_MARGIN_SCALE, denorm_out_energy_log,
                                 margin_logit_pole_at_cap, norm_out_energy_log)


class OutEnergyScale(NamedTuple):
    """The outgoing energy's scale, per particle, held in [0, 1].

    ```
    fwd   e = log(cap / E) / width,   width = log(cap / cutoff)
    inv   E = cap exp(-e width)
    ```
    """
    cap:   Tensor
    width: Tensor

    def fwd(self, E):
        cap, width = self
        return (torch.log(cap / E) / width.clamp(min=1e-6)).clamp(0.0, 1.0)   # width 0: E_in at the cutoff

    def inv(self, e):
        cap, width = self
        return cap * torch.exp(-e.clamp(0.0, 1.0) * width)


class EdepLayerScale(NamedTuple):
    """The log scale of the per-layer deposits, and of an E_dep token that is not on the margin scale; held in [0, 1].

    ```
    fwd   u = log(E / e_min) / width,   width = log(max_energy / e_min)    0 below e_min, 1 from max_energy on
    inv   E = e_min exp(u width)                                            0 where u <= 0
    ```
    """
    e_min: float
    width: float

    def fwd(self, E):
        e_min, width = self
        return (torch.log((E / e_min).clamp(min=1.0)) / width).clamp(max=1.0)

    def inv(self, u):
        e_min, width = self
        return torch.where(u <= 0, 0.0, e_min * torch.exp(u.clamp(0.0, 1.0) * width))   # a NaN stays NaN


class MarginScale(NamedTuple):
    """E_dep's margin scale, per event, held in [0, 1].

    ```
    fwd   z = logit(E / pole),   u = (z - z_lo) / (z_hi - z_lo)      z_lo, z_hi: the logits of e_min and of the cap
    inv   E = pole sigmoid(z_lo + u (z_hi - z_lo))                   pole: just above the cap (legacy: at it)
    ```
    """
    pole: Tensor
    z_lo: Tensor
    z_hi: Tensor

    def fwd(self, E):
        pole, z_lo, z_hi = self
        z = torch.logit((E / pole).clamp(0.0, 1.0))
        return ((z - z_lo) / (z_hi - z_lo)).clamp(0.0, 1.0)

    def inv(self, u):
        pole, z_lo, z_hi = self
        return pole * torch.sigmoid(z_lo + u.clamp(0.0, 1.0) * (z_hi - z_lo))


class EnergyScales:
    """One model's energy scales: MeV to the token's scale (``norm_*``) and back (``denorm_*``).

    A wrapper around the scales that hold the formulas, ``EnergyProjections`` for the incoming energy and the small
    classes above for the others: it picks each token's scale and its constants.

    Args:
        conf:       the ``model_conf``: ``max_energy``; ``edep_log_min``, ``edep_margin`` with ``edep_margin_species``,
                    ``edep_excess_mev`` and ``edep_cap_odds``; ``out_margin`` with ``out_excess_mev``.
        cutoff_mev: the dataset's energy cutoff [MeV].
    """

    def __init__(self, conf: dict, cutoff_mev: float):
        # the incoming energy's scale, which also holds the cutoff and max_energy
        self.pen             = EnergyProjections(cutoff_mev=cutoff_mev, max_energy=conf.get("max_energy"))
        self.edep_log_min    = conf.get("edep_log_min")
        self.edep_margin, self.edep_margin_species = edep_margin_of(conf)
        self.edep_excess_mev = conf.get("edep_excess_mev")
        self.edep_cap_odds   = conf.get("edep_cap_odds")
        _check_margins(self.edep_margin, self.edep_margin_species, self.edep_excess_mev)
        self.out_margin        = conf.get("out_margin", False)
        self.out_excess_mev    = conf.get("out_excess_mev")
        self._out_margin_table = _pair_table(self.out_excess_mev) if self.out_margin else None

    def in_energy_mev(self, f: _F) -> Tensor:
        """Returns each event's incoming kinetic energy [MeV], (B,), from the tokens ``f`` on the model scale.

        A wrapper around ``EnergyProjections.in_energy_mev``: gives it the incoming token's direction and scalar.

        Used for converting an event's other energies, as their scales depend on this one (e.g. ``DataPrep.decode``).
        """
        return self.pen.in_energy_mev(f.in_mom, f.in_energy)

    # ---- the outgoing energy -----------------------------------------------------------------------------------------

    def norm_out_energy(self, e_out: Tensor, e_in: Tensor, pid_in: Tensor, pid_out: Tensor) -> Tensor:
        """Converts the outgoing energy from MeV to the model scale, computed in float64: the cap gives 0.

        Without ``out_margin`` (legacy): the log scale that the older datasets store, whose cap is ``e_in``.

        Used for letting the flow learn low energies as easily as high ones (e.g. ``PackedData._norm_out_energy``).

        Args:
            e_out:   the outgoing energy [MeV].
            e_in:    the incoming kinetic energy [MeV], broadcast against ``e_out``.
            pid_in:  the incoming PDG id, broadcast against ``e_out``.
            pid_out: the outgoing PDG id, in the shape of ``e_out``.

        Returns:
            The energy channel, in the shape and dtype of ``e_out``.
        """
        if not self.out_margin: return norm_out_energy_log(e_out, e_in, self.pen.cutoff)   # legacy
        return self._out_scale(e_in.double(), pid_in, pid_out).fwd(e_out.double()).to(e_out.dtype)

    def denorm_out_energy(self, e: Tensor, e_in: Tensor, pid_in: Tensor, pid_out: Tensor) -> Tensor:
        """Converts the outgoing energy from the model scale to MeV, computed in float64: ``norm_out_energy`` inverted.

        ``e`` is held in [0, 1]: 0 decodes to the cap, 1 to the cutoff. The other arguments are those of
        ``norm_out_energy``; the energy [MeV] has the shape and dtype of ``e``.

        Used for giving the generated particles their energies in MeV (``DataPrep.decode``, ``TestSetMetrics``).
        """
        if not self.out_margin: return denorm_out_energy_log(e, e_in, self.pen.cutoff)   # legacy
        return self._out_scale(e_in.double(), pid_in, pid_out).inv(e.double()).to(e.dtype)

    def out_margin_mev(self, pid_in: Tensor, pid_out: Tensor) -> Tensor:
        """Returns the margin [MeV], float64, of the outgoing energy's cap for each pair of PDG ids.

        It is ``out_excess_mev[pid_in][pid_out]``, and 0 where the two are one species. A pair that is missing there
        takes the widest margin of its incoming species; a missing incoming species takes the widest of the table.

        Used for allowing particles to leave with more kinetic energy than came in (``_out_scale``, ``EnergyEmbed``).
        """
        if not self.out_margin: return torch.zeros_like(pid_in * pid_out, dtype=torch.float64)   # legacy
        pid_in, pid_out = pid_in.long(), pid_out.long()
        species_in, species_out, margins = (t.to(pid_out.device) for t in self._out_margin_table)
        margin = margins[_index_or_last(species_in, pid_in), _index_or_last(species_out, pid_out)]
        return torch.where(pid_in == pid_out, 0.0, margin)

    def _out_scale(self, e_in: Tensor, pid_in: Tensor, pid_out: Tensor) -> OutEnergyScale:
        """Returns each outgoing particle's scale: ``cap = e_in + margin(pid_in, pid_out)``.

        Shared by ``norm_out_energy`` and ``denorm_out_energy``.
        """
        cap = e_in + self.out_margin_mev(pid_in, pid_out)
        return OutEnergyScale(cap, torch.log(cap / self.pen.cutoff))

    # ---- E_dep: the layer scale --------------------------------------------------------------------------------------

    def norm_edep_layer(self, edep: Tensor) -> Tensor:
        """Converts E_dep from MeV to the layer scale: a deposit below ``edep_log_min`` (zero too) gives 0.

        Used for letting the flow learn small deposits as easily as large ones (e.g. ``norm_edep_margin``).
        """
        if not self.edep_log_min: return edep / self.pen.max_energy   # legacy: a linear scale
        return self.layer_scale.fwd(edep)

    def denorm_edep_layer(self, u: Tensor) -> Tensor:
        """Converts E_dep from the layer scale to MeV: 0 where ``u <= 0``.

        Used for giving deposits in MeV to the user, the metrics and the autoencoder (e.g. ``denorm_edep_margin``).
        """
        if not self.edep_log_min: return u.clamp(min=0.0) * self.pen.max_energy   # legacy; overflow_delta's u < 0
        return self.layer_scale.inv(u)

    @cached_property
    def layer_scale(self) -> EdepLayerScale:
        """The scale from ``edep_log_min`` to ``max_energy``, its width in float32, as all models were trained.

        Shared by ``norm_edep_layer`` and ``denorm_edep_layer``. Cached, so that it is made only once.
        """
        e_min = self.edep_log_min
        width = torch.log(torch.tensor(self.pen.max_energy / e_min)).item()
        return EdepLayerScale(e_min, width)

    # ---- the E_dep token: on the margin scale, or on the layer scale -------------------------------------------------

    def norm_edep_margin(self, edep: Tensor, e_in: Tensor, pid: Tensor) -> Tensor:
        """Converts the E_dep token from MeV to its scale; ``edep_margin_mask`` picks the margin or the layer scale.

        On the margin scale, computed in float64, the cap gives 1 and zero gives 0.

        Used for putting a deposit on the scale that the flow's E_dep token has (e.g. ``DataPrep.norm_e``).

        Args:
            edep: the deposit [MeV].
            e_in: the incoming kinetic energy [MeV], same shape.
            pid:  the incoming PDG id, same shape.

        Returns:
            The token, in the shape and dtype of ``edep``.
        """
        if not self.edep_margin: return self.norm_edep_layer(edep)
        u = self._margin_scale(e_in.double(), pid).fwd(edep.double()).to(edep.dtype)
        return torch.where(self.edep_margin_mask(pid), u, self.norm_edep_layer(edep))

    def denorm_edep_margin(self, u: Tensor, e_in: Tensor, pid: Tensor) -> Tensor:
        """Converts the E_dep token from its scale to MeV; ``edep_margin_mask`` picks the margin or the layer scale.

        On the margin scale, computed in float64, ``u <= 0`` decodes to zero and ``u >= 1`` to the cap (legacy, without
        ``edep_cap_odds``: 1e-3 MeV below it). The other arguments are those of ``norm_edep_margin``; the deposit [MeV]
        has the shape and dtype of ``u``.

        Used for giving an event's deposit in MeV (e.g. ``DataPrep.decode``).
        """
        if not self.edep_margin: return self.denorm_edep_layer(u)
        edep = torch.where(u <= 0, 0.0, self._margin_scale(e_in.double(), pid).inv(u.double())).to(u.dtype)
        return torch.where(self.edep_margin_mask(pid), edep, self.denorm_edep_layer(u))

    def edep_margin_to_layer(self, u: Tensor, e_in: Tensor, pid: Tensor) -> Tensor:
        """Converts the E_dep token from its scale to the layer scale; the arguments are ``denorm_edep_margin``'s.

        Without ``edep_margin`` it is on that scale already and is returned as it is.

        Used for giving the evaluation package every model's deposit on the same scale (``GenerateOut._g4_groups``).
        """
        if not self.edep_margin: return u
        return self.norm_edep_layer(self.denorm_edep_margin(u.double(), e_in.double(), pid)).to(u.dtype)

    def clamp_edep(self, u: Tensor, e_in: Tensor, pid: Tensor) -> Tensor:
        """Caps the generated E_dep token ``u`` at the most energy its event can deposit, ``E_in + excess(species)``.

        Only a token on the layer scale is capped here; the margin scale ends at the cap by itself. The excess is the
        training data's largest ``edep - e_in`` per incoming species (``model_conf.edep_excess_mev``); an older
        checkpoint without that key takes the hand-set ``legacy.norm.HAND_SET_EXCESS_LAYER_SCALE``. A species without an
        excess stays uncapped. Out of place: optimising the material by gradient differentiates through it. The
        arguments are ``denorm_edep_margin``'s.

        Used for keeping events physically possible, as the flow may make a deposit too large (``finish_flow``).
        """
        table = self.edep_excess_mev or HAND_SET_EXCESS_LAYER_SCALE   # legacy: a checkpoint without the key
        excess, known = species_values(table, pid, e_in)
        cap     = self.norm_edep_layer(e_in + excess).to(u)
        has_cap = known & ~self.edep_margin_mask(pid)
        return torch.where(has_cap, torch.minimum(u, cap), u)

    def edep_margin_mask(self, pid: Tensor) -> Tensor:
        """Returns where the E_dep token is on the margin scale, by the incoming pdgid ``pid``.

        Nowhere without ``edep_margin``; else for every species, or for those in ``edep_margin_species``.

        Used for giving each incoming species the deposit scale that suits it (e.g. ``norm_edep_margin``).
        """
        if not self.edep_margin: return torch.zeros_like(pid, dtype=torch.bool)
        if self.edep_margin_species is None: return torch.ones_like(pid, dtype=torch.bool)
        return torch.isin(pid, pid.new_tensor(self.edep_margin_species))

    def _margin_scale(self, e_in: Tensor, pid: Tensor) -> MarginScale:
        """Returns each event's margin scale.

        ```
        cap  = e_in + margin(species)        _edep_margin_mev
        pole = cap (1 + 1 / odds)            odds = edep_cap_odds: the logit diverges cap / odds beyond the cap
        z_lo = logit(e_min / pole)           e_min = edep_log_min, 1e-6 MeV without one
        z_hi = logit(cap / pole)             = log(odds)
        ```

        Shared by ``norm_edep_margin`` and ``denorm_edep_margin``.
        """
        cap   = e_in + self._edep_margin_mev(pid, e_in)
        e_min = self.edep_log_min or 1e-6
        if not self.edep_cap_odds: return MarginScale(*margin_logit_pole_at_cap(cap, e_min))   # legacy
        pole = cap * (1 + 1 / self.edep_cap_odds)
        return MarginScale(pole, z_lo=torch.logit(e_min / pole), z_hi=torch.logit(cap / pole))

    def _edep_margin_mev(self, pid: Tensor, like: Tensor) -> Tensor:
        """Returns the margin [MeV] of each deposit's cap, by the incoming pdgid ``pid``, in ``like``'s dtype.

        A deposit can exceed the incoming kinetic energy, as when a positron annihilates. A species without a margin of
        its own gets the widest.

        Part of ``_margin_scale``.
        """
        table = self.edep_excess_mev or HAND_SET_EXCESS_MARGIN_SCALE   # legacy: a checkpoint without the key
        margin, known = species_values(table, pid, like)
        return torch.where(known, margin, max(table.values()))


# ---- plumbing --------------------------------------------------------------------------------------------------------

def _pair_table(excess: dict | None) -> tuple[Tensor, Tensor, Tensor]:
    """Turns ``out_excess_mev`` into a table to look up by species: ``(species_in, species_out, margins)``.

    ``species_in`` and ``species_out`` are the sorted PDG ids of the rows and of the columns of ``margins``.

    ```
    margins[i, j]    = excess[species_in[i]][species_out[j]]     the pair's margin [MeV]
                     = widest_of[species_in[i]]                  a pair that ``excess`` does not hold
    margins[i, -1]   = widest_of[species_in[i]]                  an outgoing species that it does not hold
    margins[-1]      = the widest of all                         an incoming species that it does not hold
    ```

    Part of ``EnergyScales.__init__``.

    Raises:
        ValueError: no table: ``model_conf.out_margin`` without ``model_conf.out_excess_mev``.
    """
    if excess is None:
        raise ValueError("model_conf.out_margin needs model_conf.out_excess_mev, the margins per pair of species "
                         "(meta.json's out_excess_max_mev): regenerate the dataset with scripts/gen_data.py")
    excess      = excess or {0: {0: 0.0}}   # empty: no particle of another species leaves, every margin is 0
    species_in  = sorted(excess)
    species_out = sorted({q for margins in excess.values() for q in margins})
    widest_of   = {p: max(excess[p].values()) for p in species_in}
    widest      = max(widest_of.values())
    margins     = []
    for p in species_in:
        of_pairs = [excess[p].get(q, widest_of[p]) for q in species_out]
        margins.append([*of_pairs, widest_of[p]])
    margins.append([widest] * (len(species_out) + 1))
    return torch.tensor(species_in), torch.tensor(species_out), torch.tensor(margins, dtype=torch.float64)


def _index_or_last(vocab: Tensor, pid: Tensor) -> Tensor:
    """Returns each pid's index into the sorted ``vocab``; for an unknown one ``len(vocab)``, the table's last entry.

    Part of ``EnergyScales.out_margin_mev``.
    """
    index, known = vocab_index(vocab, pid)
    return torch.where(known, index, len(vocab))


def _check_margins(margin, species, excess_mev) -> None:
    """Raises if a species on the margin scale has no margin.

    Part of ``EnergyScales.__init__``.

    Raises:
        ValueError: an ``edep_margin_species`` entry is missing from ``edep_excess_mev``.
    """
    if margin and excess_mev is not None:
        missing = set(species or ()) - set(excess_mev)
        if missing:
            raise ValueError(f"edep_margin_species {sorted(missing)} have no entry in model_conf.edep_excess_mev: "
                             "no such incoming species in the training data, so no cap")
