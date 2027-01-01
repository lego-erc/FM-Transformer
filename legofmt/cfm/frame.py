"""The frame the flow works in: every event in one orientation, its outgoing angles and energies zoomed.

```
canonical   the event's incoming position on the +x face (``canon_sym``, geometry/symmetry_projections.py), with a
            random symmetry g of that face on top (``sym_aug``)
zoom        theta' = zoom(theta)          an outgoing momentum's polar angle about the incoming direction (``dir_zoom``)
            u'     = zoom(pi u) / pi      an outgoing energy, magnified at its cap, u = 0 (``energy_zoom``)

enter       canonical, then zoom          training zooms its targets; in generation the flow generates them zoomed
leave       the zoom undone, then the canonical frame
```

Only forward events change: an event that generates its incoming particle (legacy, ``mask_conf.p_forward < 1``) stays
as it is.
"""

from typing import NamedTuple

import torch
from torch import Tensor, nn

from legofmt.data.struct import DataStruct, _F, n_prefix, outgoing_mask, replace_channels, size_is_cuboid, vocab_index
from legofmt.geometry.symmetry_projections import canon_symmetry, canonicalize, canonicalize_size
from legofmt.geometry.zoom import EnergyZoom, build_zoom, zoom_polar
from legofmt.rng import SYM_FLOW


class FrameChanges(NamedTuple):
    """Holds each event's matrix into the canonical frame and which of its tokens get zoomed; ``leave`` undoes both."""
    canon_matrix:  Tensor | None   # (B, 3, 3), ``Q`` of geometry/symmetry_projections.py; None without canon_sym
    is_forward:    Tensor          # (B, 1) bool, the forward events
    energy_zoomed: Tensor          # (B, L) bool, their outgoing particles
    angle_zoomed:  Tensor          # (B, L) bool, the same; none in events of over ``dir_zoom_nucleons_max`` nucleons


class Frame(nn.Module):
    """Takes a batch into the flow's frame (``enter``), and generated tokens back out of it (``leave``).

    Args:
        rc:          the flow's resolved config.
        species_idx: maps a batch's pdgids to species indices (``Flow.species_idx``).
    """

    def __init__(self, rc, species_idx) -> None:
        super().__init__()
        self.sym = canon_symmetry(size_is_cuboid()) if rc.canon_sym else None
        self.angle_zoom = self.energy_zoom = None
        if rc.dir_zoom:
            self.angle_zoom = build_zoom(rc.dir_zoom, rc.dir_zoom_mix, rc.dir_zoom_mag, rc.zoom_fn)
        if rc.energy_zoom:
            self.energy_zoom = EnergyZoom(build_zoom(torch.pi * rc.energy_zoom, mag=rc.energy_zoom_mag, fn=rc.zoom_fn))
        self.species_idx  = species_idx
        self.max_nucleons = rc.dir_zoom_nucleons_max
        neutron_proton = rc.pdgids_template.new_tensor([2112, 2212])
        entry, known   = vocab_index(rc.pdgids_template, neutron_proton)
        self.register_buffer("nucleons", entry[known] + 1, persistent=False)   # their species indices

    def enter(self, ds: DataStruct, zoom: bool = False, aug: bool = False, rng=None) -> tuple[DataStruct, FrameChanges]:
        """Returns the batch in the flow's frame, and the ``FrameChanges`` that ``leave`` undoes.

        Used for a flow that need not learn the same event in every orientation (e.g. ``TrainStep._paths``,
        ``Solvers``).

        Args:
            ds:   the batch.
            zoom: zoom the outgoing angles and energies too: the targets in training. In generation they are not there
                yet: the flow generates them zoomed, and ``leave`` undoes the zooms all the same.
            aug:  sample the symmetry ``g`` (``sym_aug``).
            rng:  keys ``g`` on the event (``legofmt.rng.EventRNG``), or None.
        """
        changes = self._changes(ds, aug, rng)
        x       = self._canonicalize(ds.f.full, changes)
        if zoom:
            x = self._zoom(x, changes)
        return ds.replace(f=x), changes

    def leave(self, x: Tensor, changes: FrameChanges) -> Tensor:
        """Takes the tokens ``x`` (B, L, 7 or 8) back out of the frame: undoes the zooms, then the canonical frame.

        Used for returning events in the caller's frame, not the flow's (``Solvers._output_events``, ``batch_metrics``).
        """
        return self._canonicalize(self._zoom(x, changes, inverse=True), changes, inverse=True)

    def zoomed(self, ds: DataStruct) -> DataStruct:
        """Returns the batch with its outgoing angles and energies zoomed, in its own orientation.

        Used for fitting the prior to the zoomed angles and energies that the flow learns (e.g. ``pretrain_base``).
        """
        return ds.replace(f=self._zoom(ds.f.full, self._changes(ds)))

    # ---- the canonical frame and the zoom, each with its inverse -----------------------------------------------------

    def _canonicalize(self, x: Tensor, changes: FrameChanges, inverse: bool = False) -> Tensor:
        """Takes the particles' momentum and position directions into the canonical frame, or back.

        A cuboid's edges ``Size`` are swapped like its axes (``CuboidSymmetry``).

        Shared by ``enter`` and ``leave``.
        """
        if changes.canon_matrix is None:
            return x
        directions  = torch.stack((_F(x).mom, _F(x).pos), dim=-2)
        mom, pos    = canonicalize(directions, changes.canon_matrix, inverse).unbind(-2)
        is_particle = torch.arange(x.shape[-2], device=x.device) >= n_prefix()
        x           = replace_channels(x, is_particle & changes.is_forward, mom=mom, pos=pos)
        if self.sym.cuboid:
            size = _F(x).cond("Size")   # a view of x, which replace_channels has just made
            size.copy_(torch.where(changes.is_forward, canonicalize_size(size, changes.canon_matrix, inverse), size))
        return x

    def _zoom(self, x: Tensor, changes: FrameChanges, inverse: bool = False) -> Tensor:
        """Zooms the outgoing momenta's polar angles about the incoming direction and the outgoing energies, or back.

        Shared by ``enter``, ``leave`` and ``zoomed``.
        """
        if self.angle_zoom is not None:
            zoom = self.angle_zoom.inv if inverse else self.angle_zoom.fwd
            mom  = zoom_polar(_F(x).mom, _F(x).in_mom.unsqueeze(-2), zoom)
            x    = replace_channels(x, changes.angle_zoomed, mom=mom)
        if self.energy_zoom is not None:
            zoom = self.energy_zoom.inv if inverse else self.energy_zoom.fwd
            x    = replace_channels(x, changes.energy_zoomed, energy=zoom(_F(x).energy))
        return x

    # ---- plumbing ----------------------------------------------------------------------------------------------------

    def _changes(self, ds: DataStruct, aug: bool = False, rng=None) -> FrameChanges:
        """Returns each event's ``FrameChanges``; ``aug`` and ``rng`` as in ``enter``.

        Shared by ``enter`` and ``zoomed``.
        """
        canon_matrix = None
        if self.sym is not None:
            pos          = ds.f.in_pos
            canon_matrix = self.sym.sample(pos, rng, SYM_FLOW) if aug else self.sym(pos)
        is_forward    = ds.m.is_forward.unsqueeze(1)
        energy_zoomed = ds.am.full & outgoing_mask(ds.f.full) & is_forward
        angle_zoomed  = energy_zoomed
        if self.max_nucleons is not None:
            species      = self.species_idx(ds.f.pdgids[..., 0])
            nucleons     = self.nucleons.to(species.device)   # the base head is fitted before the model is moved
            is_nucleon   = energy_zoomed & torch.isin(species, nucleons)
            few_nucleons = is_nucleon.sum(-1, keepdim=True) <= self.max_nucleons
            angle_zoomed = energy_zoomed & few_nucleons
        return FrameChanges(canon_matrix, is_forward, energy_zoomed, angle_zoomed)
