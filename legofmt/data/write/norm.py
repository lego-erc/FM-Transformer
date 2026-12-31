"""``DataPrep``: raw MeV particles -> the model's tokens, and the tokens back to named quantities.

A raw particle is ``[E_kin, p (3), x (3), pdgid]`` (MeV, mm). ``prep`` converts it to what a dataset file stores, every
energy in MeV. ``norm_e`` puts the energies on the model scale (``data/scales.py``) when the file is loaded, so a
dataset holds no parameter of a model (``max_energy``, the margins). ``decode`` turns tokens on the model scale back
into named quantities in MeV and mm (a ``GenerateOut`` call with ``physical=True``).

```
energy     [MeV]                 --norm_e-->  the scales of ``EnergyScales``
momentum   p / |p|
position   direction of x / edges             incoming: x moved on to where its straight line leaves the cuboid
           edges: a cube's are all 1 (legacy: cuboid_dim's three); a cuboid's are the three that Size holds, its axes
           first relabelled so that they run longest first (Size sorted too)
```

``edep_excess_max`` and ``out_excess_max`` measure the margins of the scales on a stored file (meta.json). Legacy:
``energy_kin: false`` and ``proj_ray: false`` (lines marked ``# legacy``).
"""

from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor

from legofmt.compat import dataset_already_normalised
from legofmt.data.scales import EnergyScales
from legofmt.data.struct import (EDEP_TOKEN, _F, _M, cond_scalars, layout_of, n_prefix, prefix_tokens, set_layout,
                                 size_is_cuboid)
from legofmt.geometry.geom_trafos import AngleZoom, longest_first, on_cuboid, permute_axes
from legofmt.geometry.product_manifold import build_manifold
from legofmt.geometry.raytracing_proj import CubeTrace


class DataPrep(EnergyScales):
    """Raw MeV particles -> the tokens on one model's ``EnergyScales`` (``prep``, ``norm_e``), and back (``decode``).

    Args:
        config: either model's full config (or a checkpoint that holds one under ``config``), or the flat dict of
            ``scripts/gen_data.py``. A multiplicity model's names no ``manifold``: ``prep`` needs one, ``norm_e`` does
            not.
    """

    def __init__(self, config: dict):
        conf = _prep_conf(config)
        super().__init__(conf, conf.get("cutoff_mev"))
        self.manifold   = build_manifold(conf["manifold"]) if conf.get("manifold") else None
        self.cube_trace = CubeTrace(conf.get("cuboid_dim"))
        self.proj_ray   = conf.get("proj_ray")   # whether to trace the incoming position; GenerateOut's is the trace
        self.energy_kin = conf.get("energy_kin", True)
        self.cond_spec, self.cond_dims = layout_of(conf)
        set_layout(self.cond_spec, self.cond_dims)   # cond_dims None: the first batch decides (fit_size_to_layout)

    def __call__(self, batch: tuple) -> tuple:
        return self.prep(batch)

    # ---- raw particles -> stored tokens ------------------------------------------------------------------------------

    @torch.no_grad()
    def prep(self, batch: tuple) -> tuple:
        """Converts a raw batch to the padded tokens that ``pack`` takes, every energy in MeV.

        Used for turning Geant4's events into a dataset that the models can train on (e.g. ``scripts/gen_data.py``).

        Args:
            batch: ``(particles, m, am, per_event)`` as ``GetLEGOData`` returns it: (B, 1 + n_out, 8) raw particles,
                the incoming one first, their masks, and the per-event scalars.

        Returns:
            ``(f, m, am)``, with the per-layer E_dep [MeV] as a 4th tensor when ``per_event`` carries it.
        """
        particles, m, am, per_event = batch
        e_kin, mom_pos, pid = particles.split((1, 6, 1), dim=-1)
        per_event = self.fit_size_to_layout(per_event)
        size      = None
        if size_is_cuboid():   # one frame for every orientation of a shape; GenerateOut relabels its input the same way
            order     = longest_first(per_event["Size"])
            size      = permute_axes(per_event["Size"], order)
            mom_pos   = permute_axes(mom_pos, order)
            per_event = {**per_event, "Size": size}
        if not self.energy_kin: e_kin = None   # legacy: the energy is |p|
        tokens = torch.cat((self.particle_tokens(mom_pos, e_kin, size), pid), dim=-1)
        return self.add_prefix((tokens, m, am, per_event))

    def fit_size_to_layout(self, per_event: dict) -> dict:
        """Returns ``per_event`` with its ``Size`` as the layout holds it: (B,) a cube's edge, (B, 3) a cuboid's edges.

        ``Size`` may come as (B,) or (B, 3); three edges equal in every event are a cube. With ``cond_dims`` None, as
        in ``scripts/gen_data.py``, the first batch decides the layout; ``self.cond_dims`` then holds the decision,
        which the script writes to meta.json.

        Used for letting callers give a size without knowing how the tokens hold it (``prep``, ``GenerateOut``).

        Raises:
            ValueError: differing edges for a cube layout.
        """
        if "Size" not in cond_scalars():
            return per_event
        size      = torch.as_tensor(per_event["Size"])
        edges     = size.unsqueeze(-1).flatten(1)   # (B, 1) or (B, 3)
        all_cubes = bool((edges == edges[:, :1]).all())
        if self.cond_dims is None:   # the data decide
            self.cond_dims = {} if all_cubes else {"Size": 3}
            set_layout(self.cond_spec, self.cond_dims)
        if size_is_cuboid():
            return {**per_event, "Size": edges.expand(-1, 3)}
        if all_cubes:
            return {**per_event, "Size": edges[:, 0]}
        raise ValueError("Size holds a cube's edge in this layout (cond_dims has no Size: 3), got cuboid edges that "
                         "differ")

    @torch.no_grad()
    def particle_tokens(self, mom_pos: Tensor, e_kin: Tensor | None = None, size: Tensor | None = None) -> Tensor:
        """Converts momenta [MeV] and positions [mm] to (energy [MeV], momentum direction, position direction).

        The incoming particle's position is first moved on to where its straight line leaves the cuboid. A position
        direction is that of x / edges (module docstring).

        Used for putting Geant4's particles into the form that the flow generates (``prep``).

        Args:
            mom_pos: (B, 1 + n_out, 6), momentum and position per particle, the incoming one first; NaN is padding.
            e_kin:   (B, 1 + n_out, 1), Geant4's recorded kinetic energy [MeV]; None (legacy): ``|p|`` is the energy.
            size:    (B, 3), each event's own cuboid edges (a three-edge ``Size``); None: a cube (legacy: the cuboid
                ``cuboid_dim``).

        Returns:
            (B, 1 + n_out, 7), on the manifold, with the energies in MeV.
        """
        energy, mom, pos = _with_finite_padding(mom_pos, e_kin)
        mom_dir = F.normalize(mom, dim=-1)
        cuboid  = self.cube_trace if size is None else CubeTrace(size)
        pos     = self._trace_incoming(mom_dir, pos, cuboid)
        scaled  = pos / cuboid.cuboid_dim.to(pos).unsqueeze(-2)   # by the edge ratios, the longest 1
        if size is not None:   # the padding stays (1, 1, 1): a packed dataset stores one padding token for all events
            is_padding = mom_pos[..., 3:].isnan()
            scaled     = torch.where(is_padding, pos, scaled)
        pos_dir = F.normalize(scaled, dim=-1)
        return self.manifold.projx(torch.cat((energy, mom_dir, pos_dir), dim=-1))

    @torch.no_grad()
    def add_prefix(self, batch: tuple) -> tuple:
        """Prepends the prefix tokens: the conditioning tokens and the event's E_dep, in the layout of ``struct.py``.

        ``m`` is 1 on E_dep, the one prefix token that the flow generates, and 0 on the others; ``am`` is True on all of
        them. A NaN that is left (the pdgid of a padding token) becomes 0.

        Used for training the flow to generate the deposit, given the material and size (``prep``).

        Args:
            batch: ``(tokens, m, am, per_event)``: (B, 1 + n_out, 8) particle tokens, their masks, and the per-event
                values by name (``E_dep``, the ``cond_scalars``, (B,) or (B, cond_dim), optionally ``E_dep_layers``).

        Returns:
            ``(f, m, am)`` with ``f`` (B, n_prefix + 1 + n_out, 8); the (B, n_layers) ``E_dep_layers`` [MeV] as a 4th
            tensor when ``per_event`` carries it.
        """
        tokens, m, am, per_event = batch
        scalars = torch.column_stack([per_event[n] for n in cond_scalars()]).to(tokens)
        prefix  = prefix_tokens(scalars, per_event["E_dep"].flatten().to(tokens))
        f  = torch.cat((prefix, tokens), dim=1).nan_to_num()
        m  = F.pad(m, (n_prefix(), 0))
        m[:, EDEP_TOKEN] = 1
        am = F.pad(am, (n_prefix(), 0), value=True)
        return (f, m, am, per_event["E_dep_layers"]) if "E_dep_layers" in per_event else (f, m, am)

    # ---- stored tokens -> the model scale ----------------------------------------------------------------------------

    @torch.no_grad()
    def norm_e(self, batch: tuple, inplace: bool = False, out_energy_mev: bool = True,
               pid_in: Tensor | None = None, out_mev: bool | None = None) -> tuple:
        """Converts every energy from MeV to its model scale (``data/scales.py``); the padding keeps its values.

        A legacy dataset (``out_energy_mev`` false) that already stores the incoming energy and E_dep on the model scale
        is returned as it is (``compat.dataset_already_normalised``).

        Used for training models with different energy scales on the same dataset (e.g. ``PackedData.norm_e``).

        Args:
            batch:   ``(f, m, am[, edep_layers])``; the masks are passed on unread.
            inplace: write into ``f`` instead of a copy (for a freshly loaded file: the copy doubles the peak RAM of
                the load).
            out_energy_mev: the outgoing energy is in MeV, as ``prep`` writes it. False (legacy): an older file, which
                stores it on the legacy log scale; it stays as it is.
            pid_in:  (B,) the incoming pdgids, e.g. a packed file's int32 ones, which keep apart two nuclei that the
                batch's float32 channel 7 merges (d and t); None: the batch's own channel 7.

        Returns:
            ``(f, m, am[, edep_layers])`` on the model scale.

        Raises:
            ValueError: ``out_margin`` on an older dataset (``out_energy_mev`` false).
        """
        if out_mev is not None: out_energy_mev = out_mev   # temporary: its old name
        f, m, am, *rest = batch   # rest: [edep_layers], or nothing
        if not out_energy_mev:   # legacy: an older file
            if self.out_margin:
                raise ValueError("model_conf.out_margin needs the outgoing energy in MeV, but this dataset stores it "
                                 "on the legacy log scale, clamped at E_in: regenerate it with scripts/gen_data.py")
            if dataset_already_normalised(f, self.pen.max_energy):
                return batch
        f      = f if inplace else f.clone()
        tokens = _F(f)
        pid_in = tokens.in_pid if pid_in is None else pid_in
        e_in   = tokens.in_energy.clone()   # [MeV], (B, 1): the other two scales depend on it
        tokens.in_energy.copy_(self.pen.to_scalar_e(tokens.in_energy))
        tokens.edep.copy_(self.norm_edep_margin(tokens.edep, e_in.squeeze(-1), pid_in))
        if out_energy_mev:
            e_out      = self.norm_out_energy(tokens.out_energy, e_in, pid_in.unsqueeze(-1), tokens.out_pid)
            is_padding = tokens.out_pid == 0
            tokens.out_energy.copy_(torch.where(is_padding, tokens.out_energy, e_out))
        return (f, m, am, *(self.norm_edep_layer(edep_layers) for edep_layers in rest))

    # ---- the model scale -> named quantities in MeV and mm -----------------------------------------------------------

    def decode(self, f: Tensor, am: Tensor, pid_in: Tensor, pid: Tensor) -> dict[str, Tensor]:
        """Converts tokens on the model scale back to named quantities in MeV and mm.

        ```
        E_in        in_energy_mev(f)                                                       MeV
        E_dep       denorm_edep_margin(edep, E_in, pdgid_in)                               MeV
        E_kin       denorm_out_energy(e, E_in, pdgid_in, pdgid)                            MeV
        direction   the momentum's direction, as stored
        position    u / |u|_inf * Size / 2,   u the stored direction of x / edges          mm, the volume centred at 0
        ```

        Each conditioning value comes back by its name, as the tokens hold it. ``mask`` is True on a real outgoing
        particle; on the other slots the values are NaN and ``pdgid`` is 0. A real particle whose values came out NaN
        keeps its mask. The graph is kept: optimising the material by gradient differentiates through it.

        Used for reading generated events without knowing the model's scales (``GenerateOut._to_physical``).

        Args:
            f:      (B, L, 8), the tokens on the model scale.
            am:     (B, L), True on the real tokens.
            pid_in: (B,), the incoming PDG id.
            pid:    (B, N), the outgoing PDG ids, int64: exact for a nucleus too, so the tokens' species channel is not
                read.

        Raises:
            ValueError: ``Size`` is not a conditioning value, or a legacy ``cuboid_dim`` cuboid has one Size value:
                the exit point has no scale in mm.
        """
        if "Size" not in cond_scalars():
            raise ValueError("decode needs Size among the cond_scalars: the exit point in mm is u / |u|_inf * Size / 2")
        if not size_is_cuboid() and (self.cube_trace.cuboid_dim != 1).any():   # legacy
            raise ValueError("decode: a model_conf.cuboid_dim cuboid with one Size value has no fixed edge in mm")
        s     = _F(f)
        e_in  = self.in_energy_mev(s)
        e_out = self.denorm_out_energy(s.out_energy, e_in.unsqueeze(1), pid_in.unsqueeze(1), pid)
        half  = s.cond("Size").reshape(len(f), 1, 3 if size_is_cuboid() else 1) / 2   # a cube's half edge, or three
        x_out = on_cuboid(s.out_pos, half)
        mask  = _M(am).out_p & (pid != 0)
        real  = mask.unsqueeze(-1)
        return {"E_dep":     self.denorm_edep_margin(s.edep, e_in, pid_in),
                "E_in":      e_in,
                "pdgid_in":  pid_in,
                **{n: s.cond(n) for n in cond_scalars()},
                "mask":      mask,
                "pdgid":     torch.where(mask, pid, 0),
                "E_kin":     torch.where(mask, e_out, torch.nan),
                "direction": torch.where(real, s.out_mom, torch.nan),
                "position":  torch.where(real, x_out, torch.nan)}

    # ---- the margins of a stored file --------------------------------------------------------------------------------

    @staticmethod
    def out_excess_max(f: Tensor) -> dict[int, dict[int, float]]:
        """Returns, per pair of incoming and outgoing pdgid, the largest ``e_out - e_in`` [MeV] (>= 0) in a stored file.

        ``f`` is a stored file's features, every energy in MeV (before ``norm_e``). The padding (pdgid 0) and the pairs
        of one species, whose margin is 0, do not count. The result is meta.json's ``out_excess_max_mev``, which
        becomes ``model_conf.out_excess_mev``.

        Used for setting the most energy that a generated particle can have (``scripts/gen_data.py``).
        """
        s       = _F(f)
        pid_in  = s.in_pid.unsqueeze(-1).expand_as(s.out_pid)
        counted = (s.out_pid != 0) & (s.out_pid != pid_in)
        excess  = (s.out_energy.double() - s.in_energy.double())[counted]
        pair    = torch.stack((pid_in[counted], s.out_pid[counted]), dim=-1).long()
        pairs, pair_no = pair.unique(dim=0, return_inverse=True)
        largest = _largest_of_each(excess, pair_no, len(pairs))
        table: dict[int, dict[int, float]] = {}
        for (species_in, species_out), margin in zip(pairs.tolist(), largest):
            table.setdefault(species_in, {})[species_out] = margin
        return table

    @staticmethod
    def edep_excess_max(f: Tensor) -> dict[int, float]:
        """Returns, per incoming pdgid, the largest ``edep - e_in`` [MeV] (>= 0) in a stored file.

        ``f`` is a stored file's features, with the incoming energy and E_dep in MeV (before ``norm_e``). The result is
        meta.json's ``edep_excess_max_mev``, which becomes ``model_conf.edep_excess_mev``.

        Used for setting the most energy that a generated event can deposit (e.g. ``scripts/gen_data.py``).
        """
        s      = _F(f)
        excess = s.edep.double() - s.in_energy.squeeze(-1).double()
        species, species_no = s.in_pid.unique(return_inverse=True)
        largest = _largest_of_each(excess, species_no, len(species))
        return dict(zip(species.long().tolist(), largest))

    # ---- plumbing ----------------------------------------------------------------------------------------------------

    def _trace_incoming(self, mom_dir: Tensor, pos: Tensor, cuboid: CubeTrace) -> Tensor:
        """Returns ``pos`` with the incoming particle's position moved on to where its line leaves the ``cuboid``.

        ``proj_ray: false`` (legacy) leaves it as it is.

        Part of ``particle_tokens``.
        """
        if not self.proj_ray: return pos   # legacy
        incoming     = torch.cat((mom_dir[:, 0], pos[:, 0]), dim=-1)
        _, line_exit = cuboid(incoming).split(3, dim=-1)
        return pos.select_scatter(line_exit, dim=1, index=0)


# ---- plumbing --------------------------------------------------------------------------------------------------------

def _prep_conf(config: dict) -> dict:
    """Returns the flat dict that ``DataPrep`` reads: a ``model_conf`` or ``mm_conf`` with its dataset's ``cutoff_mev``.

    A checkpoint is read through its ``config``. In a full config the ray trace is on unless ``proj_ray`` says
    otherwise, and the layout is the model's: without ``cond_dims`` every name has one value. A flat dict is returned
    as it is; without ``cond_dims`` its first batch decides (``DataPrep.fit_size_to_layout``).

    Part of ``DataPrep.__init__``.
    """
    config = config.get("config", config)
    conf   = config.get("model_conf") or config.get("mm_conf")
    if conf is None:
        return config
    return {
        "proj_ray": True,
        **conf,
        "cond_dims": conf.get("cond_dims") or {},
        "cutoff_mev": config["dl_conf"]["lds_args"].get("cutoff_mev"),
    }


def _with_finite_padding(mom_pos: Tensor, e_kin: Tensor | None) -> tuple[Tensor, Tensor, Tensor]:
    """Returns ``(e, p, x)`` [MeV, mm] with the NaN padding set to 1, so that it stays finite through the formulas.

    ``e`` is ``e_kin``, or ``|p|`` without it (``energy_kin: false``, legacy: a hadron's ``|p|`` exceeds its kinetic
    energy and saturates the scale).

    Part of ``DataPrep.particle_tokens``.
    """
    p, x = mom_pos.nan_to_num(1).split(3, dim=-1)
    if e_kin is None: return p.norm(dim=-1, keepdim=True), p, x   # legacy
    return e_kin.nan_to_num(1), p, x


def _largest_of_each(excess: Tensor, group: Tensor, n: int) -> list[float]:
    """Returns the largest ``excess`` in each of ``n`` groups, at least 0 (the zeros it starts from).

    Shared by ``DataPrep.out_excess_max`` and ``DataPrep.edep_excess_max``.
    """
    return excess.new_zeros(n).scatter_reduce(0, group, excess, "amax").tolist()


# ---- temporary: old names that files still use until they change too -------------------------------------------------

DataPrep.ppa   = property(lambda self: self.cube_trace)
DataPrep.sized = DataPrep.fit_size_to_layout


class LnOutEnergy(NamedTuple):
    """The outgoing energy channel ``e`` against ``ln(E / cutoff)``, in the field's own tensors.

    ```
    fwd   e              = 1 - ln(E / cutoff) / ln(cap / cutoff)
    inv   ln(E / cutoff) = (1 - e) ln(cap / cutoff)
          cap / cutoff   = exp(e_in log_range) + margin            e_in: the incoming scalar; margin in cutoffs
    ```

    ``MarginLog`` turned round (``e = 1 - u``) and in log form: ``inv`` is
    ``ln(DataPrep.denorm_out_energy(e) / cutoff)``. It is not held to [0, 1] and keeps the dtype of ``e``, because the
    field reads flow states between base and data, which leave [0, 1].
    """
    e_in:      Tensor
    log_range: Tensor
    margin:    Tensor

    def fwd(self, ln_e):
        e_in, log_range, margin = self
        return 1 - ln_e / torch.log(torch.exp(e_in * log_range) + margin)

    def inv(self, e):
        e_in, log_range, margin = self
        return (1 - e) * torch.log(torch.exp(e_in * log_range) + margin)


class EnergyZoom(NamedTuple):
    """The zoom of the outgoing energy ``u`` at its E_in end, ``u = 0`` (``model_conf.energy_zoom``).

    ```
    fwd   u' = zoom(pi u) / pi            zoom: ``AngleZoom``'s local zoom ``fn`` with theta_s = pi u_s and m = mag
    inv   u  = zoom^-1(pi u') / pi
    ```
    """
    u_s: float
    mag: float
    fn:  str = "atan"

    def fwd(self, u):
        u_s, mag, fn = self
        return AngleZoom(torch.pi * u_s, 0.0, mag, fn).fwd(torch.pi * u) / torch.pi

    def inv(self, u):
        u_s, mag, fn = self
        return AngleZoom(torch.pi * u_s, 0.0, mag, fn).inv(torch.pi * u) / torch.pi
