"""``DataPrep``: raw MeV particles -> the model's tokens, and the energies to and from their scales.

A raw particle is ``[E_kin, p (3), x (3), pdgid]`` (MeV, mm). ``prep`` converts it to what a dataset file stores, every
energy in MeV. ``norm_e`` puts the energies on the model scale when the file is loaded, so a dataset holds no
parameter of a model (``max_energy``, the margins). ``decode`` turns tokens on the model scale back into named
quantities in MeV and mm (``GenerateOut(..., physical=True)``).

```
energy     incoming   e_in [MeV]   --norm_e-->  log(e_in / cutoff) / log(max_energy / cutoff)
           outgoing   e_out [MeV]  --norm_e-->  e = 1 - u of the margin scale's log form    lo = cutoff
momentum              p / |p|
position              direction of x / d                      incoming: x ray-traced onto the cube first
                      d: the event's own edges when Size holds a cuboid's three, else cuboid_dim's (legacy), a cube's;
                      a cuboid's axes first relabelled so that its edges run longest first (Size sorted too)

E_dep      layer scale    u = log(edep / e_min) / log(max_energy / e_min)        e_min = edep_log_min
           margin scale   u of the margin scale's logit form                     lo = e_min

margin     log form     u = log(x / lo) / log(cap / lo)                                    cap  = e_in + margin
           logit form   z = logit(x / pole) = log(x) - log(pole - x),   u = (z - z_lo) / (z_hi - z_lo)
                        pole = cap (1 + 1 / odds),   z_lo = logit(lo / pole),   z_hi = logit(cap / pole) = log(odds)
```

Every channel but the directions lies in [0, 1]. The margin scale runs from ``lo`` to a cap above ``e_in``. Its log
form spreads log x evenly over [0, 1]; its logit form, the log-odds of a fraction of a pole ``cap / odds`` beyond the
cap (``model_conf.edep_cap_odds``), keeps a log scale for a small value and resolves the missing energy ``cap - x``
near the cap down to about ``cap / odds``, at the price of ``log(odds)`` more range (``z_hi - z_lo`` against
``-z_lo``).

- The outgoing energy (``model_conf.out_margin``) takes the log form: ``margin(pid_in, pid_out)`` is the training
  data's largest ``e_out - e_in`` per pair of species (``model_conf.out_excess_mev``), 0 for a pair of one species,
  so a decay or capture product keeps an energy above ``e_in``, and a pair of one species gets the legacy log scale
  exactly. Turned round, ``e = 1 - u``, it keeps the legacy scale's ends: 0 at the cap, 1 at the cutoff. (The logit
  form here coarsened most outgoing tokens 2.4-4x and doubled problem 2's MMD^2 against the log form, 25.11.)
- The E_dep token (``model_conf.edep_margin``) takes the logit form: ``margin(species)`` is the training data's
  largest ``edep - e_in`` per incoming species (``model_conf.edep_excess_mev``). A contained shower's narrow peak
  below ``e_in`` becomes wide.
  The per-layer deposits, and the token of an incoming species not in ``model_conf.edep_margin_species``, take the
  layer scale.

The classes below are the scales as formulas, each with ``fwd`` (onto the scale) and ``inv`` (back): ``LayerScale``,
the margin scale's two forms ``MarginLog`` and ``MarginLogit``, ``LnOutEnergy`` (the outgoing energy as the field reads
it) and ``EnergyZoom``. ``DataPrep`` picks one per token and applies it.

Legacy (:mod:`legofmt.legacy.norm`): the linear E_dep scale, the hand-set margins, the logit's pole at the cap (no
``edep_cap_odds``), and the log scale of the outgoing energy, which a model without ``out_margin`` takes and every
dataset from before stores; ``energy_kin: false`` and ``proj_ray: false`` (lines marked ``# legacy`` here).
"""

from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor

from legofmt.compat import dataset_already_normalised, edep_margin_keys
from legofmt.data.struct import (_F, _M, cond_dim, cond_positions, cond_scalars, n_prefix, set_layout,
                                 species_values, vocab_index)
from legofmt.geometry.energy_proj import EnergyProjections
from legofmt.geometry.geom_trafos import AngleZoom, permute_axes
from legofmt.geometry.raytracing_proj import CubeTrace
from legofmt.legacy.norm import (HAND_SET_EXCESS_MEV, HAND_SET_MARGIN_MEV, denorm_edep_linear, denorm_out_energy_log,
                                 margin_logit_pole_at_cap, norm_edep_linear, norm_out_energy_log)
from legofmt.config import build_manifold


class LayerScale(NamedTuple):
    """E_dep's layer scale, held in [0, 1].

    ```
    fwd   u    = log(edep / e_min) / width,   width = log(max_energy / e_min)    0 below e_min, 1 from max_energy on
    inv   edep = e_min exp(u width)                                               0 where u <= 0
    ```
    """
    e_min: float
    width: float

    def fwd(self, edep):
        e_min, width = self
        return (torch.log((edep / e_min).clamp(min=1.0)) / width).clamp(max=1.0)

    def inv(self, u):
        e_min, width = self
        return torch.where(u > 0, e_min * torch.exp(u.clamp(0.0, 1.0) * width), 0.0)


class MarginLog(NamedTuple):
    """The margin scale's log form, the outgoing energy's, per particle, held in [0, 1].

    ```
    fwd   u = log(x / cap) / -z_lo + 1                     0 at x = lo = cap exp(z_lo), 1 at cap
    inv   x = cap exp(z_lo (1 - u))
    ```
    """
    cap:  Tensor
    z_lo: Tensor

    def fwd(self, x):
        cap, z_lo = self
        return (torch.log(x / cap) / (-z_lo).clamp(min=1e-6) + 1).clamp(0.0, 1.0)   # e_in at the cutoff: width 0

    def inv(self, u):
        cap, z_lo = self
        return cap * torch.exp(z_lo * (1 - u.clamp(0.0, 1.0)))


class MarginLogit(NamedTuple):
    """The margin scale's logit form, the E_dep token's, per event, held in [0, 1].

    ```
    fwd   z = logit(x / pole),   u = (z - z_lo) / (z_hi - z_lo)      0 at z_lo, 1 at z_hi: the logits of lo and the cap
    inv   x = pole sigmoid(z_lo + u (z_hi - z_lo))
    ```
    """
    pole: Tensor
    z_lo: Tensor
    z_hi: Tensor

    def fwd(self, x):
        pole, z_lo, z_hi = self
        z = torch.logit((x / pole).clamp(0.0, 1.0))
        return ((z - z_lo) / (z_hi - z_lo)).clamp(0.0, 1.0)

    def inv(self, u):
        pole, z_lo, z_hi = self
        return pole * torch.sigmoid(z_lo + u.clamp(0.0, 1.0) * (z_hi - z_lo))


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


class DataPrep:
    """Raw MeV particles -> the model's tokens (``prep``, ``norm_e``), and E_dep to and from its scales.

    Args:
        config: a full config (or a checkpoint that holds one under ``config``), or the flat dict of
            ``scripts/gen_data.py`` and ``MultModel`` (``MultModel`` gives no manifold: it only calls ``norm_e``).
    """

    def __init__(self, config: dict):
        conf, cutoff_mev, self.proj_ray, self.manifold, self.cond_dims = _read_config(config)
        self.pen             = EnergyProjections(cutoff_mev=cutoff_mev, max_energy=conf.get("max_energy"))
        self.ppa             = CubeTrace(conf.get("cuboid_dim"))
        self.energy_kin      = conf.get("energy_kin", True)
        self.edep_log_min    = conf.get("edep_log_min")
        self.edep_margin, self.edep_margin_species = edep_margin_keys(conf)
        self.edep_excess_mev = conf.get("edep_excess_mev")
        self.edep_cap_odds   = conf.get("edep_cap_odds")
        _check_margins(self.edep_margin, self.edep_margin_species, self.edep_excess_mev)
        self.out_margin      = conf.get("out_margin", False)
        self.out_excess_mev  = conf.get("out_excess_mev")
        self._out_margins    = _pair_table(self.out_excess_mev) if self.out_margin else None
        self.cond_spec       = conf.get("cond_scalars", ("Density",))
        set_layout(self.cond_spec, self.cond_dims)   # process-global; cond_dims None: the first batch decides (sized)

    def __call__(self, batch: tuple) -> tuple:
        return self.prep(batch)

    # ---- raw particles -> stored tokens -------------------------------------------------------------------------

    @torch.no_grad()
    def prep(self, batch: tuple) -> tuple:
        """Converts a raw batch to the padded model layout, as a dataset file stores it.

        The values that depend on ``max_energy`` (the incoming energy, E_dep, the per-layer E_dep) stay in MeV;
        ``norm_e`` converts them at load time.

        Args:
            batch: ``(particles, m, am, per_event)`` as ``GetLEGOData`` returns it: (B, 1 + n_out, 8) raw particles,
                the incoming one first, their masks, and the per-event scalars.

        Returns:
            ``(f, m, am)``, with the per-layer E_dep [MeV] as a 4th tensor when ``per_event`` carries it.
        """
        particles, m, am, per_event = batch
        per_event = self.sized(per_event)
        e_kin, cc, pid = particles.tensor_split((1, 7), dim=-1)   # [E_kin, p (3), x (3), pdgid]
        e_kin = e_kin if self.energy_kin else None                 # None (legacy): the energy is |p|
        size = None
        if cond_dim("Size") == 3:
            # a cuboid: its axes relabelled so that its edges run longest first, one frame for every orientation of
            # one shape (GenerateOut relabels a caller's cuboid the same way and back)
            order     = per_event["Size"].argsort(dim=-1, descending=True, stable=True)
            size, cc  = permute_axes(per_event["Size"], order), permute_axes(cc, order)
            per_event = {**per_event, "Size": size}
        tokens = torch.cat((self.cc_trafo(cc, e_kin=e_kin, size=size), pid), dim=-1)
        return self.format_add((tokens, m, am, per_event))

    def sized(self, per_event: dict) -> dict:
        """Returns ``per_event`` with its ``Size`` as the layout holds it: (B,) a cube's edge, (B, 3) a cuboid's edges.

        ``Size`` may come as (B,) or (B, 3); three edges equal in every event are a cube. With ``cond_dims`` None (a
        generator's config) the first batch decides the layout, and ``self.cond_dims`` says how for meta.json.

        Raises:
            ValueError: differing edges for a cube layout.
        """
        if "Size" not in cond_scalars():
            return per_event
        size = torch.as_tensor(per_event["Size"])
        size = size.reshape(len(size), -1)   # (B, 1) or (B, 3)
        cube = bool((size == size[:, :1]).all())
        if self.cond_dims is None:   # the data decide
            self.cond_dims = {} if cube else {"Size": 3}
            set_layout(self.cond_spec, self.cond_dims)
        if not (cube or cond_dim("Size") == 3):
            raise ValueError("Size holds a cube's edge in this layout (cond_dims has no Size: 3), got cuboid edges "
                             "that differ")
        return {**per_event, "Size": size.expand(-1, 3) if cond_dim("Size") == 3 else size[:, 0]}

    @torch.no_grad()
    def cc_trafo(self, cc: Tensor, e_kin: Tensor | None = None, size: Tensor | None = None) -> Tensor:
        """Converts momenta [MeV] and positions [mm] to (energy, unit momentum direction, unit position direction).

        ```
        energy     [MeV], as it is                              norm_e puts it on the model scale at load time
        momentum   p / |p|
        position   x / d, normalised                            the incoming x first ray-traced along p onto the cube
        ```

        Args:
            cc:    (B, 1 + n_out, 6), momentum and position per particle, the incoming one first; NaN is padding.
            e_kin: (B, 1 + n_out, 1), Geant4's recorded kinetic energy [MeV]; None (legacy): ``|p|`` is the energy.
            size:  (B, 3), each event's own cuboid edges (a three-edge ``Size``), whose ratios are ``d`` then; None:
                ``cuboid_dim``'s.

        Returns:
            (B, 1 + n_out, 7), on the manifold, with the energies in MeV.
        """
        e, p, x = _unpadded(cc, e_kin)
        cuboid  = self.ppa if size is None else CubeTrace(size)
        d       = cuboid.cuboid_dim.to(x).unsqueeze(-2)   # (B or 1, 1, 3)
        mom_dir = F.normalize(p, dim=-1)
        x       = self._ray_traced(mom_dir, x, cuboid)
        pad     = cc[..., 3:].isnan() & (size is not None)   # under each event's own d, padding stays (1, 1, 1)
        pos_dir = F.normalize(torch.where(pad, x, x / d), dim=-1)
        return self.manifold.projx(torch.cat((e, mom_dir, pos_dir), dim=-1))

    @torch.no_grad()
    def format_add(self, batch: tuple) -> tuple:
        """Prepends the prefix tokens: the conditioning tokens and the generated E_dep (the layout of ``struct.py``).

        ```
        prefix token   [value_1, ..., value_w, 1, ..., 1, 0]   a conditioning token's values, E_dep's one value
        m              1 on E_dep, 0 on the other ones         E_dep is the one generated prefix token
        am             True on every prefix token
        ```

        A NaN that is left (the pdgid of a padding token) becomes 0.

        Args:
            batch: ``(tokens, m, am, per_event)``: (B, 1 + n_out, 8) particle tokens, their masks, and the per-event
                values by name (``E_dep``, the ``cond_scalars``, (B,) or (B, cond_dim), optionally ``E_dep_layers``).

        Returns:
            ``(f, m, am)`` with ``f`` (B, n_prefix + 1 + n_out, 8); the (B, n_layers) ``E_dep_layers`` [MeV] as a 4th
            tensor when ``per_event`` carries it.
        """
        tokens, m, am, per_event = batch
        B, P   = len(tokens), n_prefix()
        prefix = tokens.new_tensor([0, 1, 1, 1, 1, 1, 1, 0]).repeat(B, P, 1)
        prefix[:, 1, 0] = per_event["E_dep"].flatten()
        slots, chans    = cond_positions()
        prefix[:, slots, chans] = torch.column_stack([per_event[n] for n in cond_scalars()]).to(prefix)
        f  = torch.cat((prefix, tokens), dim=1).nan_to_num()
        m  = F.pad(m, (P, 0))
        m[:, 1] = 1   # E_dep
        am = F.pad(am, (P, 0), value=True)
        return (f, m, am, per_event["E_dep_layers"]) if "E_dep_layers" in per_event else (f, m, am)

    # ---- stored tokens -> the model scale -----------------------------------------------------------------------

    @torch.no_grad()
    def norm_e(self, batch: tuple, inplace: bool = False, out_mev: bool = True, pid_in: Tensor | None = None) -> tuple:
        """Converts the energies from MeV to the model scale.

        ```
        outgoing energy   norm_out_energy(e_out, e_in, pid_in, pid_out)      first: these two read e_in in MeV
        E_dep token       norm_edep_margin(edep, e_in, pid)
        e_in              log(e_in / cutoff) / log(max_energy / cutoff)      held in [0, 1]
        edep_layers       norm_edep_layer(edep_layers)
        ```

        The padding keeps its values. A legacy dataset (``out_mev`` false) that already stores the incoming energy and
        E_dep on the model scale is returned as it is (``compat.dataset_already_normalised``).

        Args:
            batch:   ``(f, m, am[, edep_layers])``; the masks are passed on unread.
            inplace: write into ``f`` instead of a copy (for a freshly loaded file: the copy doubles the peak RAM of
                the load).
            out_mev: the outgoing energy is in MeV, as ``prep`` writes it. False (legacy): a file from before, which
                stores it on the legacy log scale; it stays as it is.
            pid_in:  (B,) the incoming pdgids, e.g. a packed file's int32 ones, which keep apart two nuclei that the
                batch's float32 channel 7 merges (d and t); None: the batch's own channel 7.

        Returns:
            ``(f, m, am[, edep_layers])`` on the model scale.

        Raises:
            ValueError: ``out_margin`` on a dataset from before (``out_mev`` false).
        """
        f, m, am, *edep_layers = batch
        if self.out_margin and not out_mev:
            raise ValueError("model_conf.out_margin needs the outgoing energy in MeV, but this dataset stores it on "
                             "the legacy log scale, clamped at E_in: regenerate it with scripts/gen_data.py")
        if not out_mev and dataset_already_normalised(f, self.pen.max_energy):
            return batch
        s = _F(f if inplace else f.clone())
        pid_in = s.in_pid if pid_in is None else pid_in
        if out_mev:   # reads e_in in MeV: first
            e_out = self.norm_out_energy(s.out_energy, s.in_p[..., 0], pid_in.unsqueeze(-1), s.out_pid)
            s.out_energy.copy_(torch.where(s.out_pid != 0, e_out, s.out_energy))
        s.edep.copy_(self.norm_edep_margin(s.edep, s.in_energy[..., 0], pid_in))   # reads e_in in MeV: first
        s.in_energy.copy_(self.pen.to_scalar_e(s.in_energy))
        return (s.full, m, am, *map(self.norm_edep_layer, edep_layers))

    # ---- the model scale -> named quantities in MeV and mm --------------------------------------------------------

    def decode(self, f: Tensor, am: Tensor, pid_in: Tensor, pid: Tensor) -> dict[str, Tensor]:
        """Returns the tokens as named quantities in MeV and mm: ``prep`` and ``norm_e`` turned round.

        ```
        E_in        |from_scalar(dir, e)|                                                  MeV
        E_dep       denorm_edep_margin(edep, E_in, pdgid_in)                               MeV
        E_kin       denorm_out_energy(e, E_in, pdgid_in, pdgid)                            MeV
        direction   the momentum's direction, as stored
        position    Size / 2 * u / |u|_inf,   u the stored direction of x / d              mm, the volume centred at 0
        ```

        Each conditioning value comes back by its name, as the tokens hold it. ``mask`` is True on a real outgoing
        particle; on the other slots the values are NaN and ``pdgid`` is 0. A real particle whose values came out NaN
        keeps its mask. The graph is kept: the density design differentiates through it.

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
            raise ValueError("decode needs Size among the cond_scalars: the exit point in mm is Size / 2 * u / |u|_inf")
        if cond_dim("Size") == 1 and (self.ppa.cuboid_dim != 1).any():   # legacy
            raise ValueError("decode: a model_conf.cuboid_dim cuboid with one Size value has no fixed edge in mm")
        s    = _F(f)
        e_in = self.pen.from_scalar(s.in_mom, s.in_energy).norm(dim=-1)
        mask = _M(am).out_p & (pid != 0)
        u    = s.out_pos
        half = s.cond("Size").reshape(len(f), 1, -1) / 2   # a cube's half edge, or a cuboid's three
        e    = self.denorm_out_energy(s.out_energy, e_in[:, None], pid_in[:, None], pid)
        return {"E_dep":     self.denorm_edep_margin(s.edep, e_in, pid_in),
                "E_in":      e_in,
                "pdgid_in":  pid_in,
                **{n: s.cond(n) for n in cond_scalars()},
                "mask":      mask,
                "pdgid":     torch.where(mask, pid, 0),
                "E_kin":     e.masked_fill(~mask, torch.nan),
                "direction": s.out_mom.masked_fill(~mask[..., None], torch.nan),
                "position":  (half * u / u.abs().amax(-1, keepdim=True)).masked_fill(~mask[..., None], torch.nan)}

    # ---- the outgoing energy: the margin scale, turned round -----------------------------------------------------

    def norm_out_energy(self, e_out: Tensor, e_in: Tensor, pid_in: Tensor, pid_out: Tensor) -> Tensor:
        """Converts the outgoing energy from MeV to the model scale, computed in float64: the cap gives 0.

        ``e = 1 - u`` of the margin scale's log form (``_out_scale``). Without ``out_margin`` (legacy): the log scale
        that every dataset from before stores, which is the log form with no margin.

        Args:
            e_out:   the outgoing energy [MeV].
            e_in:    the incoming kinetic energy [MeV], broadcast against ``e_out``.
            pid_in:  the incoming raw pdgid, broadcast against ``e_out``.
            pid_out: the outgoing raw pdgid, in the shape of ``e_out``.

        Returns:
            The energy channel, in the shape and dtype of ``e_out``.
        """
        if not self.out_margin: return norm_out_energy_log(e_out, e_in, self.pen.cutoff)   # legacy
        return (1 - self._out_scale(e_in.double(), pid_in, pid_out).fwd(e_out.double())).to(e_out.dtype)

    def denorm_out_energy(self, e: Tensor, e_in: Tensor, pid_in: Tensor, pid_out: Tensor) -> Tensor:
        """Converts the outgoing energy from the model scale to MeV, computed in float64: ``norm_out_energy`` inverted.

        ``e`` is held in [0, 1]: 0 decodes to the cap, 1 to the cutoff. The arguments are those of
        ``norm_out_energy``, with ``e`` in the place of ``e_out``.

        Returns:
            The energy [MeV], in the shape and dtype of ``e``.
        """
        if not self.out_margin: return denorm_out_energy_log(e, e_in, self.pen.cutoff)   # legacy
        return self._out_scale(e_in.double(), pid_in, pid_out).inv(1 - e.double()).to(e.dtype)

    def out_margin_mev(self, pid_in: Tensor, pid_out: Tensor) -> Tensor:
        """Returns ``margin(pid_in, pid_out)`` [MeV] of the outgoing energy's cap (``_out_scale``), 0 without
        ``out_margin`` (legacy: the cap is ``e_in``). Raw pdgids; float64."""
        if not self.out_margin: return torch.zeros(torch.broadcast_shapes(pid_in.shape, pid_out.shape), dtype=torch.float64)
        return self._out_scale(torch.zeros((), dtype=torch.float64), pid_in, pid_out).cap

    @staticmethod
    def out_excess_max(f: Tensor) -> dict[int, dict[int, float]]:
        """Returns, per pair of incoming and outgoing pdgid, the largest ``e_out - e_in`` [MeV] (>= 0) in a stored file.

        ```
        margin(pid_in, pid_out) = max(0, max over the pair's outgoing particles of e_out - e_in)
        ```

        ``f`` is a stored file's features, every energy in MeV (before ``norm_e``). The padding (pdgid 0) and the pairs
        of one species, whose margin is 0, do not count. The result is meta.json's ``out_excess_max_mev``, which
        becomes ``model_conf.out_excess_mev``.
        """
        s = _F(f)
        pid_in = s.in_p[..., -1].expand_as(s.out_pid)
        pair   = (s.out_pid != 0) & (s.out_pid != pid_in)
        excess = (s.out_energy.double() - s.in_energy.double())[pair]
        pairs, idx = torch.stack((pid_in[pair], s.out_pid[pair]), -1).long().unique(dim=0, return_inverse=True)
        # the largest excess per pair; the zeros it starts from keep it >= 0
        margin = excess.new_zeros(len(pairs)).scatter_reduce(0, idx, excess, "amax")
        table: dict[int, dict[int, float]] = {}
        for (p, q), m in zip(pairs.tolist(), margin.tolist()):
            table.setdefault(p, {})[q] = m
        return table

    # ---- E_dep: the layer scale (LayerScale) ---------------------------------------------------------------------

    def norm_edep_layer(self, edep: Tensor) -> Tensor:
        """Converts E_dep from MeV to the layer scale: a deposit below ``edep_log_min`` (zero too) gives 0."""
        if not self.edep_log_min: return norm_edep_linear(edep, self.pen.max_energy)   # legacy
        return self._layer_scale().fwd(edep)

    def denorm_edep_layer(self, u: Tensor) -> Tensor:
        """Converts E_dep from the layer scale to MeV: 0 where ``u <= 0``."""
        if not self.edep_log_min: return denorm_edep_linear(u, self.pen.max_energy)   # legacy
        return self._layer_scale().inv(u)

    # ---- E_dep: the margin scale (MarginLogit), the token's ------------------------------------------------------

    def norm_edep_margin(self, edep: Tensor, e_in: Tensor, pid: Tensor) -> Tensor:
        """Converts the E_dep token from MeV to the margin scale, computed in float64: ``cap`` gives 1, zero gives 0.

        Where ``edep_margin_mask`` is false, the token takes the layer scale.

        Args:
            edep: the deposit [MeV].
            e_in: the incoming kinetic energy [MeV], same shape.
            pid:  the incoming raw pdgid, same shape.

        Returns:
            The token, in the shape and dtype of ``edep``.
        """
        if not self.edep_margin: return self.norm_edep_layer(edep)
        u = self._margin_scale(e_in.double(), pid).fwd(edep.double()).to(edep.dtype)
        return torch.where(self.edep_margin_mask(pid), u, self.norm_edep_layer(edep))

    def denorm_edep_margin(self, u: Tensor, e_in: Tensor, pid: Tensor) -> Tensor:
        """Converts the E_dep token from the margin scale to MeV, computed in float64.

        ``u <= 0`` decodes to zero, ``u >= 1`` to the cap (legacy, without ``edep_cap_odds``: 1e-3 MeV below it).
        Where ``edep_margin_mask`` is false, the token is on the layer scale.

        Args:
            u:    the token.
            e_in: the incoming kinetic energy [MeV], same shape.
            pid:  the incoming raw pdgid, same shape.

        Returns:
            The deposit [MeV], in the shape and dtype of ``u``.
        """
        if not self.edep_margin: return self.denorm_edep_layer(u)
        edep = torch.where(u > 0, self._margin_scale(e_in.double(), pid).inv(u.double()), 0.0).to(u.dtype)
        return torch.where(self.edep_margin_mask(pid), edep, self.denorm_edep_layer(u))

    def edep_margin_to_layer(self, u: Tensor, e_in: Tensor, pid: Tensor) -> Tensor:
        """Returns the E_dep token on the layer scale: a token on the margin scale (``edep_margin``) re-encoded.

        The arguments are ``denorm_edep_margin``'s.
        """
        if not self.edep_margin: return u
        return self.norm_edep_layer(self.denorm_edep_margin(u.double(), e_in.double(), pid)).to(u.dtype)

    def clamp_edep(self, edep: Tensor, e_in: Tensor, pid_in: Tensor) -> Tensor:
        """Caps the E_dep token at ``norm_edep_layer(E_in + excess(species))``, out of place.

        Only a token on the layer scale is capped; a margin token is capped by its scale. The excess is the training
        data's largest ``edep - e_in`` per incoming species (``model_conf.edep_excess_mev``); a checkpoint from before
        that key takes the hand-set ``legacy.norm.HAND_SET_EXCESS_MEV``. A species without an excess stays uncapped.
        Out of place, so that the density design can differentiate through it.

        ``edep`` is (B,), the generated E_dep token; ``e_in`` [MeV] and ``pid_in`` are (B,), the incoming energy and
        pdgid.
        """
        excess, known = species_values(self.edep_excess_mev or HAND_SET_EXCESS_MEV, pid_in, e_in)   # legacy
        capped = known & ~self.edep_margin_mask(pid_in)
        cap    = self.norm_edep_layer(e_in + excess).to(edep)
        return torch.where(capped, torch.minimum(edep, cap), edep)

    def edep_margin_mask(self, pid: Tensor) -> Tensor:
        """Returns where the E_dep token is on the margin scale, by the incoming pdgid ``pid``.

        Nowhere without ``edep_margin``; else for every species, or for those in ``edep_margin_species``.
        """
        if not self.edep_margin: return torch.zeros_like(pid, dtype=torch.bool)
        if self.edep_margin_species is None: return torch.ones_like(pid, dtype=torch.bool)
        return torch.isin(pid, pid.new_tensor(self.edep_margin_species))

    @staticmethod
    def edep_excess_max(f: Tensor) -> dict[int, float]:
        """Returns, per incoming pdgid, the largest ``edep - e_in`` [MeV] (>= 0) in a stored file: the margin.

        ```
        margin(species) = max(0, max over the species' events of edep - e_in)
        ```

        ``f`` is a stored file's features, with the incoming energy and E_dep in MeV (before ``norm_e``). The result is
        meta.json's ``edep_excess_max_mev``, which becomes ``model_conf.edep_excess_mev``.
        """
        s = _F(f)
        e_in = s.in_energy.flatten().double()
        excess = s.edep.flatten().double() - e_in
        species, idx = s.in_pid.flatten().unique(return_inverse=True)
        # the largest excess per species; the zeros it starts from keep it >= 0
        margin = e_in.new_zeros(len(species)).scatter_reduce(0, idx, excess, "amax")
        return dict(zip(species.long().tolist(), margin.tolist()))

    # ---- plumbing ------------------------------------------------------------------------------------------------

    def _ray_traced(self, mom_dir: Tensor, x: Tensor, cuboid: CubeTrace) -> Tensor:
        """Returns ``x`` with the incoming particle's position traced along its momentum onto the ``cuboid``.

        ``proj_ray: false`` (legacy) leaves it as it is.
        """
        if not self.proj_ray: return x   # legacy
        incoming = torch.cat((mom_dir[:, 0], x[:, 0]), dim=-1)
        return x.select_scatter(cuboid(incoming)[..., 3:], dim=1, index=0)

    def _layer_scale(self) -> LayerScale:
        """Returns the layer scale; ``width`` is a float32 log, so the scale stays bit-identical to the one in use."""
        e_min = self.edep_log_min
        return LayerScale(e_min, torch.log(torch.tensor(self.pen.max_energy / e_min)).item())

    def _margin_scale(self, e_in: Tensor, pid: Tensor) -> MarginLogit:
        """Returns each event's margin scale.

        ```
        cap  = e_in + margin(species)        a species without a margin of its own gets the widest
        pole = cap (1 + 1 / odds)            odds = edep_cap_odds: the logit diverges cap / odds beyond the cap
        z_lo = logit(e_min / pole)           e_min = edep_log_min, 1e-6 MeV without one
        z_hi = logit(cap / pole)             = log(odds): u = 1 is the cap
        ```
        """
        margins = self.edep_excess_mev or HAND_SET_MARGIN_MEV   # legacy: a checkpoint without ``edep_excess_mev``
        mev, known = species_values(margins, pid, e_in)
        cap   = e_in + torch.where(known, mev, max(margins.values()))
        e_min = self.edep_log_min or 1e-6
        if not self.edep_cap_odds: return MarginLogit(*margin_logit_pole_at_cap(cap, e_min))   # legacy
        pole = cap * (1 + 1 / self.edep_cap_odds)
        return MarginLogit(pole, torch.logit(e_min / pole), torch.logit(cap / pole))

    def _out_scale(self, e_in: Tensor, pid_in: Tensor, pid_out: Tensor) -> MarginLog:
        """Returns each outgoing particle's margin scale.

        ```
        cap  = e_in + margin(pid_in, pid_out)
        z_lo = log(cutoff / cap)
        ```

        ``margin`` is ``out_excess_mev[pid_in][pid_out]``, 0 for a pair of one species. A pair the table does not hold
        takes the widest margin of its incoming species, an incoming species it does not hold the widest of all.
        """
        pid_in, pid_out = pid_in.long(), pid_out.long()
        vin, vout, margins = (t.to(pid_out.device) for t in self._out_margins)
        i, known_in  = vocab_index(vin, pid_in)
        j, known_out = vocab_index(vout, pid_out)
        margin = margins[torch.where(known_in, i, len(vin)), torch.where(known_out, j, len(vout))]
        cap = e_in + torch.where(pid_in == pid_out, 0.0, margin)
        return MarginLog(cap, torch.log(self.pen.cutoff / cap))


# ---- plumbing --------------------------------------------------------------------------------------------------------

def _read_config(config: dict) -> tuple:
    """Returns ``(conf, cutoff_mev, proj_ray, manifold, cond_dims)`` of a full config or of the flat dict.

    A checkpoint is read through its ``config``. The flat dict is ``scripts/gen_data.py``'s and ``MultModel``'s;
    ``MultModel``'s has no manifold, it only calls ``norm_e``. ``cond_dims`` (``{"Size": 3}``: a cuboid's three
    edges) is ``{}`` for a full config without the key: a model's layout is fixed. A flat dict without it gives None,
    and the first batch's Size decides (``DataPrep.sized``).
    """
    config = config.get("config", config)
    if "model_conf" in config:   # a full config
        conf = config["model_conf"]
        return (conf, config["dl_conf"]["lds_args"].get("cutoff_mev"), conf.get("proj_ray", True),
                build_manifold(conf["manifold"]), conf.get("cond_dims") or {})
    manifold = build_manifold(config["manifold"]) if config.get("manifold") else None
    return config, config.get("cutoff_mev"), config.get("proj_ray"), manifold, config.get("cond_dims")


def _unpadded(cc: Tensor, e_kin: Tensor | None) -> tuple[Tensor, Tensor, Tensor]:
    """Returns ``(e, p, x)`` [MeV, mm] with the NaN padding set to 1, so that it stays finite through the formulas.

    ``e`` is ``e_kin``, or ``|p|`` without it (``energy_kin: false``, legacy: a hadron's ``|p|`` exceeds its kinetic
    energy and saturates the scale).
    """
    p, x = cc.nan_to_num(1).split(3, dim=-1)
    e = e_kin.nan_to_num(1) if e_kin is not None else p.norm(dim=-1, keepdim=True)   # legacy
    return e, p, x


def _pair_table(excess: dict | None) -> tuple[Tensor, Tensor, Tensor]:
    """Returns ``out_excess_mev`` as ``(pid_in, pid_out, margins)``: two sorted vocabularies and a dense table.

    ```
    margins[i, j]         = excess[pid_in[i]][pid_out[j]]       the pair's margin [MeV]
                          = max of excess[pid_in[i]]             a pair the table does not hold, and the last column
    margins[len(pid_in)]  = the largest margin of all            the last row: an incoming species it does not hold
    ```

    Raises:
        ValueError: no table: ``model_conf.out_margin`` without ``model_conf.out_excess_mev``.
    """
    if excess is None:
        raise ValueError("model_conf.out_margin needs model_conf.out_excess_mev, the margins per pair of species "
                         "(meta.json's out_excess_max_mev): regenerate the dataset with scripts/gen_data.py")
    pid_in, pid_out = sorted(excess), sorted({q for row in excess.values() for q in row})
    widest = {p: max(excess[p].values(), default=0.0) for p in pid_in}
    rows = [[excess[p].get(q, widest[p]) for q in pid_out] + [widest[p]] for p in pid_in]
    rows.append([max(widest.values(), default=0.0)] * (len(pid_out) + 1))
    return torch.tensor(pid_in), torch.tensor(pid_out), torch.tensor(rows, dtype=torch.float64)


def _check_margins(margin, species, excess_mev) -> None:
    """Raises if a species on the margin scale has no margin.

    Raises:
        ValueError: an ``edep_margin_species`` entry is missing from ``edep_excess_mev``.
    """
    if margin and excess_mev is not None:
        missing = set(species or ()) - set(excess_mev)
        if missing:
            raise ValueError(f"edep_margin_species {sorted(missing)} have no entry in model_conf.edep_excess_mev: "
                             "no such incoming species in the training data, so no cap")
