"""How the base plugs into ``Flow``: the ``BaseDist`` mixin and the base head's construction.

The base is the distribution of ``x_0``, the state that the flow starts from; an event's prior is the base with that
event's own parameters. They come from the base head, a small network that is fitted by likelihood once, before the flow
trains, and frozen from then on. ``BaseDist.gen_base_wrapper`` samples ``x_0``: the data on the conditioning tokens, a
sample of the event's prior on the generated ones.

```
run_base_head              an event -> its prior's parameters, per outgoing species     base_dists.py: the distributions
  _head_inputs             its energy, its way through the cuboid, the incoming species, the outgoing set
  base_head                the network                                                  nn.py
_prior_per_slot            the parameters per outgoing slot
_sample_prior              x_0 from the sampler ``gen_base``, set to the prior          gen_base.py
_whiten_edep_with_prior    the E_dep token in units of the prior, as the flow has it    edep_whiten.py

in training                the head's loss and its fit                                  nn_fit.py
                           x_0 coupled to the data (``TrainStep._paths``)               ot_coupling.py, assignment.py
```

``BaseDist`` is a mixin rather than an object for two reasons. ``lego_eval`` reads ``lego.gen_base``,
``lego.gen_base_wrapper`` and ``hasattr(lego, "base_head")`` on the model itself. And ``base_head`` is a state_dict
key, so the head must stay a direct attribute of the model under that name: ``build_base_head`` returns the module and
``Flow.__init__`` assigns it. The mixin reads from ``Flow``: ``rc``, ``gen_base``, ``base_head``, ``pdgids_template``,
``cuboid_unit``, ``species_idx``.
"""

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from legofmt.base.base_dists import BaseParams
from legofmt.base.edep_whiten import whiten_edep
from legofmt.base.nn import BaseHead
from legofmt.data.struct import DataStruct, _F, cond_scalars, size_is_cuboid
from legofmt.geometry.geom_trafos import cuboid_chord
from legofmt.geometry.material import radiation_length_gcm2
from legofmt.legacy.base_nn import OneHotBaseHead, build_legacy_base_head, run_moment_head, set_moment_prior
from legofmt.legacy.edep_token import edep_as_deposit, whiten_legacy
from legofmt.legacy.gen_base import x0_inverse_mask


def build_base_head(rc, gen_base) -> nn.Module | None:
    """Constructs the base head.

    The head is fresh (``LEGOLtng.setup`` fits it), or loaded from ``base_conf.base_head`` and frozen. Configs without
    ``base_head_lik`` get the legacy moment head, or no head. ``resolve_legoltng_config`` has checked the config.

    Used for giving every event a prior of its own to start the flow from (``Flow.__init__``).

    Args:
        rc:       the resolved config.
        gen_base: the sampler; a fresh head starts at its constants ``sm_scale`` and ``kappa``.

    Returns:
        The head, or None (no head).

    Raises:
        ValueError: ``base_conf.base_head`` does not load into the head.
    """
    if not rc.base_head_lik: return build_legacy_base_head(rc, gen_base)   # legacy
    saved = rc.base_conf.get("base_head")
    Head  = BaseHead if saved is None or "emb" in saved else OneHotBaseHead   # legacy: saved with one-hot species
    head  = Head(len(rc.pdgids_template) + 1, rc.base_conf.get("base_head_hidden", [256, 256]),
                 float(gen_base.sm_scale), float(gen_base.kappa))
    if saved is None:
        return head
    try:   # a saved head that does not load raises: it is never silently replaced by a fresh one
        head.load_state_dict(saved)
    except RuntimeError as err:
        raise ValueError("base_conf.base_head does not load into the base_head_lik head (base_head_hidden, "
                         "pdgids?).") from err
    return head.requires_grad_(False)


class BaseDist:
    """The base's mixin for ``Flow``: samples ``x_0`` and whitens E_dep."""

    # ---- sampling x_0 ------------------------------------------------------------------------------------------------

    def gen_base_wrapper(self, ds_t: DataStruct | tuple[Tensor, Tensor, Tensor], all_forward: bool = False,
                         rng=None) -> Tensor:
        """Samples ``x_0`` for a batch: a sample of the base on the generated tokens, the batch's values on the others.

        A wrapper around ``_sample_prior``, which samples on the padding too: puts the batch's values back there. The
        E_dep token is in the flow's unit (``edep_whiten.py``), which is what ``solve`` starts from. Legacy: a batch
        with inverse events, which generate their incoming particle, starts from ``x0_inverse_mask``; and a deposit that
        was sampled as such is whitened here.

        Used for starting the flow, in training and in generation (e.g. ``TrainStep._paths``, ``Solvers``).

        Args:
            ds_t:        the batch, a ``DataStruct`` or the three tensors it is built from.
            all_forward: the caller knows that the batch has no inverse events. To look it up in the mask, the CPU would
                have to wait for the GPU.
            rng:         keys the noise on the event and on an outgoing slot's (species, rank)
                (``legofmt.rng.EventRNG``); None: torch's noise.

        Returns:
            ``x_0`` (B, L, 7).
        """
        ds_t = DataStruct.of(ds_t)
        if all_forward or ds_t.m.is_forward.all():
            generated = (ds_t.m.full == 1).unsqueeze(-1)
            x0        = torch.where(generated, self._sample_prior(ds_t, rng), ds_t.f.model_in)
        else:
            x0 = x0_inverse_mask(self, ds_t, rng)   # legacy: p_forward < 1
        # E_dep is sampled in units of the prior, as the whitened token is; with a legacy option it is still a deposit
        if self.rc.edep_whiten and self.rc.edep_is_legacy: x0 = self._whiten_edep_with_prior(x0, ds_t)   # legacy
        return x0

    def _sample_prior(self, ds_t: DataStruct, rng) -> Tensor:
        """Sets the sampler to the batch's prior and samples ``x_0`` (B, L, 7); ``rng`` as in ``gen_base_wrapper``.

        A wrapper around the sampler ``gen_base``, which samples with the parameters it was last given. Separate from
        ``gen_base_wrapper`` so that ``scripts/train.py`` can compile it.
        """
        self._set_prior(ds_t)
        x0 = self.gen_base(ds_t, rng)
        if self.rc.edep_is_legacy: return edep_as_deposit(self, x0)   # legacy
        return x0

    def _set_prior(self, ds_t: DataStruct) -> None:
        """Sets the sampler's parameters to this batch's prior, per outgoing slot.

        ``lego_eval`` reads ``gen_base.edep_mu`` / ``edep_sig`` back. With grad mode on, the gradient of the sample
        reaches the head's inputs through the frozen head: optimising a material by gradient needs it with respect to
        the density.

        The first step of ``_sample_prior``.
        """
        if not self.rc.base_head_lik: return set_moment_prior(self, ds_t)   # legacy
        p = self._prior_per_slot(ds_t)
        self.gen_base.sm_scale = p.sm_scale
        self.gen_base.edep_mu  = p.edep_mu
        self.gen_base.edep_sig = p.edep_sig
        self.gen_base.kappa    = p.kappa
        self.gen_base.ang_pow  = p.ang_pow
        self.gen_base.sm_pow   = p.sm_pow

    def _prior_per_slot(self, ds_t: DataStruct) -> BaseParams:
        """Returns the prior of every outgoing slot: the parameters that the head predicts for the slot's species.

        Returns ``BaseParams`` with the energy and angle parameters (B, n_out); E_dep's stay (B,).

        Shared by ``_set_prior`` and ``pretrain_base``.
        """
        p       = self.run_base_head(ds_t)
        species = self.species_idx(ds_t.f.out_pid)
        return p._replace(
            sm_scale = p.sm_scale.gather(1, species),
            sm_pow   = p.sm_pow.gather(1, species),
            kappa    = p.kappa.gather(1, species),
            ang_pow  = p.ang_pow.gather(1, species),
        )

    def run_base_head(self, ds_t: DataStruct) -> BaseParams:
        """Builds the base head's inputs from the events of ``ds_t`` and runs it: returns every event's prior.

        A wrapper around ``base_head``, which takes numbers per event, not tokens (``_head_inputs``).

        Used for sampling ``x_0`` from each event's prior and for whitening E_dep with it (e.g. ``_prior_per_slot``).
        """
        if not self.rc.base_head_lik: return run_moment_head(self, ds_t)   # legacy
        return self.base_head(*self._head_inputs(ds_t))

    def _head_inputs(self, ds_t: DataStruct) -> tuple[Tensor, Tensor, Tensor]:
        """Builds the head's inputs ``(cont, species, out_set)`` from the events of ``ds_t`` (``BaseHead.forward``).

        The outgoing set is an input because it is fixed before the flow runs. Without it E_dep is bimodal, which one
        logit-normal cannot hold.

        Shared by ``run_base_head`` and ``run_moment_head`` (legacy).
        """
        f, is_particle = ds_t.f, ds_t.am.out_p
        n_cls         = len(self.pdgids_template) + 1   # index 0: padding, or a species outside the vocabulary
        species       = F.one_hot(self.species_idx(f.in_pid), n_cls).float()
        n_out         = is_particle.sum(-1, keepdim=True).float()
        n_per_species = _count_per_species(self.species_idx(f.out_pid), is_particle, n_cls)
        out_set       = torch.log1p(torch.cat((n_out, n_per_species), dim=-1))
        return self._head_cont(f), species, out_set

    def _head_cont(self, f: _F) -> Tensor:
        """Returns the head's continuous inputs ``(E, chord, log thickness)`` of each event, (B, 3).

        ``E`` is the incoming energy scalar, ``chord`` the length of the incoming particle's line through the cuboid in
        units of the longest edge (``cuboid_chord``), and ``thickness = edge * Density / X0`` the longest edge in units
        of 0.1 radiation lengths. ``X0`` is the material's own where it is a conditioning scalar (a compound's), else
        Dahl's fit of ``Z`` and ``A``.

        Shared by ``_head_inputs`` and ``nn_fit._cont_of_events``.
        """
        size = f.cond("Size")   # [mm]
        if size_is_cuboid():
            longest_edge = size.amax(-1)
            edge_ratios  = size / longest_edge.unsqueeze(-1)
        else:   # every event has the model's shape
            longest_edge, edge_ratios = size, self.cuboid_unit
        if "X0" in cond_scalars():
            X0 = f.cond("X0")
        else:
            X0 = radiation_length_gcm2(f.cond("Z"), f.cond("A"))
        thickness = longest_edge * f.cond("Density") / X0
        chord     = cuboid_chord(f.in_mom, f.in_pos, edge_ratios)
        return torch.cat((f.in_energy, chord, torch.log(thickness).unsqueeze(-1)), dim=-1)

    # ---- the flow's E_dep token in units of the prior ----------------------------------------------------------------

    def _whiten_edep_with_prior(self, f: Tensor, ds_t: DataStruct, inverse: bool = False,
                                prior_is_set: bool = False) -> Tensor:
        """Gets each event's E_dep prior from the base head and whitens the E_dep token of ``f`` with it.

        A wrapper around ``whiten_edep``, which has to be given the prior's ``mu`` and ``sig``: the callers have only
        the batch and its tokens. The prior depends on the event alone, so a sub-batch gets the same unit as the full
        batch.

        Used for whitening the data's E_dep for the flow, and for turning the flow's back into a deposit
        (e.g. ``TrainStep._paths``, ``Solvers``).

        Args:
            f:            (B, L, D), the tokens to map; may carry a leading time axis.
            ds_t:         the batch ``f`` belongs to: the head's inputs, and its ``m`` marks the generated E_dep tokens.
            inverse:      map the token back to a deposit.
            prior_is_set: the sampler still holds this batch's prior, as ``gen_base_wrapper`` has just sampled its
                ``x_0``: the head is not run again.

        Returns:
            A copy of ``f`` with the E_dep token mapped; ``f`` itself for a flow without ``edep_whiten`` (legacy).
        """
        if self.rc.edep_is_legacy: return whiten_legacy(self, f, ds_t, inverse)   # legacy
        if prior_is_set:
            mu, sig = self.gen_base.edep_mu, self.gen_base.edep_sig
        else:
            mu, sig = BaseParams(*self.run_base_head(ds_t)).edep   # a legacy head returns a plain tuple
        is_generated = ds_t.m.edep == 1
        return whiten_edep(f, is_generated, mu, sig, self.gen_base.e_dep_max, inverse)


# ---- plumbing --------------------------------------------------------------------------------------------------------

def _count_per_species(species: Tensor, is_particle: Tensor, n_cls: int) -> Tensor:
    """Counts each event's particles per species, from every slot's species index (B, n): (B, n_cls), float.

    A scatter-add, not a sum over a (B, n, n_cls) one-hot: with nuclei as species (n_cls ~ 200) and events of ~1000
    tokens that one-hot takes tens of GB.

    Part of ``BaseDist._head_inputs``.
    """
    return torch.zeros(len(species), n_cls, device=species.device).scatter_add_(1, species, is_particle.float())
