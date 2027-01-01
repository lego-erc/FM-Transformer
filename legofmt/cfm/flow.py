"""``Flow``: the trained flow, which generates an event's outgoing particles and E_dep from its conditioning tokens.

```
Flow
  model      the field on the manifold                          project_model.py
    vf       its network                                        cfm_trafo_x.py, whose own ``vf`` is the encoder
  scales     the tokens' energies <-> MeV                       data/scales.py
  gen_base   the sampler of the base (the distribution of x_0)  base/gen_base.py, its parameters from ``base_head``
  frame      the frame the flow works in                        frame.py
  edep_ae    the frozen autoencoder of the E_dep layers         edep_ae.py (``model_conf.edep_ae``; None without)

BaseDist     samples x_0 and whitens the E_dep token            base/interface.py
Solvers      solves the ODE: ``forward`` generates a batch      solvers.py
```

This file builds the parts, and converts PDG ids to species indices and back for them. ``LEGOLtng``
(``main/modules.py``) is a ``Flow`` that trains; ``GenerateOut`` (``main/generate.py``) puts one behind a multiplicity
model.
"""

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from legofmt.base.gen_base import GenerateBase
from legofmt.base.interface import BaseDist, build_base_head
from legofmt.cfm.cfm_trafo_x import CFMTrafo_x
from legofmt.cfm.edep_ae import build_edep_ae
from legofmt.cfm.frame import Frame
from legofmt.cfm.project_model import ProjectModel
from legofmt.cfm.solvers import Solvers
from legofmt.cfm.state import BatchField
from legofmt.config import resolve_legoltng_config
from legofmt.data.scales import EnergyScales
from legofmt.data.struct import DataStruct, vocab_index
from legofmt.geometry.raytracing_proj import CubeTrace


class Flow(BaseDist, Solvers, nn.Module):
    """Generates events with the flow of a checkpoint, or with an untrained one built from a config.

    Args:
        full_config: ``{"config": ..., "state_dict": ...}`` as a checkpoint stores it, or the config alone. The config
            is checked where it is resolved (``legofmt/config.py``).
    """

    _opt_is_sf = False   # no optimizer to put in eval mode (read by lego_eval)

    def __init__(self, full_config: dict) -> None:
        super().__init__()
        self.rc = rc = resolve_legoltng_config(full_config)

        # token types: one per prefix token, one for the incoming token, one shared by every outgoing slot
        outgoing_type = rc.n_prefix + 1
        types_embd    = torch.arange(rc.max_seq_l, dtype=torch.int64).clamp(max=outgoing_type).unsqueeze(0)
        self.register_buffer("pdgids_template", rc.pdgids_template)
        self.register_buffer("types_embd", types_embd)
        self.register_buffer("cuboid_unit", CubeTrace(rc.config["model_conf"].get("cuboid_dim")).cuboid_dim,
                             persistent=False)   # the cuboid's edge ratios, the longest edge 1

        self.scales = EnergyScales(rc.config["model_conf"], rc.cutoff_mev)

        # the parts; reordering them changes the initial weights a seed gives
        self.frame    = Frame(rc, self.species_idx)
        self.model    = self._build_model(rc)
        self.gen_base = GenerateBase(rc.config)
        # the frozen per-layer E_dep autoencoder: its K latents are one token of the field (model_args.lat_dim);
        # solve leaves the generated latents in _edep_latents
        self.edep_ae       = build_edep_ae(rc.edep_ae) if rc.edep_ae else None
        self._edep_latents = None
        head = build_base_head(rc, self.gen_base)
        if head is not None:
            self.base_head = head

        if rc.state_dict:
            self.model.vf.load_state_dict(rc.state_dict)

    def _build_model(self, rc) -> nn.Module:
        """Constructs the network (``CFMTrafo_x``) and the field on the manifold around it (``ProjectModel``).

        Separate from ``__init__`` only so that ``LEGOLtngDirect`` can override it.
        """
        vf = CFMTrafo_x(**rc.model_args)
        if vf.energy is not None: vf.energy.set_scale(self.scales, rc.pdgids_template, self.frame.energy_zoom)
        return ProjectModel(vf, rc.manifold, energy_border=rc.energy_border)

    # ---- species, and the field on a batch ---------------------------------------------------------------------------

    @torch.no_grad()
    def convert_pdgids(self, pdgids: Tensor) -> Tensor:
        """Maps PDG ids to species indices, the 1-based positions in ``pdgids_template``.

        0 (padding), NaN and every pdgid that is not in ``pdgids_template`` map to 0.

        Used for finding the weights that the networks keep for each species (e.g. ``species_idx``).
        """
        entry, known = vocab_index(self.pdgids_template.to(pdgids.device), pdgids)
        unknown = (pdgids == 0) | ~known   # 0 is padding; NaN is never known
        return torch.where(unknown, 0, entry + 1)

    def pdgids_of(self, idx: Tensor) -> Tensor:
        """Returns the PDG ids of the species indices ``idx``, 0 for index 0: ``convert_pdgids``' inverse.

        In int64, exact for nuclei too.

        Used for reading events' species without knowing the model's numbering (e.g. ``token_pdgids``, ``GenerateOut``).
        """
        return F.pad(self.pdgids_template, (1, 0))[idx.long()]

    def species_idx(self, pdgids: Tensor) -> Tensor:
        """Returns the species index of every token, whether the tokens hold PDG ids or, already, the indices.

        A wrapper around ``convert_pdgids``, which only takes PDG ids. The tokens hold indices already where
        ``rc.pdgid_is_idx`` is set: in ``GenerateOut``, and in training on a dataset with exact PDG ids.

        Used for finding a species' weights and prior in any batch, generated or from the data (e.g. ``_field``).
        """
        return pdgids.long() if self.rc.pdgid_is_idx else self.convert_pdgids(pdgids)

    def token_pdgids(self, pid: Tensor) -> Tensor:
        """Returns the PDG id of every token, whether the tokens hold species indices or, already, the PDG ids.

        A wrapper around ``pdgids_of``, which only takes indices; ``pid`` is the tokens' last channel, an index with
        ``rc.pdgid_is_idx``.

        Used for telling the species apart in any batch, generated or from the data (e.g. ``TestSetMetrics``).
        """
        return self.pdgids_of(pid) if self.rc.pdgid_is_idx else pid

    def sample_edep_layers(self, edep: Tensor, e_in: Tensor, pid_in: Tensor, rng=None) -> Tensor:
        """Samples the E_dep layers [MeV], (B, n_layers), of the events the last ``solve`` generated.

        A wrapper around ``EdepLayerAE.sample``: gives it the latents that ``solve`` left and, in MeV, the deposit of
        the E_dep token ``edep``. ``e_in`` [MeV] and ``pid_in`` are the events' incoming energy and PDG id.

        Used for getting the layers of generated events, whose latents only the flow has (``GenerateOut``,
        ``_layers_mev``).
        """
        total = self.scales.denorm_edep_margin(edep.float(), e_in.float(), pid_in)
        return self.edep_ae.sample(self._edep_latents, total, rng=rng)

    def _field(self, ds_t: DataStruct, layout=None) -> BatchField:
        """Returns the field with the batch's masks, token types and species filled in (``BatchField``).

        ``layout``: how its events are run (``cfm/bucketing.py``); None: as they are.

        Used for calling the network the same way in training and generation (e.g. ``TrainStep._paths``,
        ``Solvers._solve``).
        """
        am = ds_t.am.full
        return BatchField(self.model, ds_t.m.full, am, self.types_embd[:, :am.shape[1]],
                          self.species_idx(ds_t.f.pdgids), layout)
