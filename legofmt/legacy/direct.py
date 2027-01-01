"""The one-step models, superseded by the flow-map term (``cfm/flow_map.py``).

``LEGOLtngDirect`` / ``GenerateOutDirect`` have a field without time (``time_cond: false``) that predicts the residual
``target - base`` in a single forward.
"""

import torch
from torch import Tensor, nn

from legofmt.base.ot_coupling import ot_couple
from legofmt.cfm.cfm_trafo_x import CFMTrafo_x
from legofmt.cfm.project_model import ProjectModel
from legofmt.cfm.state import BatchField, State, no_latent
from legofmt.data.struct import DataStruct
from legofmt.legacy.train_step import sample_mask, generate_with_teacher
from legofmt.main.generate import GenerateOut
from legofmt.main.modules import LEGOLtng


class ProjectModelDirect(ProjectModel):
    """A wrapper around the field of the one-step model: returns ``x + field(x)``, projected onto the manifold.

    The field takes no time and predicts a residual in place of a velocity. Only the generated tokens are projected; the
    others keep the values that the field has seen (``_on_manifold``).
    """

    def forward(self, x: Tensor, mask: Tensor, attn_mask: Tensor, types: Tensor,
                pdgids: Tensor | None = None) -> Tensor:
        """Overrides ``ProjectModel.forward``."""
        _, x_seen = self._on_manifold(x, attn_mask)
        out_raw  = x_seen + self.vf(x_seen, mask, attn_mask, types, pdgids)
        gen = (mask == 1).unsqueeze(-1)
        ref = torch.zeros_like(out_raw)
        ref[..., [1, 4]] = 1.0
        safe = torch.where(gen, out_raw, ref)  # on the other tokens any vector that projx can take: dropped below
        return torch.where(gen, self.manifold.projx(safe), out_raw)


class LEGOLtngDirect(LEGOLtng):
    """The one-step model: a field without time that maps a sample of the base to its target in one forward.

    With ``model_conf.reflow_path`` the target is what a frozen teacher generates from that sample, not the data. The
    teacher is built and moved to the device as in ``LEGOLtng``.
    """

    def _build_model(self, rc) -> nn.Module:
        """Constructs the field without time and a ``ProjectModelDirect`` around it.

        Overrides ``Flow._build_model``.

        Raises:
            ValueError: self-reflow (``reflow_start_epoch``): its teacher would be a velocity flow with this model's
                weights.
        """
        if rc.reflow_start_epoch > 0:
            raise ValueError("a one-step model has no self-reflow (model_conf.reflow_start_epoch): name a trained flow "
                             "as its teacher in model_conf.reflow_path")
        return ProjectModelDirect(CFMTrafo_x(**rc.model_args, time_cond=False), rc.manifold)

    def _reflow_target(self, ds_t: DataStruct, base: Tensor) -> Tensor:
        """Returns what the teacher generates from the sample ``base``; without one, the data. Part of ``_step``."""
        if self.reflow_teacher is None:
            return ds_t.f.model_in
        return generate_with_teacher(self, ds_t, base, **self.rc.reflow_kwargs)

    def _step(self, ds_t: DataStruct, _batch_idx: int | Tensor) -> Tensor:
        """Returns the loss of one forward on the base, compared with the target. Overrides ``TrainStep._step``."""
        with torch.no_grad():
            ds_t = ds_t.replace(m=sample_mask(self, ds_t))
            base = self.gen_base_wrapper(ds_t)
            if self.rc.ot_coupling and self.training:
                base = ot_couple(base, ds_t, self.rc.manifold, self.rc.ot_coupling)
            pdgid_idx = self.species_idx(ds_t.f.pdgids)
            target = self._reflow_target(ds_t, base)
        pred = self.model(base, mask=ds_t.m.full, attn_mask=ds_t.am.full, types=self.types_embd, pdgids=pdgid_idx)
        loss, logs = self.reduce_loss(State((pred - target) ** 2, no_latent(pred)), ds_t)
        self._log_step(logs)
        return loss

    def _whiten_edep_with_prior(self, f: Tensor, *_args, **_kwargs) -> Tensor:
        """Returns ``f`` as it is: the network predicts the deposit itself, even where ``x_0`` is in units of the prior.

        Overrides ``BaseDist._whiten_edep_with_prior``.
        """
        return f

    def _integrate(self, field: BatchField, s0: State, *_solver_args) -> State:
        """Solves with one forward of the field; the solver's arguments are not read.

        Overrides ``Solvers._integrate``.
        """
        x1 = self.model(s0.x, mask=field.mask, attn_mask=field.attn_mask, types=field.types, pdgids=field.species)
        return State(x1, s0.z)


class GenerateOutDirect(GenerateOut):
    """``GenerateOut`` with ``LEGOLtngDirect`` as its flow."""
    flow_cls = LEGOLtngDirect
