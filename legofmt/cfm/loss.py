"""The flow's training loss: the loss cells, their learned weights, and the weight of the flow-map term.

```
cells      L_c = the mean of |v - u_t|**2 over the generated tokens' channels of cell c;  u_t: the path's velocity
             energy    channel 0, without the E_dep token when edep_cell
             out_dir   channels 1:4
             out_pos   channels 4:7
             edep      the E_dep token's channel 0                              only with edep_cell
             lat       the edep_ae latent's velocity                            only with edep_ae
total      sum_c (exp(-lv_c) L_c + lv_c)                                        learned_loss_weights (Kendall)
           sum_c L_c                                                            otherwise
flow map   + fac (lv_f + every exp(-lv_f) L_fm)    on the steps that evaluate L_fm: global_step % every == 0
           + fac lv_f                              on the others
                                                   fac = psd_fac, every = psd_every
```

Averaged over the steps, the two flow-map lines are ``fac (lv_f + exp(-lv_f) L_fm)``, the Kendall form of a cell;
without learned loss weights ``lv_f`` is 0. The cells come in the order of ``cell_names``, which is the order of the
learned log-variances ``lv``; ``L_fm`` (``flow_map.py``) may weight its error by the same cells.
"""

import torch
from torch import Tensor

from legofmt.cfm.state import State
from legofmt.data.struct import DataStruct, _F
from legofmt.numerics import masked_mean


def cell_names(rc) -> tuple[str, ...]:
    """Returns the names of the loss cells of a model's resolved config, in the order of ``loss_cells``.

    Used for telling the parts of the loss apart in its weights and logs (``LEGOLtng``, ``TrainStep._loss_logs``).
    """
    return ("energy", "out_dir", "out_pos") + ("edep",) * rc.edep_cell + ("lat",) * (rc.n_lat > 0)


def loss_cells(sq: State, ds_t: DataStruct, edep_cell: bool) -> Tensor:
    """Returns the mean squared error of each loss cell, (C,), from the squared errors ``sq``.

    ``sq`` is (B, L, 7) for the tokens and (B, K) for the latent. ``m`` and ``am`` of ``ds_t`` pick the generated
    tokens.

    Used for balancing energies, directions and positions in the loss (``TrainStep.reduce_loss``, ``map_loss``).
    """
    energy, out_dir, out_pos = sq.x.split((1, 3, 3), dim=-1)
    gen  = generated_mask(ds_t)
    edep = _only_edep(gen)
    in_energy_cell = gen & ~edep if edep_cell else gen
    cells = [masked_mean(energy, in_energy_cell),
             masked_mean(out_dir, gen),
             masked_mean(out_pos, gen)]
    if edep_cell:
        cells.append(masked_mean(energy, edep))
    if sq.z.shape[-1]:
        cells.append(sq.z.sum() / max(sq.z.numel(), 1))   # 0 if psd_frac leaves the velocity loss no event
    return torch.stack(cells)


def kendall_total(cells: Tensor, lv: Tensor) -> Tensor:
    """Returns ``sum_c (exp(-lv_c) L_c + lv_c)``: each cell times its learned inverse variance, plus its log-variance.

    The ``+ lv_c`` keeps a variance from growing without bound.

    Used for balancing the parts of the loss without choosing weights by hand (``TrainStep.reduce_loss``).
    """
    return (torch.exp(-lv) * cells).sum() + lv.sum()


def with_flow_map(loss: Tensor, l_fm: Tensor | None, log_var: Tensor, fac: float, every: int) -> Tensor:
    """Returns ``loss`` plus the flow-map term; ``l_fm`` is ``L_fm``, or None on a step that does not evaluate it.

    Used for training the velocity and the large solver steps together (``TrainStep._add_flow_map_term``).
    """
    loss = loss + fac * log_var
    if l_fm is None:
        return loss
    return loss + fac * every * torch.exp(-log_var) * l_fm


def generated_mask(ds_t: DataStruct) -> Tensor:
    """Returns the mask of the generated tokens, (B, L, 1) bool: the real ones (``am``) whose loss mask ``m`` is 1.

    Used for training the flow only on what it has to generate (``loss_cells``, ``_mean_over_generated``).
    """
    return ((ds_t.m.full == 1) & (ds_t.am.full == 1)).unsqueeze(-1)


def _only_edep(gen: Tensor) -> Tensor:
    """Returns the mask ``gen`` (B, L, 1) on the E_dep token alone: False on every other token.

    Part of ``loss_cells``.
    """
    edep = torch.zeros_like(gen)
    _F(edep).edep.copy_(_F(gen).edep)
    return edep
