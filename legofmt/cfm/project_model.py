"""The field on the manifold: ``ProjectModel`` wraps the network (``cfm_trafo_x.py``) between two projections.

```
x_p = proj_M(x)                    the state, onto the manifold
v   = proj_T(x_p, network(x_p))    the network's output, onto the tangent space at x_p
```

Both act on every attended token; padding passes through both as it is. A conditioning token that holds several
values reaches the network as it is too (``struct.restore_wide_cond``): proj_M would normalise its channels 1:4 and 4:7
as if they were directions.

``model_conf.energy_border`` gives the energy ``e`` of the generated outgoing tokens a border:

```
e_b = clamp(e, 0, 1)             what the network sees in the place of e
v_e = (e_b - e) / (1 - t)        the energy's velocity, wherever e is outside [0, 1]
```

The energy's training path runs from a base in [0, 1] to a target in [0, 1], so no path leaves that range. An energy
outside it was put there by a step error, a solver's or the flow-map teacher's, and there the network is trained for
none of its outputs, the directions' velocities included. So the network is evaluated on the border, and the energy
moves on the straight line that reaches the border at t = 1. Its velocity is the same all along that line, which
makes it the mean velocity of a flow-map step of any ``d`` as well.

``Flow`` assigns the wrapper as ``self.model``, which is where the state_dict keys ``model.vf.*`` come from.
"""

import torch
from torch import Tensor, nn

from legofmt.compat import dynamic_shape_attention
from legofmt.data.struct import _F, _M, restore_wide_cond
from legofmt.geometry.product_manifold import ProductManifold
from legofmt.legacy.cfm_trafo_x import pin_per_token

# ``energy_border``: ``1 - t`` is held at this or more. At t = 1 no time is left to reach the border, and rk4's last
# stage and an adaptive solver evaluate the field there.
MIN_TIME_LEFT = 1e-2


def clamp_out_energy(x: Tensor, mask: Tensor) -> Tensor:
    """Returns ``x`` (B, L, in_dim) with the energy of the generated outgoing tokens held in [0, 1].

    ``mask`` is (B, L), 1 on the generated tokens. Every other token and channel is returned as it is.

    Part of ``ProjectModel.forward``, for ``energy_border``.
    """
    e   = _F(x).out_energy
    x_b = x.clone()
    _F(x_b).out_energy.copy_(torch.where(_M(mask).out_p == 1, e.clamp(0.0, 1.0), e))
    return x_b


def return_to_border(v: Tensor, x: Tensor, x_b: Tensor, t: Tensor) -> Tensor:
    """Returns ``v`` with the energy's velocity ``(e_b - e) / (1 - t)`` wherever ``clamp_out_energy`` moved the energy.

    Part of ``ProjectModel.forward``, for ``energy_border``.

    Args:
        v:   (B, L, in_dim), the network's velocity.
        x:   (B, L, in_dim), the state.
        x_b: (B, L, in_dim), the state as the network saw it (``clamp_out_energy``).
        t:   (B or 1, 1), the time.
    """
    gap       = _F(x_b).energy - _F(x).energy                     # e_b - e
    outside   = gap != 0
    time_left = (1 - t).clamp(min=MIN_TIME_LEFT).unsqueeze(-1)    # per event
    v_e       = torch.where(outside, gap / time_left, _F(v).energy)
    return torch.cat((v_e, v[..., 1:]), dim=-1)


class ProjectModel(nn.Module):
    """A wrapper around the network that projects its input onto the manifold and its velocity onto the tangent space.

    The network knows nothing of the manifold: a step along its bare output would take a direction off the sphere.
    """
    no_detach = True   # lego_eval's gradient scripts read and set it; nothing here cuts the graph

    def __init__(self, vf: nn.Module, manifold: ProductManifold, energy_border: bool = False) -> None:
        super().__init__()
        self.vf            = vf
        self.manifold      = manifold
        self.energy_border = energy_border   # model_conf.energy_border (module docstring)

    def forward(
        self,
        x: Tensor,
        t: Tensor,
        mask: Tensor,
        attn_mask: Tensor,
        types: Tensor,
        pdgids: Tensor,
        d: Tensor | None = None,
        z: Tensor | None = None,
        pack: tuple[Tensor, int] | None = None,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """Evaluates the network at ``proj_M(x)`` and projects its velocity onto the tangent space there.

        Used for keeping directions on the sphere, whatever velocity the network predicts (``BatchField``).

        Args:
            x:         (B, L, in_dim), the state.
            t:         the time: a scalar, or one per event (B, 1). Legacy: one per token (B, L).
            mask:      (B, L), 1 on generated tokens.
            attn_mask: (B, L) bool, False on padding.
            types:     (1, L), each position's type index.
            pdgids:    (B, L, 1), each token's species index.
            d:         the step size, shaped like ``t``; None: 0, the instantaneous velocity. Read only by a network
                with ``step_cond``.
            z:         (B, lat_dim), the event's latent (``model_args.lat_dim``); Euclidean, not projected.
            pack:      the events' places in packed rows (``packing.PackedRows``); never with ``z``.

        Returns:
            ``v`` (B, L, in_dim); with ``z`` the pair ``(v, v_z)``, ``v_z`` (B, lat_dim) the latent's velocity.
        """
        x_p, x_seen = self._on_manifold(x, attn_mask)
        if self.energy_border: x_seen = clamp_out_energy(x_seen, mask)             # e_b in the place of e
        t, d = self._times(t, d, mask, attn_mask)

        out    = self.vf(x_seen, mask, attn_mask, types, pdgids, t=t, d=d, z=z, pack=pack)
        v, v_z = (out, None) if z is None else out

        v = torch.where(attn_mask.unsqueeze(-1), self.manifold.proju(x_p, v), v)   # proj_T, but not on padding
        if self.energy_border: v = return_to_border(v, x_p, x_seen, t)             # v_e where e left [0, 1]
        return v if z is None else (v, v_z)

    # ---- plumbing ----------------------------------------------------------------------------------------------------

    def _on_manifold(self, x: Tensor, attn_mask: Tensor) -> tuple[Tensor, Tensor]:
        """Returns ``x_p = proj_M(x)`` and what the network sees of it.

        The network sees ``x_p``, so a conditioning token's filler, which is off the manifold, never reaches it. It sees
        padding, and a conditioning token that holds several values, as they are in ``x``.

        Shared by ``forward`` and ``ProjectModelDirect.forward``.
        """
        x_p    = self.manifold.projx(x)
        x_seen = torch.where(attn_mask.unsqueeze(-1), x_p, x)
        return x_p, restore_wide_cond(x_seen, x)

    _prep_x = _on_manifold   # temporary: legacy/reflow.py still uses the old name

    def _times(self, t: Tensor, d: Tensor | None, mask: Tensor, attn_mask: Tensor) -> tuple[Tensor, Tensor | None]:
        """Returns the time and the step size as the network takes them, (B or 1, 1) each.

        ``d`` is None for a network without ``step_cond``; for one with it, 0 where the caller gave None.

        Part of ``forward``.
        """
        t = torch.atleast_2d(t)
        if not self.vf.step_cond:
            d = None
        elif d is None:
            d = torch.zeros_like(t)
        else:
            d = torch.atleast_2d(d)
        per_token = t.shape[-1] != 1 or (d is not None and d.shape[-1] != 1)
        if per_token: t, d = pin_per_token(t, d, mask, attn_mask)   # legacy
        return t, d


# ---- plumbing --------------------------------------------------------------------------------------------------------

def compiled(module: nn.Module, dynamic: bool, cuda_graphs: bool = False) -> nn.Module:
    """Returns ``module`` compiled, to one graph per batch shape or (``dynamic``) to one for all.

    A wrapper around ``torch.compile`` with two fixes: one graph for all shapes needs a patch of x-transformers
    (``dynamic_shape_attention``), and ROCm gets no CUDA graphs, as their replay segfaults there (libamdhip64, ROCm 7.2
    / torch 2.12). ``cuda_graphs`` asks for them: they record every shape and keep it, so only with few shapes.

    Used for compiling the networks the same way in training and in generation (e.g. ``scripts/train.py``).
    """
    if dynamic:
        dynamic_shape_attention()
    has_graphs = cuda_graphs and not torch.version.hip
    return torch.compile(module, dynamic=dynamic, mode="reduce-overhead" if has_graphs else None)


def uncompiled(module: nn.Module) -> nn.Module:
    """Returns the module underneath a ``torch.compile`` wrapper, or the module itself.

    Used for saving models that load whether or not the run was compiled (e.g. ``scripts/train.py``).
    """
    return getattr(module, "_orig_mod", module)


def is_compiled(module: nn.Module) -> bool:
    """Returns whether ``module`` is a ``torch.compile`` wrapper.

    Used for not compiling a network twice (``Solvers._compile_once``, ``GenerateOut._compile_mult``).
    """
    return hasattr(module, "_orig_mod")
