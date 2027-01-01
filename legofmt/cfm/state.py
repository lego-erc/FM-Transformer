"""The state that a solve moves, an event's tokens and its latent, and the field on a batch (``BatchField``).

```
state     s = (x, z)                 x: the tokens (B, L, 7) on the product manifold, z: the edep_ae latent (B, K)

vectors   s + u,  s - u,  c s,  s / c,  s ** p   componentwise; c a scalar, or one factor per event (B, 1)

maps      exp_s(u)  = (exp_x(u.x), z + u.z)
          log_s(e)  = (log_x(e.x), e.z - z)
          proj_s(u) = (proj_x(u.x), u.z)          onto the tangent space at s
          proj_M(s) = (proj_M(x), z)              onto the manifold

field     v(s, t; d)                 ``ProjectModel`` with a batch's masks, token types and species filled in; d is the
                                     step size a flow-map field (step_cond) is told, 0: the instantaneous velocity
```

``z`` is Euclidean: the manifold's maps act on ``x`` alone. A model without a latent carries an empty one (``K = 0``,
``no_latent``), so every step is written once, for models with and without a latent.
"""

from typing import NamedTuple

import torch
from torch import Tensor


class State(NamedTuple):
    """The tokens ``x`` (B, L, 7) and the latent ``z`` (B, K); a state, or a velocity at one."""
    x: Tensor
    z: Tensor

    def __add__(a, b):
        return State(a.x + b.x, a.z + b.z)

    def __sub__(a, b):
        return State(a.x - b.x, a.z - b.z)

    def __rmul__(a, c):
        return State(_over_tokens(c) * a.x, c * a.z)

    def __truediv__(a, c):
        return State(a.x / _over_tokens(c), a.z / c)

    def __pow__(a, p):
        return State(a.x ** p, a.z ** p)

    def float(s) -> "State":
        return State(s.x.float(), s.z.float())

    def at(s, rows: Tensor) -> "State":
        """Returns the state of the events ``rows``.

        Used for solving or training on each part of a batch in its own way (e.g. ``Solvers._solve``).
        """
        return State(s.x[rows], s.z[rows])

    def put(s, rows: Tensor, new: "State") -> "State":
        """Returns the state with the events ``rows`` replaced by ``new``.

        Used for training the flow on steps of different size in one batch (e.g. ``TrainStep._joint_step``).
        """
        return State(s.x.index_copy(0, rows, new.x), s.z.index_copy(0, rows, new.z))


def no_latent(x: Tensor) -> Tensor:
    """Returns the empty latent (B, 0) that a model without a latent carries through its steps.

    Used for running models with and without a deposit per layer through the same code
    (e.g. ``TrainStep._latent_ends``).
    """
    return x.new_zeros(len(x), 0)


def update_generated(s: State, new: State, gen: Tensor) -> State:
    """Returns ``new`` on the generated tokens ``gen`` (B, L, 1) and the latent, ``s`` on every other token.

    Part of ``integrate``.
    """
    return State(torch.where(gen, new.x, s.x), new.z)


class StateManifold(NamedTuple):
    """A wrapper around the product manifold that applies its maps to a ``State``: to ``x`` only, ``z`` is Euclidean."""
    man: object

    def expmap(self, s, u):
        return State(self.man.expmap(s.x, u.x), s.z + u.z)

    def logmap(self, s, e):
        return State(self.man.logmap(s.x, e.x), e.z - s.z)

    def proju(self, s, u):
        return State(self.man.proju(s.x, u.x), u.z)

    def projx(self, s):
        return State(self.man.projx(s.x), s.z)


class BatchField:
    """The field ``v(s, t; d)`` on a batch: wraps ``ProjectModel`` and holds the batch's masks, token types and species.

    So a solver only has to pass it the state and the time.

    Args:
        model:     the field on the manifold (``ProjectModel``, compiled or not).
        mask:      (B, L), 1 on the generated tokens.
        attn_mask: (B, L) bool, False on padding.
        types:     (1, L), each position's type index.
        species:   (B, L, 1), each token's species index.
        layout:    how events of different lengths are run (``bucketing.Pieces``, ``packing.PackedRows``); None: the
            batch as it is.
    """

    def __init__(self, model, mask: Tensor, attn_mask: Tensor, types: Tensor, species: Tensor, layout=None) -> None:
        # contiguous: a cut tensor keeps the strides of the longer batch, and a dynamic graph recompiles for new strides
        self.mask, self.attn_mask = mask.contiguous(), attn_mask.contiguous()
        self.types, self.species  = types.contiguous(), species.contiguous()
        self.model, self.layout   = model, layout

    @property
    def gen(self) -> Tensor:
        """The mask of the generated tokens, (B, L, 1) bool.

        Used for letting the solver move only what is generated, never the conditions (e.g. ``Solvers._integrate``).
        """
        return (self.mask == 1).unsqueeze(-1)

    def __call__(self, s: State, t: Tensor, d: Tensor | None = None) -> State:
        """Evaluates the field at the state ``s`` and the time ``t``, told the step size ``d`` (None: 0).

        ``t`` and ``d`` are scalars or one per event (B, 1). The velocity is a copy: a field compiled with CUDA graphs
        overwrites its output on the next call, and a Runge-Kutta step holds several.

        Used for calling the network the same way for any batch, packed or not (e.g. ``TrainStep._step``,
        ``integrate``).
        """
        batch      = dict(mask=self.mask, attn_mask=self.attn_mask, types=self.types, pdgids=self.species, d=d)
        has_latent = s.z.shape[-1] > 0
        if self.layout is not None:   # never with a latent (``config_checks``)
            v, v_z = self.layout.run(self.model, s.x, t, **batch), s.z
        elif has_latent:
            v, v_z = self.model(s.x, t, z=s.z, **batch)
        else:
            v, v_z = self.model(s.x, t, **batch), s.z   # no latent: s.z is empty, (B, 0)
        return State(v.clone(), v_z.clone())

    def instantaneous(self, s: State, t: Tensor, d: Tensor | None = None) -> State:
        """Evaluates ``v(s, t; 0)``, whatever step ``d`` a solver takes: a wrapper around ``__call__``.

        Used for teaching the flow large steps from the velocity it learned from the data (``_solve_with_teacher``).
        """
        return self(s, t, d=torch.zeros_like(t))

    def velocity(self, x: Tensor, t: Tensor) -> Tensor:
        """Returns the tokens' velocity of a model without a latent, as flow_matching's ``ODESolver`` calls a field.

        A wrapper around ``__call__``, which takes and returns a ``State``.

        Used for leaving likelihoods and older solver methods to a library (``Solvers.log_likelihood``,
        ``odesolver_sample``).
        """
        return self(State(x, no_latent(x)), t).x

    def subset(self, events: Tensor) -> "BatchField":
        """Returns the field on the batch's ``events`` (indices on the CPU).

        Used for teaching the flow large steps without running the whole batch each time (e.g. ``_solve_with_teacher``).
        """
        rows   = upload(events, self.mask.device)
        layout = None if self.layout is None else self.layout.subset(events)
        return BatchField(self.model, self.mask[rows], self.attn_mask[rows], self.types, self.species[rows], layout)


# ---- plumbing --------------------------------------------------------------------------------------------------------

def _over_tokens(c):
    """Shapes a factor per event (B, 1) to scale the event's tokens, (B, 1, 1); a scalar stays as it is.

    Shared by ``State``'s product and quotient.
    """
    is_per_event = torch.is_tensor(c) and c.dim() == 2
    return c.unsqueeze(-1) if is_per_event else c


def upload(t: Tensor, device: torch.device) -> Tensor:
    """Copies the CPU tensor ``t`` to ``device`` without making the CPU wait for the GPU (pinned, non-blocking).

    A plain ``.to(device)`` waits for every kernel queued before it, which costs a training step more than the copy.

    Used for grouping events on the CPU without slowing training or generation down (e.g. ``Solvers._solve``).
    """
    return t.pin_memory().to(device, non_blocking=True) if device.type == "cuda" else t.to(device)
