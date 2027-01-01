"""Solving the flow's ODE ``ds/dt = v(s, t)`` on the product manifold: the steps, and the loop that takes them.

A step takes the state ``s`` (``state.py``) from ``t_a`` to ``t_b = t_a + dt``. The field ``v(s, t; d)`` is told a step
size ``d``, which a flow map (``step_cond``) reads: ``d = 0`` asks for the instantaneous velocity, ``d = dt`` for the
mean velocity over the step.

```
euler      s_b = exp_s(dt v(s, t_a; dt))

midpoint   s_m = exp_s(h v(s, t_a; h)),   h = dt / 2
           s_b = exp_s(dt proj_s v(s_m, t_a + h; 0))

rk4        k1  = v(s, t_a; 0)
           k2  = v(s + dt k1 / 3,           t_a + dt / 3;     0)
           k3  = v(s + dt (k2 - k1 / 3),    t_a + dt 2 / 3;   0)
           k4  = v(s + dt (k1 - k2 + k3),   t_b;              0)
           s_b = proj_M(s + dt (k1 + 3 (k2 + k3) + k4) / 8)
```

``exp_s``, ``proj_s`` (onto the tangent space at ``s``) and ``proj_M`` (onto the manifold) are the manifold's maps on a
state (``state.StateManifold``). The times are scalars, the same for every event, or one per event (B, 1).
"""

import torch
from torch import Tensor

from legofmt.cfm.state import State, StateManifold, update_generated
from legofmt.data.struct import restore_wide_cond


def euler(field, man: StateManifold, s: State, t_a: Tensor, t_b: Tensor) -> State:
    """Takes one Euler step; the field is told the step it takes.

    Used for solving the flow fast, once it has learned to take large steps (``integrate``).
    """
    dt = t_b - t_a
    return man.expmap(s, dt * field(s, t_a, d=dt))


def midpoint(field, man: StateManifold, s: State, t_a: Tensor, t_b: Tensor) -> State:
    """Takes one midpoint step.

    In the half step the field is told ``d = h``. The midpoint velocity is the instantaneous one (``d = 0``) and is
    applied as a full step from ``s`` (``tests/test_midpoint_flow_map.py``). Its ``d = 0`` is passed as a tensor:
    None would be a second dynamo guard, and so a second compiled graph.

    Used for solving the flow when both speed and accuracy count (``integrate``).
    """
    dt  = t_b - t_a
    h   = dt / 2
    s_m = man.expmap(s, h * field(s, t_a, d=h))
    s_m = State(restore_wide_cond(s_m.x, s.x), s_m.z)   # exp_s normalised a token of several conditioning values too
    u   = field(s_m, t_a + h, d=torch.zeros_like(dt))
    return man.expmap(s, dt * man.proju(s, u))


def rk4(field, man: StateManifold, s: State, t_a: Tensor, t_b: Tensor) -> State:
    """Takes one fourth-order Runge-Kutta step.

    torchdiffeq's rk4 (the 3/8 rule) as a projection method: the stages are combined in the ambient space and the
    result is projected onto the manifold. Without the projection the sphere factors drift off the manifold, which
    shortens every later angular step. All stages are instantaneous velocities (no ``d``).

    Used for solving the flow accurately in few steps (``integrate``).
    """
    dt = t_b - t_a
    k1 = field(s, t_a)
    k2 = field(s + dt * k1 / 3,         t_a + dt / 3)
    k3 = field(s + dt * (k2 - k1 / 3),  t_a + dt * 2 / 3)
    k4 = field(s + dt * (k1 - k2 + k3), t_b)
    return man.projx(s + dt * (k1 + 3 * (k2 + k3) + k4) / 8)


STEPS = {"euler": euler, "midpoint": midpoint, "rk4": rk4}


def integrate(field, man: StateManifold, s: State, times, method: str, gen: Tensor,
              return_intermediates: bool = False) -> State:
    """Integrates ``s`` through ``times``; only the generated tokens ``gen`` (B, L, 1) and the latent move.

    Used for generating events, and for teaching the flow to do so in few steps (e.g. ``Solvers._integrate``).

    Args:
        field:                ``field(s, t, d=...) -> State``, the velocity (``state.BatchField``).
        man:                  the manifold's maps on a state.
        s:                    the state at the first time.
        times:                the times to step through, scalars or (B, 1) each.
        method:               a key of ``STEPS``.
        gen:                  the tokens that move.
        return_intermediates: return the state at every time.

    Returns:
        The state at the last time; with ``return_intermediates`` the states at all T times, stacked: (T, B, L, 7)
        and (T, B, K).
    """
    step   = STEPS[method]
    states = [s]
    for t_a, t_b in zip(times[:-1], times[1:]):
        s = update_generated(s, step(field, man, s, t_a, t_b), gen)
        if return_intermediates:
            states.append(s)
    if not return_intermediates:
        return s
    return State(torch.stack([s.x for s in states]), torch.stack([s.z for s in states]))
