"""Solver methods that ``cfm/ode.py`` does not have, kept so older configs still run unchanged: every ``method``
other than ``euler`` / ``midpoint`` / ``rk4`` (e.g. ``dopri5``) is integrated by flow_matching's Euclidean
``ODESolver``, which makes its own steps over [0, 1], or between the times of an explicit ``time_grid``.
"""

from flow_matching.solver import ODESolver
from torch import Tensor

from legofmt.cfm.state import BatchField, State


def odesolver_sample(field: BatchField, s0: State, time_grid: Tensor, step_size: float, method: str,
                     return_intermediates: bool) -> State:
    """Integrates ``s0`` along ``time_grid`` with a method that ``ode.integrate`` does not have, e.g. an adaptive one.

    A wrapper around flow_matching's ``ODESolver``, which moves plain tokens: unpacks the ``State`` and packs it again.

    Used for old configs that generate with such a solver (``Solvers._integrate``).

    Args:
        field:                the field on the batch.
        s0:                   the start.
        time_grid:            the time grid: ``[0, 1]``, or an explicit one.
        step_size:            the step of a fixed-step method.
        method:               a torchdiffeq method.
        return_intermediates: return the state at every grid point.

    Returns:
        The final state, or every grid point's, stacked.

    Raises:
        NotImplementedError: there is a latent (``model_conf.edep_ae``).
    """
    if s0.z.shape[-1]:
        raise NotImplementedError(f"method {method!r} does not integrate the model_conf.edep_ae latent.")
    x = ODESolver(velocity_model=field.velocity).sample(
        x_init=s0.x, time_grid=time_grid, step_size=step_size, method=method,
        return_intermediates=return_intermediates,
    )
    return State(x, x.new_zeros(*x.shape[:-2], 0))
