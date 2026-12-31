"""Linear assignment on a batch of cost matrices: ``ot_coupling.py`` asks which base slot each data slot takes.

```
exact       the cheapest permutation of each event
              on the GPU: all events side by side, one block of GPU threads each
              a batch of few long events (from CPU_N slots on): by SciPy, one CPU thread each. An exact solver is
              sequential within an event, so a long one needs a fast thread
sinkhorn    nearly the cheapest one: it saves ~99 % of what the exact one saves over leaving the slots as they are
              events of fewer than SINKHORN_N slots: as exact
              longer ones: by entropic OT (the function ``sinkhorn``), rounded to a permutation (``round_plan``). It
              updates all rows at once, which is what the GPU is good at
```
"""

import functools
from concurrent.futures import ThreadPoolExecutor

import torch
from torch import Tensor

try:
    from torch_linear_assignment import batch_linear_assignment
except ImportError:   # training with ot_coupling needs it (require_lap)
    batch_linear_assignment = None
try:   # the CUDA solver without its checks for NaN and infeasible problems, a host-device sync each
    from torch_linear_assignment._triton import batch_linear_assignment as _lap_cuda_unchecked
except ImportError:
    _lap_cuda_unchecked = None

BLOCKED    = 1e6      # added to the cost of a pair that must not be assigned
CPU_N      = 640      # exact: a batch of few events goes to the CPU from this many slots on
SINKHORN_N = 500      # sinkhorn: an event of fewer slots is solved exactly

EPS         = 0.01    # eps_final, in units of the mean cost
START       = 10.0    # eps begins at START eps_final ...
DECAY       = 0.8     # ... and shrinks by this factor per update
OVER_RELAX  = 1.5     # w
TOLERANCE   = 3e-3    # the updates stop at this L1 error of the row sums ...
MAX_STEPS   = 2000    # ... or after this many
CHECK_EVERY = 20      # the updates between two checks of the row sums; on the GPU one compiled graph runs them
ROUNDS      = 30      # of _pair_mutual_best


def require_lap() -> None:
    """Raises a RuntimeError unless ``torch-linear-assignment`` is installed.

    Used for noticing a missing package before the flow trains (e.g. ``LEGOLtng.on_fit_start``).
    """
    if batch_linear_assignment is None:
        raise RuntimeError("ot_coupling requires `torch-linear-assignment` (a pixi dependency). "
                           "Install it or set model_conf.ot_coupling=False.")


def assign(cost: Tensor, method: str = "exact") -> Tensor:
    """Picks the solver that ``method`` names; returns the column assigned to each row of ``cost`` (B, n, n), (B, n).

    "exact" is ``assign_exactly``: the lowest total cost, every row with a column of its own. "sinkhorn" is the same for
    events of fewer than SINKHORN_N slots; longer ones go to ``sinkhorn`` and ``round_plan``, which come close to the
    lowest cost and are faster there.

    Used for choosing which noise each particle starts from, so that the flow's paths are short (``ot_couple``).
    """
    if method == "sinkhorn" and cost.shape[-1] >= SINKHORN_N:
        return round_plan(sinkhorn(cost), cost)
    return assign_exactly(cost)


# ---- exact -----------------------------------------------------------------------------------------------------------

def assign_exactly(cost: Tensor) -> Tensor:
    """Solves each event's assignment exactly, by the fastest solver for the batch: the column of every row, (B, n).

    A wrapper around ``torch-linear-assignment``'s solvers, one for the CPU and one for the GPU, and SciPy's, which
    takes a GPU batch of few long events (``assign_in_threads``).

    Used for exact assignments that take little time for any batch, as no solver is the fastest for all (``assign``).
    """
    B, n, _ = cost.shape
    if not cost.is_cuda or _lap_cuda_unchecked is None:
        require_lap()
        return batch_linear_assignment(cost).long()
    few_long_events = n >= CPU_N and B <= 2 * torch.get_num_threads()
    if few_long_events:
        return assign_in_threads(cost)
    return _lap_cuda_unchecked(cost, validation="off").long()   # the costs are finite and the matrices square


def assign_in_threads(cost: Tensor) -> Tensor:
    """Solves each event's assignment by SciPy, the events side by side in threads: the column of every row, (B, n).

    A wrapper around ``_scipy_assign``, which takes one event: gives every event a thread, and they run at the same time
    because SciPy frees the GIL. The costs are passed in float64.

    Used for pairing a few long events of a GPU batch with noise, faster than the GPU can (``assign_exactly``).
    """
    cols = _thread_pool().map(_scipy_assign, cost.detach().double().cpu())
    return torch.stack(list(cols)).to(cost.device)


# ---- sinkhorn --------------------------------------------------------------------------------------------------------

def sinkhorn(cost: Tensor) -> Tensor:
    """Computes each event's transport plan ``P`` by Sinkhorn's algorithm: returns ``log P`` (B, n, n).

    ``P`` is the plan of entropic OT: it spreads each row over the columns, the more the larger ``eps`` is. The
    algorithm updates one potential per row, ``f``, and one per column, ``g``, in turn (``_sinkhorn_steps``):

    ```
    P_ij = exp((f_i + g_j - C_ij) / eps)                             each row and each column of P sums to m = 1 / n
    f_i <- (1 - w) f_i + w eps (log m - logsumexp_j((g_j - C_ij) / eps))   g_j alike, over i;   w = OVER_RELAX
    eps  = eps_final max(1, START DECAY**k)   at update k,   eps_final = EPS x the batch's mean cost
    ```

    ``C`` is the cost, a blocked pair at 10x the largest allowed one; the mean is over the allowed pairs. The larger
    ``eps`` at the start and the over-relaxation ``w > 1`` make the updates converge faster. They stop once the row sums
    of ``P`` are within TOLERANCE (L1) of ``m``, or after MAX_STEPS.

    Used for pairing long events with noise faster than an exact solver can (``assign``).
    """
    n            = cost.shape[-1]
    allowed      = cost < BLOCKED
    allowed_cost = cost[allowed]
    C            = torch.where(allowed, cost, 10 * allowed_cost.max())

    k         = torch.arange(MAX_STEPS, dtype=torch.float64)
    annealing = (START * DECAY ** k).clamp(min=1)
    eps_final = EPS * allowed_cost.mean().item()
    eps       = eps_final * annealing

    log_m       = -torch.log(torch.tensor(float(n))).item()
    f = g       = C.new_zeros(C.shape[:2])
    run_updates = _compiled_steps() if C.is_cuda else _sinkhorn_steps
    for next_eps in eps.split(CHECK_EVERY):
        f, g     = run_updates(f, g, C, next_eps.to(C), log_m)
        log_p    = (f.unsqueeze(2) + g.unsqueeze(1) - C) / eps_final   # eps is down to it before the first check
        row_sums = torch.exp(torch.logsumexp(log_p, dim=2))
        error    = torch.abs(row_sums - 1 / n).sum(1)
        if error.max() < TOLERANCE:
            break
    return log_p


def _sinkhorn_steps(f: Tensor, g: Tensor, C: Tensor, eps: Tensor, log_m: float) -> tuple[Tensor, Tensor]:
    """Runs the next CHECK_EVERY updates of ``sinkhorn``, which has the formulas.

    Separate only so that it can be compiled for the GPU.
    """
    w = OVER_RELAX
    for k in range(CHECK_EVERY):
        e = eps[k]
        f = (1 - w) * f + w * e * (log_m - torch.logsumexp((g.unsqueeze(1) - C) / e, dim=2))
        g = (1 - w) * g + w * e * (log_m - torch.logsumexp((f.unsqueeze(2) - C) / e, dim=1))
    return f, g


def round_plan(log_p: Tensor, cost: Tensor) -> Tensor:
    """Rounds the plans ``log_p`` (B, n, n) to permutations (B, n) without a blocked pair.

    First every row and column that are each other's likeliest partner are paired, in rounds. The rows left after
    ROUNDS rounds are solved exactly among the columns left.

    Used for starting each particle from one noise sample of its own, not from a mix of several (``assign``).
    """
    col_of_row, free_row, free_col = _pair_mutual_best(log_p, allowed=cost < BLOCKED)
    if not free_row.any():
        return col_of_row
    for b in range(len(cost)):
        rows_left = free_row[b].nonzero().squeeze(1)
        cols_left = free_col[b].nonzero().squeeze(1)
        cost_left = cost[b][rows_left][:, cols_left]
        taken     = _scipy_assign(cost_left.double().cpu())
        col_of_row[b, rows_left] = cols_left[taken.to(cols_left.device)]
    return col_of_row


def _pair_mutual_best(log_p: Tensor, allowed: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Pairs, in up to ROUNDS rounds, the free rows and columns that are each other's likeliest allowed partner.

    The first step of ``round_plan``.

    Returns:
        ``(col_of_row, free_row, free_col)``, (B, n) each: the column of each row, -1 for a row that is still free,
        and which rows and columns are.
    """
    B, n, _    = log_p.shape
    log_p      = log_p + 1e-5 * torch.eye(n, device=log_p.device)   # breaks the ties: padding slots are all alike
    index      = torch.arange(n, device=log_p.device)
    col_of_row = torch.full((B, n), -1, device=log_p.device)
    free_row   = torch.ones(B, n, dtype=torch.bool, device=log_p.device)
    free_col   = torch.ones_like(free_row)
    for _ in range(ROUNDS):
        free_pair     = free_row.unsqueeze(2) & free_col.unsqueeze(1) & allowed
        left          = torch.where(free_pair, log_p, -torch.inf)
        best_col      = left.argmax(2)
        best_row      = left.argmax(1)
        row_is_mutual = best_row.gather(1, best_col) == index
        col_is_mutual = best_col.gather(1, best_row) == index
        row_paired    = free_row & row_is_mutual
        col_paired    = free_col & col_is_mutual
        col_of_row    = torch.where(row_paired, best_col, col_of_row)
        free_row      = free_row & ~row_paired
        free_col      = free_col & ~col_paired
        if not free_row.any():
            break
    return col_of_row, free_row, free_col


# ---- plumbing --------------------------------------------------------------------------------------------------------

def _scipy_assign(cost: Tensor) -> Tensor:
    """Solves one event's assignment on the CPU: returns the column of every row of ``cost`` (n, n).

    Wraps SciPy's ``linear_sum_assignment`` for torch tensors. Shared by ``assign_in_threads`` and ``round_plan``.
    """
    from scipy.optimize import linear_sum_assignment   # slow to import, and only large events need it
    _rows, cols = linear_sum_assignment(cost.numpy())
    return torch.from_numpy(cols)


@functools.cache
def _thread_pool() -> ThreadPoolExecutor:
    """Returns the thread pool of ``assign_in_threads``. Cached, so that it is made only once."""
    return ThreadPoolExecutor(torch.get_num_threads())


@functools.cache
def _compiled_steps():
    """Returns ``_sinkhorn_steps`` compiled to one graph that serves every batch shape.

    Part of ``sinkhorn``. Cached, so that it is compiled only once.
    """
    return torch.compile(_sinkhorn_steps, dynamic=True)
