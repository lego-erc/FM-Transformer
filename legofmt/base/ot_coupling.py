"""The OT coupling of each event's base sample to its data (``model_conf.ot_coupling``; training only).

Each event's base slots are permuted onto its data slots by the assignment that minimises the summed cost

```
cost[i, j] = sum_k d_k(data_i, base_j)**2     k: the token's manifold factors
d_k        = the arc on a sphere, the Euclidean distance otherwise
```

A pair is blocked (1e6 added to its cost) when its two slots differ in pdgid, or exactly one of them is padding.
Within a species an event's base slots are i.i.d., so permuting them leaves the base distribution as it is.

Methods (``ot_coupling``):

```
exact      every event's assignment solved exactly (_assign)
sinkhorn   batches of fewer than _SINKHORN_N outgoing slots (padded) exactly; longer ones by entropic OT rounded to a
           permutation (_sinkhorn_assign): on P4 7-17x faster than the exact solve from ~500 slots, ~1 % of the
           coupling's cost reduction lost (08.12, readout)
```
"""

import torch
from torch import Tensor

from flow_matching.utils.manifolds import Sphere

from legofmt.data.struct import DataStruct, _F

try:
    from torch_linear_assignment import batch_linear_assignment
except ImportError:
    batch_linear_assignment = None
try:  # the CUDA solver without torch-linear-assignment's NaN / infeasibility checks (an .item() each)
    from torch_linear_assignment._triton import batch_linear_assignment as _lap_cuda_unchecked
except ImportError:
    _lap_cuda_unchecked = None


_BLOCKED = 1e6   # added to the cost of a blocked pair
_CPU_N   = 640   # from this many slots an exact assignment is solved on CPU threads when the batch fits two rounds
_POOL    = None  # the CPU threads (_assign_cpu), made on first use

# "sinkhorn" (_sinkhorn_assign; the fastest setting at an unchanged cost gap in a sweep on real P4 batches, 08.12)
_SINKHORN_N = 500                # from this many slots an event is coupled by Sinkhorn instead of exactly
_SK_EPS     = 0.01               # the target epsilon, as a fraction of the batch's mean real cost
_SK_W       = 1.5                # over-relaxation of the potential updates
_SK_SCHED   = (10.0, 0.8)        # eps(it) = target * max(1, init * decay**it)
_SK_TOL     = 3e-3               # stop at this L1 error of the normalised plan's row sums
_SK_BLOCK   = 20                 # iterations per block (compiled on the GPU); the error is checked after each
_SK_MAX_IT  = 2000
_SK_ROUNDS  = 30                 # rounds of mutual-argmax rounding; the rows left are solved exactly
_SK_COMPILED = None              # the compiled block, made on first use


def distance(manifold, a: Tensor, b: Tensor) -> Tensor:
    """Computes ``d_k(a, b)`` of one manifold factor: the arc on a sphere, the Euclidean distance otherwise."""
    if isinstance(manifold, Sphere):
        return torch.acos((a * b).sum(-1).float().clamp(-1 + 1e-6, 1 - 1e-6))
    return (a - b).norm(dim=-1).float()


@torch.compiler.disable   # eager inside the compiled base draw (scripts/train.py): dynamo's trace of _pair_cost fails
def ot_couple(base: Tensor, ds_t: DataStruct, manifold, method: str = "exact") -> Tensor:
    """Permutes each event's base slots onto its data slots by optimal assignment.

    Args:
        base:     (B, L, 7), the base sample.
        ds_t:     the batch; its tokens replace the sample on padding.
        manifold: the token's product manifold.
        method:   ``exact`` or ``sinkhorn`` (module docstring).

    Returns:
        (B, L, 7), ``base`` with each event's outgoing slots permuted.

    Raises:
        RuntimeError: ``torch-linear-assignment`` is not installed.
    """
    require_lap()
    base   = torch.where(ds_t.am.full.unsqueeze(-1), base, ds_t.f.model_in)
    out    = _F(base).out_p                                            # a view: writing it permutes base
    cost   = (
        _pair_cost(ds_t.f.out_cc, out, manifold)
        + _BLOCKED * _blocked(ds_t.am.out_p, ds_t.f.out_pid)
    )
    out[:] = torch.take_along_dim(out, _solve(cost, method).unsqueeze(-1), dim=1)
    return base


def require_lap() -> None:
    """Raises unless ``torch-linear-assignment`` is installed.

    Raises:
        RuntimeError: it is not.
    """
    if batch_linear_assignment is None:
        raise RuntimeError("ot_coupling requires `torch-linear-assignment` (a pixi dependency). "
                           "Install it or set model_conf.ot_coupling=False.")


# ---- plumbing --------------------------------------------------------------------------------------------------------

def _pair_cost(data: Tensor, base: Tensor, manifold) -> Tensor:
    """Computes ``cost[b, i, j] = sum_k d_k(data_i, base_j)**2`` (B, n, n) over the manifold's factors."""
    data_i = data.unsqueeze(2).split(manifold.ambient_dims, dim=-1)   # per factor (B, n, 1, .)
    base_j = base.unsqueeze(1).split(manifold.ambient_dims, dim=-1)   # per factor (B, 1, n, .)
    return sum(distance(mf, a, b) ** 2 for mf, a, b in zip(manifold.manifolds, data_i, base_j))


def _blocked(valid: Tensor, pid: Tensor) -> Tensor:
    """Returns the pairs (B, n, n), bool, whose two slots differ in pdgid, or of which exactly one is padding."""
    return (valid.unsqueeze(2) != valid.unsqueeze(1)) | (pid.unsqueeze(2) != pid.unsqueeze(1))


def _solve(cost: Tensor, method: str) -> Tensor:
    """Returns (B, n), for every data slot the base slot assigned to it: Sinkhorn for ``sinkhorn`` batches of
    ``_SINKHORN_N`` slots or more, else the exact solver."""
    if method == "sinkhorn" and cost.shape[-1] >= _SINKHORN_N:
        return _sinkhorn_assign(cost)
    return _assign(cost)


def _assign(cost: Tensor) -> Tensor:
    """Solves each event's assignment exactly: returns (B, n), for every data slot the base slot assigned to it.

    On CUDA the solver runs without its input checks: the costs here are finite and the matrices square. Large problems
    (n >= _CPU_N) go to SciPy on CPU threads (``_assign_cpu``) when the batch takes at most two rounds of them: the GPU
    solver runs one single-warp program per problem, 3-10x slower than SciPy on a long one-species event (08.12, P4:
    the worst 13312-token batch 2.3 s -> 0.8 s on MI300A, 4-GPU training 7.9 -> 10.2 steps/s); a wide batch of them is
    faster on the GPU, which solves its problems side by side.
    """
    if cost.is_cuda and _lap_cuda_unchecked is not None:
        if cost.shape[-1] >= _CPU_N and cost.shape[0] <= 2 * torch.get_num_threads():
            return _assign_cpu(cost)
        return _lap_cuda_unchecked(cost, validation="off").long()
    return batch_linear_assignment(cost).long()


def _assign_cpu(cost: Tensor) -> Tensor:
    """``_assign`` by SciPy's ``linear_sum_assignment`` (float64), one event per thread of a pool of
    ``torch.get_num_threads()`` threads (it releases the GIL); the result on ``cost``'s device."""
    global _POOL
    from concurrent.futures import ThreadPoolExecutor
    from scipy.optimize import linear_sum_assignment

    if _POOL is None:
        _POOL = ThreadPoolExecutor(torch.get_num_threads())
    cols = _POOL.map(lambda c: torch.from_numpy(linear_sum_assignment(c)[1]), cost.detach().double().cpu().numpy())
    return torch.stack(list(cols)).to(cost.device)


def _sinkhorn_assign(cost: Tensor) -> Tensor:
    """Couples each event by entropic OT and rounds the plan to a permutation; returns (B, n) as ``_assign`` does.

    ```
    P_ij = exp((f_i + g_j - C_ij) / eps)            rows and columns of P summing to 1/n
    f_i <- (1 - w) f_i + w eps (log 1/n - logsumexp_j((g_j - C_ij) / eps))      (g alike, over i)
    eps  = target max(1, 10 * 0.8**it),  target = 0.01 x the mean real cost of the batch
    ```

    C is the cost with each blocked pair at 10x the largest real cost; the iterations stop once eps is at the target
    and the row sums of P are within ``_SK_TOL`` (L1) of 1/n. ``_round_plan`` turns P into a permutation.
    """
    real = cost < _BLOCKED
    C = cost.masked_fill(~real, 10 * float(cost[real].max()))
    target = _SK_EPS * float(cost[real].mean())
    B, n, _ = C.shape
    f, g = C.new_zeros(B, n), C.new_zeros(B, n)
    init, decay = _SK_SCHED
    for it in range(0, _SK_MAX_IT, _SK_BLOCK):
        eps = [target * max(1.0, init * decay ** k) for k in range(it, it + _SK_BLOCK)]
        f, g = _sinkhorn_block(C.is_cuda)(f, g, C, C.new_tensor(eps), -float(torch.log(torch.tensor(float(n)))))
        if eps[-1] > target:
            continue
        logp = (f[:, :, None] + g[:, None, :] - C) / target
        if float((logp.logsumexp(2).exp() - 1.0 / n).abs().sum(1).max()) < _SK_TOL:
            break
    return _round_plan(logp, cost)


def _sinkhorn_iterations(f: Tensor, g: Tensor, C: Tensor, eps: Tensor, log_w: float) -> tuple[Tensor, Tensor]:
    """``_SK_BLOCK`` over-relaxed log-domain Sinkhorn iterations at the epsilons ``eps``; uniform weights e^log_w."""
    for k in range(_SK_BLOCK):
        e = eps[k]
        f = (1 - _SK_W) * f + _SK_W * e * (log_w - torch.logsumexp((g[:, None, :] - C) / e, dim=2))
        g = (1 - _SK_W) * g + _SK_W * e * (log_w - torch.logsumexp((f[:, :, None] - C) / e, dim=1))
    return f, g


def _sinkhorn_block(cuda: bool):
    """The iteration block: compiled (one graph for every batch shape) on the GPU, eager on the CPU."""
    global _SK_COMPILED
    if not cuda:
        return _sinkhorn_iterations
    if _SK_COMPILED is None:
        _SK_COMPILED = torch.compile(_sinkhorn_iterations, dynamic=True)
    return _SK_COMPILED


def _round_plan(logp: Tensor, cost: Tensor) -> Tensor:
    """Rounds plans (B, n, n; log P) to permutations (B, n): in each round a free row takes its best free column of its
    species if that column's best free row is the same row; the rows left after ``_SK_ROUNDS`` rounds are solved
    exactly (SciPy) on their submatrix of ``cost``."""
    from scipy.optimize import linear_sum_assignment

    B, n, _ = logp.shape
    cols = torch.full((B, n), -1, dtype=torch.long, device=logp.device)
    free_r = torch.ones(B, n, dtype=torch.bool, device=logp.device)
    free_c = torch.ones_like(free_r)
    rows = torch.arange(n, device=logp.device)
    allowed = cost < _BLOCKED                                     # within species: the leftovers stay feasible
    for _ in range(_SK_ROUNDS):
        s = logp.masked_fill(~(free_r[:, :, None] & free_c[:, None, :] & allowed), float("-inf"))
        best_c, best_r = s.argmax(2), s.argmax(1)
        take = free_r & (best_r.gather(1, best_c) == rows)
        cols = torch.where(take, best_c, cols)
        free_r &= ~take
        free_c &= ~(torch.zeros_like(cols).scatter_add_(1, best_c, take.long()) > 0)
        if not free_r.any():
            return cols
    for e in range(B):
        r, c = free_r[e].nonzero().squeeze(1), free_c[e].nonzero().squeeze(1)
        if len(r):
            _, k = linear_sum_assignment(cost[e][r][:, c].double().cpu().numpy())
            cols[e, r] = c[torch.from_numpy(k).to(c.device)]
    return cols
