"""Generated against true events, one batch at a time: kinematics, event summaries, E_dep and its layers.

```
particle   every outgoing particle as (mom theta, mom phi, energy, pos theta, pos phi)
summary    per event the mean and std of those five, over its e-, its e+ and its gamma separately, and E_dep
both       standardised by the pooled mean / std (standardize), then
             MMD   unbiased, Gaussian kernel exp(-|x - y|**2 / bw), bw = the median squared distance (compute_mmd;
                   mmd2_paired where row i of both sets shares its conditions)
             W1    per feature, mean |sort(x) - sort(y)| at equal N (w1_per_feature)
E_dep      per incoming species: W1, and the generated / true mean on the events with at least two outgoing
           particles (edep_by_species)
layers     the edep_ae decoder's E_dep layers against the true ones (edep_layer_metrics)
```

The metrics have three limits. First, ``standardize`` takes the mean and std, and ``compute_mmd`` the bandwidth, from
the true and the generated events together, so the numbers of two runs cannot be compared; with ``val_conf.val_data``
they come from the true events alone, and the numbers can. Second, without ``val_data`` the MMD comes out too small, and
0 for small errors: row i of both sets has the same conditions there too, but ``compute_mmd`` does not leave the pair
out. Third, the event summary pools the incoming species and covers only outgoing e-/e+/gamma, not the nucleons and
pions of a hadronic event, which is why ``edep_by_species`` exists.

The MMD, the W1 and the event summary exist in lego-eval too (metrics.py, summary.py): it imports legofmt, which
therefore cannot import it.
"""

import torch
import torch.nn.functional as F
from torch import Tensor

from legofmt.geometry.geom_trafos import GeomTrafos
from legofmt.numerics import masked_mean

_GEOM = GeomTrafos()

KIN_NAMES = ["mom_theta", "mom_phi", "energy", "pos_theta", "pos_phi"]

# The incoming species ``edep_by_species`` splits E_dep by, with their log tags. A species that is not listed, or not in
# the batch, is not logged.
SPECIES_TAGS = {11: "em", -11: "ep", 22: "g", 2212: "p", 2112: "n",
                211: "pip", -211: "pim"}

_SUMMARY_SPECIES = (11, -11, 22)   # the outgoing species the event summary covers
MAX_ROWS         = 2000            # the rows of a set that the MMDs compare, at most

SUMMARY_FEATURE_NAMES = [
    f"{SPECIES_TAGS[pid]}_{k}_{stat}"
    for pid in _SUMMARY_SPECIES
    for stat in ("mean", "std")
    for k in KIN_NAMES
] + ["E_dep"]

# The prefixes of ``edep_by_species``'s keys. Which of those keys a rank logs depends on the species and the
# multiplicities in its own batch, so they must never be logged with sync_dist: the ranks would issue different numbers
# of collectives and NCCL would deadlock.
UNSYNCED_PREFIXES = ("val/w1_edep/", "val/edep_ratio_multi/")


def particle_kinematics(particles: Tensor) -> Tensor:
    """Returns the five kinematic features (``KIN_NAMES``) of every particle, (..., 5): the directions as angles.

    ``particles`` (..., 7) are the channels ``[e, mom (3), pos (3)]`` (``_F.out_cc``).

    Used for comparing generated particles with true ones by numbers that are easy to read (e.g. ``event_summary``).
    """
    e, mom, pos = particles.split((1, 3, 3), dim=-1)
    mom_sph = _GEOM.to_sph(F.normalize(mom, dim=-1, eps=1e-8))
    pos_sph = _GEOM.to_sph(F.normalize(pos, dim=-1, eps=1e-8))
    return torch.cat((mom_sph, e, pos_sph), dim=-1)


def event_summary(particles: Tensor, pdgid: Tensor, active: Tensor, e_dep: Tensor) -> Tensor:
    """Returns each event's summary, (B, 31): the kinematics' mean and std per ``_SUMMARY_SPECIES``, then E_dep.

    The mean and std run over the event's ``active`` particles of that species; a species the event lacks gives zeros.
    The features are in the order of ``SUMMARY_FEATURE_NAMES``; ``particles`` as in ``particle_kinematics``.

    Used for checking that whole events look like true ones, not only their single particles (``_token_metrics``).
    """
    of_species = pdgid.unsqueeze(-1) == pdgid.new_tensor(_SUMMARY_SPECIES)   # (B, L, S)
    counted    = (of_species & active.unsqueeze(-1)).unsqueeze(-1)           # (B, L, S, 1)
    kin        = particle_kinematics(particles).unsqueeze(2)                 # (B, L, 1, F)
    mean       = masked_mean(kin, counted, dim=1)                            # (B, S, F)
    var        = masked_mean((kin - mean.unsqueeze(1)) ** 2, counted, dim=1)
    moments    = torch.stack((mean, torch.sqrt(var)), dim=2)                 # (B, S, 2, F)
    return torch.cat((moments.flatten(1), e_dep.unsqueeze(-1)), dim=-1)


def standardize(a: Tensor, b: Tensor, by: Tensor | None = None) -> tuple[Tensor, Tensor]:
    """Standardises both sets by the mean and std of ``by``, by default of both pooled.

    Pooled, a model whose samples are too wide raises the std and so lowers its own W1, and every call has its own
    normaliser; ``val_data`` standardises by the true set.

    Used for validation metrics in which every feature counts the same, whatever its unit (``_compare``).
    """
    anchor = torch.cat((a, b), dim=0) if by is None else by
    mu     = anchor.mean(0)
    sigma  = anchor.std(0).clamp(min=1e-8)
    return (a - mu) / sigma, (b - mu) / sigma


def compute_mmd(X: Tensor, Y: Tensor) -> Tensor:
    """Returns the MMD of two sets under a Gaussian kernel: the root of the unbiased MMD**2, held at 0 or above.

    ```
    MMD**2 = mean_{i != j} k(x_i, x_j) + mean_{i != j} k(y_i, y_j) - 2 mean_{i, j} k(x_i, y_j)
    k(a, b) = exp(-|a - b|**2 / bw),   bw = the median squared distance within the pooled sets
    ```

    Each set is subsampled to ``MAX_ROWS`` rows, which bounds the kernel matrices.

    Used for one number that tells how far generated events are from true ones (``_compare``).
    """
    X, Y = _subsample(X), _subsample(Y)
    k    = _gaussian_kernel(_median_sq_distance(torch.cat((X, Y))))
    mmd2 = _off_diagonal(k(X, X)).mean() + _off_diagonal(k(Y, Y)).mean() - 2 * k(X, Y).mean()
    return torch.sqrt(mmd2.clamp(min=0))


def mmd2_paired(X: Tensor, Y: Tensor) -> Tensor:
    """Returns the unbiased MMD**2 of generated ``X`` and true ``Y``, whose rows i have the same conditions.

    It can be negative.

    ```
    MMD**2 = mean_{i != j} [k(x_i, x_j) + k(y_i, y_j) - 2 k(x_i, y_j)]
    k(a, b) = exp(-|a - b|**2 / bw),   bw = the median squared distance within Y
    ```

    The cross term leaves the pairs (i, i) out too: ``x_i`` shares ``y_i``'s conditions, so with them MMD**2 would be
    too small by ``2 Delta / n``, ``Delta = mean_i k(x_i, y_i) - mean_{i != j} k(x_i, y_j)``. One random subset of
    ``MAX_ROWS`` rows serves both sets, so that the pairs stay aligned.

    Used for comparing runs with each other, by their distance to the same true events (``_compare``).
    """
    keep = torch.randperm(X.shape[0], device=X.device)[:MAX_ROWS]
    X, Y = X[keep], Y[keep]
    k    = _gaussian_kernel(_median_sq_distance(Y))
    return _off_diagonal(k(X, X) + k(Y, Y) - 2 * k(X, Y)).mean()


def w1_per_feature(X: Tensor, Y: Tensor) -> Tensor:
    """Returns the 1-Wasserstein distance per feature of two sets of equal size.

    Used for seeing which quantity the flow gets wrong, such as an angle or an energy (e.g. ``_compare``).
    """
    return torch.abs(X.sort(0).values - Y.sort(0).values).mean(0)


def edep_by_species(made: Tensor, true: Tensor, pdgid_in: Tensor, n_out: Tensor) -> dict:
    """Computes the accuracy of the E_dep token, split by incoming species.

    ```
    val/w1_edep/<tag>            W1 between the generated and the true E_dep tokens
    val/edep_ratio_multi/<tag>   the generated / true mean on the events with n_out >= 2, given at least 32 of them
    ```

    The second is a ratio, not a W1, so that it tells whether the tokens come out too large or too small. It is a ratio
    of tokens; only on the linear scale (legacy, no ``edep_log_min``) is that the ratio of the deposits too.

    Used for finding errors in the deposit that only some incoming species have (``_token_metrics``).

    Args:
        made:     (B,), the generated E_dep tokens.
        true:     (B,), the true ones.
        pdgid_in: (B,), the incoming pdgids.
        n_out:    (B,), each event's number of outgoing particles.

    Returns:
        The metrics by log name, for the incoming species of ``SPECIES_TAGS`` that the batch holds.
    """
    out = {}
    for pid, tag in SPECIES_TAGS.items():
        own = pdgid_in == pid
        if not bool(own.any()):
            continue
        out[f"val/w1_edep/{tag}"] = w1_per_feature(made[own], true[own])
        multi = own & (n_out >= 2)
        if int(multi.sum()) >= 32:   # enough events for a mean
            out[f"val/edep_ratio_multi/{tag}"] = made[multi].mean() / true[multi].mean().clamp(min=1e-8)
    return out


def edep_layer_metrics(made: Tensor, true: Tensor) -> dict:
    """Compares the E_dep layers the ``model_conf.edep_ae`` decoder generates with the true ones.

    ```
    val/layers/mean_ratio    the median over the layers of a layer's generated / true mean deposit
    val/layers/sd_ratio      the median over the layers of a layer's generated / true std of the deposit
    val/layers/depth_ratio   the generated / true mean_depth (the depth counted in layers)
    ```

    The medians run over the layers with a true deposit.

    Used for checking that the deposit is spread over the layers as in the data (``_token_metrics``).

    Args:
        made: (B, n_layers), the generated E_dep layers [MeV].
        true: (B, n_layers), the true ones.
    """
    has_deposit = true.mean(0) > 0
    mean_ratio  = made.mean(0) / true.mean(0)
    sd_ratio    = made.std(0) / true.std(0).clamp(min=1e-12)
    return {
        "val/layers/mean_ratio": mean_ratio[has_deposit].median(),
        "val/layers/sd_ratio": sd_ratio[has_deposit].median(),
        "val/layers/depth_ratio": mean_depth(made) / mean_depth(true),
    }


def mean_depth(E: Tensor) -> Tensor:
    """Returns the energy-weighted depth ``sum_l l E_l / sum_l E_l`` of the layers ``E`` (B, n_layers).

    It is averaged over the events with a deposit; ``l`` is a layer's number, from 0.

    Used for seeing whether generated events deposit their energy at the right depth (``edep_layer_metrics``).
    """
    l     = torch.arange(E.shape[1], device=E.device, dtype=E.dtype)
    total = E.sum(1)
    depth = (E * l).sum(1) / total.clamp(min=1e-12)
    return depth[total > 0].mean()


# ---- plumbing --------------------------------------------------------------------------------------------------------

def _subsample(a: Tensor) -> Tensor:
    """Returns at most ``MAX_ROWS`` rows of ``a``, a random subset when it has more.

    Bounds the memory of the MMD, which compares every pair of rows. Shared by ``compute_mmd`` and
    ``_median_sq_distance``.
    """
    if len(a) <= MAX_ROWS:
        return a
    return a[torch.randperm(len(a), device=a.device)[:MAX_ROWS]]


def _gaussian_kernel(bw: Tensor):
    """Returns the kernel ``k(a, b) = exp(-|a - b|**2 / bw)`` of two sets, a row per element of ``a``.

    Shared by ``compute_mmd`` and ``mmd2_paired``.
    """
    return lambda a, b: torch.exp(-torch.cdist(a, b) ** 2 / bw)


def _median_sq_distance(c: Tensor) -> Tensor:
    """Returns the kernel's bandwidth: the median squared distance within ``c`` (subsampled).

    Shared by ``compute_mmd`` and ``mmd2_paired``.
    """
    c = _subsample(c)
    return _off_diagonal(torch.cdist(c, c) ** 2).median().clamp(min=1e-8)


def _off_diagonal(K: Tensor) -> Tensor:
    """Returns the entries of the square matrix ``K`` off its diagonal: every pair but an element with itself.

    Shared by ``compute_mmd``, ``mmd2_paired`` and ``_median_sq_distance``.
    """
    return K[~torch.eye(len(K), dtype=torch.bool, device=K.device)]
