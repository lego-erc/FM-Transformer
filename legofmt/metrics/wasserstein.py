"""The Wasserstein metric: how far the generated events are from the true ones.

The unit is the distance between two halves of the true events:

```
u(E)       = 1 - ln(E / cut) / ln(E_in / cut), held in [0, 1]         0: all of E_in, 1: at the test set's cutoff
particle   x = (u(E), u(E_dep), direction, exit position)             direction, position: unit vectors in the beam's
                                                                      frame, divided by pi
W          per E_in decade: W1 of u(E_dep); per species with >= WASS_WMIN true particles there: W1 of u(E),
           SW2 (sliced W2) of the direction and of the exit position (these are "final"), and SW2 of the whole x
           ("joint")
W_null     W(true half, other true half), the mean over WASS_NNULL splits
excess     (W(generated half, other true half) - W_null) / W_null, for each of WASS_WSPLIT splits:
           the mean over a decade's distances, then over the decades
```

The excess depends on the number of events scored, as W_null shrinks like 1/sqrt(n): two numbers can be compared only
on the same test set, scored whole.
"""

import functools
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor

WASS_SPECIES = (22, 11, -11, 2112, 2212, 211, -211)   # each scored on its own; no other species is
WASS_WMIN    = 2000                                   # the true particles a species needs in a decade
WASS_NNULL   = 40                                     # the splits behind W_null
WASS_WSPLIT  = 4                                      # the splits a model is scored on
WASS_NPROJ   = 128                                    # the directions a sliced W2 projects on


class Features(NamedTuple):
    """Holds events as the Wasserstein metric compares them: two tensors over the events, three over the particles."""
    edep:    Tensor   # (B,)    u(E_dep)
    decade:  Tensor   # (B,)    the E_in decade: 0 below 100 cut, 1 below 1000 cut, ..; n_dec - 1 holds all above
    event:   Tensor   # (N,)    the particle's event
    species: Tensor   # (N,)    its index in WASS_SPECIES; len(WASS_SPECIES): any other species
    x:       Tensor   # (N, 8)  u(E), u(E_dep) of its event, direction, exit position


class Distances(NamedTuple):
    """The distances between two sets of events, per E_in decade (D); NaN where the true events do not support one.

    ``_distances`` gives them per split too, (S, D, ...).
    """
    edep:      Tensor   # (D, 1)            W1 of u(E_dep)
    energy:    Tensor   # (D, n_species)    W1 of u(E), of the species in WASS_SPECIES
    direction: Tensor   # (D, n_species)    SW2 of the direction
    position:  Tensor   # (D, n_species)    SW2 of the exit position
    joint:     Tensor   # (D, n_species)    SW2 of the whole x


def log_scaled_energy(E: Tensor, E_in: Tensor, cut: float) -> Tensor:
    """Converts the energy ``E`` [MeV] to the log scale ``u(E)``, from 0 at ``E_in`` to 1 at the cutoff ``cut``.

    Above ``E_in`` it is 0, below the cutoff 1.

    Used for a validation metric in which low energies count as much as high ones (``wass_features``).
    """
    u = 1 - torch.log(E.clamp(min=1e-30) / cut) / torch.log(E_in / cut)
    return u.clamp(0, 1).float()


def wass_features(e_in, edep, beam, e_out, mom, pos, pid_out, active, cut: float, n_dec: int) -> Features:
    """Returns a batch's events as the Wasserstein metric compares them (``Features``).

    Used for comparing events of all incoming energies and directions in one metric (``TestSetMetrics``).

    Args:
        e_in, edep: (B,), the incoming energy and E_dep [MeV].
        beam:       (B, 3), the incoming direction, a unit vector.
        e_out:      (B, K), the outgoing energies [MeV].
        mom, pos:   (B, K, 3), the outgoing momentum and exit position directions.
        pid_out:    (B, K), the outgoing pdgids.
        active:     (B, K), the outgoing particles.
        cut, n_dec: the test set's cutoff [MeV] and number of E_in decades.
    """
    rows      = torch.arange(len(e_in), device=e_in.device).unsqueeze(-1)
    event     = rows.expand_as(active)[active]   # of each outgoing particle
    decade    = torch.floor(torch.log10(e_in / cut)) - 1
    u_edep    = log_scaled_energy(edep, e_in, cut)
    u_out     = log_scaled_energy(e_out, e_in.unsqueeze(-1), cut)
    frame     = _beam_frame(beam)
    direction = _in_frame(mom, frame) / torch.pi   # 1 / pi: the weight against the energies in the joint distance
    position  = _in_frame(pos, frame) / torch.pi
    return Features(
        edep    = u_edep,
        decade  = decade.clamp(0, n_dec - 1).to(torch.int8),
        event   = event.to(torch.int32),
        species = _species_index(pid_out[active]).to(torch.int8),
        x       = torch.cat((u_out[active].unsqueeze(-1), u_edep[event].unsqueeze(-1),
                             direction[active], position[active]), dim=-1),
    )


def wass_null(T: Features, sel: Tensor, n_dec: int) -> Distances:
    """Returns W_null: the distances between two halves of the true events ``sel``, averaged over the splits.

    A wrapper around ``_distances`` that gives it the true events as both sets. ``sel`` is (B,) bool, ``n_dec`` the
    number of E_in decades.

    Used for knowing how far from the true events even a perfect flow would be (``TestSetMetrics``).
    """
    W = _distances(T, T, sel, n_dec, WASS_NNULL)
    return Distances(*(w.nanmean(0) for w in W))


def wass_excess(G: Features, T: Features, sel: Tensor, n_dec: int, W_null: Distances) -> tuple[Tensor, Tensor]:
    """Returns how much farther the generated ``G`` are from the true ``T`` than two halves of ``T`` from each other.

    As a share: ``(W - W_null) / W_null`` on the events ``sel``, averaged over a decade's distances, then over the
    decades; ``W_null`` is ``wass_null(T, sel, n_dec)``. ``G`` and ``T`` hold the same events in one order: G's event i
    is made on T's event i's conditions.

    Used for judging how good a flow is, on a scale where a perfect one scores 0 (``TestSetMetrics``).

    Returns:
        ``(final, joint)``, (WASS_WSPLIT,) each, a number per split: from the distances of single features, and from
        those of the whole ``x``; 0 where no decade has a distance, NaN if a generated event holds NaN.
    """
    W      = _distances(G, T, sel, n_dec, WASS_WSPLIT)
    excess = Distances(*(torch.where(null > 0, (w - null) / null, torch.nan) for w, null in zip(W, W_null)))
    one_feature = torch.cat((excess.edep, excess.energy, excess.direction, excess.position), dim=-1)
    final, joint = _mean_of_decades(one_feature), _mean_of_decades(excess.joint)
    holds_nan    = G.edep[sel].isnan().any() | G.x[sel[G.event]].isnan().any()   # the means leave its distances out
    return torch.where(holds_nan, torch.nan, final), torch.where(holds_nan, torch.nan, joint)


def _mean_of_decades(excess: Tensor) -> Tensor:
    """Returns the mean over the decades of each one's mean, NaN left out: (S, n_dec, n) -> (S,); 0 if all are NaN.

    Part of ``wass_excess``.
    """
    of_decade = excess.nanmean(-1)
    return of_decade.nanmean(-1).nan_to_num(0.0)


def _distances(G: Features, T: Features, sel: Tensor, n_dec: int, n_splits: int) -> Distances:
    """Returns the distances between one half of G's events ``sel`` and the other half of T's, per split.

    Every event and particle counts in its true event's decade. A decade scores the species of which its true events
    have at least WASS_WMIN particles.

    Shared by ``wass_null`` and ``wass_excess``.
    """
    is_scored = _particle_counts(T, sel, n_dec) >= WASS_WMIN
    scored    = [species.nonzero().flatten().tolist() for species in is_scored]   # by decade
    splits    = []
    for s in range(n_splits):
        half_g, half_t = _halves(sel, s)
        decades        = []
        for d in range(n_dec):
            in_decade = T.decade == d
            decades.append(_decade_distances(G, half_g & in_decade, T, half_t & in_decade, scored[d]))
        splits.append(_stacked(decades))
    return _stacked(splits)


def _decade_distances(G: Features, events_g: Tensor, T: Features, events_t: Tensor, scored: list[int]) -> Distances:
    """Returns the distances (float64) between G's events ``events_g`` and T's events ``events_t``, (B,) bool each.

    The per-species ones are NaN for a species that is not ``scored``.

    Part of ``_distances``.
    """
    edep = _w1(G.edep[events_g], T.edep[events_t]).double().unsqueeze(0)
    # a row per distance, NaN until a scored species is written
    energy, direction, position, joint = edep.new_full((4, len(WASS_SPECIES)), torch.nan)
    particles_g, particles_t = events_g[G.event], events_t[T.event]
    for i in scored:
        x_g = G.x[particles_g & (G.species == i)]
        x_t = T.x[particles_t & (T.species == i)]
        u_g, _, dir_g, pos_g = x_g.split((1, 1, 3, 3), dim=-1)
        u_t, _, dir_t, pos_t = x_t.split((1, 1, 3, 3), dim=-1)
        energy[i]    = _w1(u_g, u_t)
        direction[i] = _sw2(dir_g, dir_t)
        position[i]  = _sw2(pos_g, pos_t)
        joint[i]     = _sw2(x_g, x_t)
    return Distances(edep, energy, direction, position, joint)


def _w1(x: Tensor, y: Tensor) -> Tensor:
    """Returns the W1 of two samples of one number, (n,) or (n, 1): the mean distance between their quantiles.

    Used for telling how far the generated energies are from the true ones (``_decade_distances``).
    """
    qx, qy = _matched_quantiles(x, y)
    return torch.abs(qx - qy).mean()


def _sw2(x: Tensor, y: Tensor) -> Tensor:
    """Returns the sliced W2 of two point clouds: the root mean square of their 1-D W2 along fixed random directions.

    Used for telling how far generated directions and exit points are from the true ones (``_decade_distances``).
    """
    P      = _projection_directions(x.shape[-1], x.device)
    qx, qy = _matched_quantiles(x.double() @ P.mT, y.double() @ P.mT)
    return torch.sqrt(((qx - qy) ** 2).mean())


# ---- plumbing --------------------------------------------------------------------------------------------------------

def joined(parts: list[Features], device) -> Features:
    """Joins batches into one set of events, on ``device``.

    Used for a metric over the whole test set, though it is generated in batches (``TestSetMetrics``).
    """
    n_events = parts[0].event.new_tensor([len(p.edep) for p in parts])
    starts   = n_events.cumsum(0) - n_events   # each batch's first event in the joined set
    parts    = [p._replace(event=p.event + start) for p, start in zip(parts, starts)]
    return Features(*(torch.cat(column).to(device) for column in zip(*parts)))


def _stacked(parts: list[Distances]) -> Distances:
    """Stacks each distance of the ``parts`` along a new first axis. Part of ``_distances``."""
    return Distances(*(torch.stack(of_parts) for of_parts in zip(*parts)))


def _species_index(pid: Tensor) -> Tensor:
    """Returns each pdgid's index in WASS_SPECIES; len(WASS_SPECIES) for any other species.

    Part of ``wass_features``.
    """
    match = pid.unsqueeze(-1) == pid.new_tensor(WASS_SPECIES)
    return torch.where(match.any(-1), match.long().argmax(-1), len(WASS_SPECIES))


def _beam_frame(beam: Tensor) -> Tensor:
    """Returns an orthonormal frame of each unit vector ``beam`` (B, 3) as the rows e1, e2, beam of a matrix.

    Part of ``wass_features``.
    """
    x, z   = beam.new_tensor([1.0, 0, 0]), beam.new_tensor([0, 0, 1.0])
    near_z = torch.abs(beam[:, 2:3]) > 0.9
    e1     = F.normalize(torch.cross(torch.where(near_z, x, z), beam, dim=-1), dim=-1)
    e2     = torch.cross(beam, e1, dim=-1)
    return torch.stack((e1, e2, beam), dim=1)


def _in_frame(v: Tensor, frame: Tensor) -> Tensor:
    """Returns the directions of the vectors ``v`` (B, K, 3) as unit vectors in their event's ``frame`` (B, 3, 3).

    Part of ``wass_features``.
    """
    return torch.einsum("bij,bkj->bki", frame, F.normalize(v, dim=-1))


@functools.cache
def _projection_directions(dim: int, device) -> Tensor:
    """Returns the fixed random directions that a sliced W2 projects on: (WASS_NPROJ, dim) unit vectors, dim 3 or 8.

    Part of ``_sw2``. Cached, so that they are made only once.
    """
    seed      = {3: 1, 8: 0}[dim]
    generator = torch.Generator().manual_seed(seed)
    normal    = torch.randn(WASS_NPROJ, dim, generator=generator, dtype=torch.float64, device="cpu")
    return F.normalize(normal, dim=-1).to(device)


def _halves(sel: Tensor, s: int) -> tuple[Tensor, Tensor]:
    """Returns split ``s`` of the events ``sel``: two random halves (seed 100 + s), (B,) bool each.

    Part of ``_distances``.
    """
    generator = torch.Generator().manual_seed(100 + s)
    events    = sel.nonzero().squeeze(-1)
    order     = torch.randperm(len(events), generator=generator, device="cpu")
    shuffled  = events[order.to(sel.device)]
    half      = len(events) // 2
    one       = torch.zeros_like(sel).index_fill_(0, shuffled[:half], True)
    other     = torch.zeros_like(sel).index_fill_(0, shuffled[half:2 * half], True)
    return one, other


def _particle_counts(T: Features, sel: Tensor, n_dec: int) -> Tensor:
    """Counts the particles of the events ``sel`` per decade and species, (n_dec, len(WASS_SPECIES)).

    Part of ``_distances``.
    """
    n_classes = len(WASS_SPECIES) + 1   # with the class of any other species
    cell      = T.decade[T.event].long() * n_classes + T.species.long()
    counted   = cell[sel[T.event]]
    counts    = torch.bincount(counted, minlength=n_dec * n_classes).unflatten(0, (n_dec, n_classes))
    return counts[:, :-1]


def _matched_quantiles(x: Tensor, y: Tensor) -> tuple[Tensor, Tensor]:
    """Returns both samples on one grid of quantiles, along dim 0: as many as the smaller one has points, at most 65536.

    NaN for a sample of fewer than 50 points.

    Shared by ``_w1`` and ``_sw2``.
    """
    m = min(len(x), len(y), 65536)
    if m < 50:
        return x.new_tensor(torch.nan), y.new_tensor(torch.nan)
    q = (torch.arange(m, device=x.device, dtype=torch.float64) + 0.5) / m
    return _quantiles(x, q), _quantiles(y, q)


def _quantiles(v: Tensor, q: Tensor) -> Tensor:
    """Returns the quantiles ``q`` (m,) of the sample ``v``, along dim 0. Part of ``_matched_quantiles``."""
    rank = (q * len(v)).long().clamp(max=len(v) - 1)
    return v.sort(0).values[rank]
