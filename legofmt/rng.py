"""Random numbers for generation that depend on the event, not on its batch (``rng=EventRNG(keys, seed)``).

```
u             = hash(seed, key, stream, elem)            uniform in (0, 1)
normal        z = ndtri(u)                               the inverse normal CDF
randint       k = floor(high u)
categorical   k = argmax_c (log p_c - log(-log u_c))     one u per class c (``gumbel_max``)

key       the event's own, unique within a call
stream    the place in the code that samples (the ids below)
elem      which of the event's numbers there: an outgoing slot, a species, a layer
```

The hash is SplitMix64 (``EventRNG.uniform``) and reads nothing but these four. So an event gets the same numbers
whatever its batch, its row and the rows a caller picks, and two models that generate the same keyed events differ only
because the models differ.

Without an ``rng`` (None, the default) everything samples from torch's generator. ``Noise`` and the functions
``uniform_like``, ``normal_like``, ``randint_like`` and ``categorical`` put both behind one call.

``fixed_shuffle`` is another matter: the random order of a dataset, the same every run.
"""

import copy

import torch
from torch import Tensor

# The streams. The ids are fixed, so a new one leaves the numbers of the others unchanged. A direction reads
# ``stream`` for its polar angle and ``stream + 1`` for its azimuth; legacy ``sample_iso`` the other way round.
PASSTHROUGH, COUNT, REFILL         = 1, 4, 5          # the outgoing set: the multiplicity model, then fit_counts
EVENT_TYPE, COUNT_NOISE, COUNT_BIN = 15, 16, 17       # the count flow
SYM_PT, SYM_COUNT, SYM_FLOW        = 2, 3, 6          # an event's symmetry (sym_aug): pass-through head, counts, flow
BASE_E, EDEP, BASE_MOM, BASE_POS   = 7, 8, 20, 22     # x_0
ISO_E, ISO_MOM, ISO_POS            = 24, 26, 28       # x_0 of the inverse-mask events (legacy)
LATENT, AE_MIX, AE_NORM, AE_ZERO   = 9, 10, 11, 12    # the E_dep layers

_MAX_RANKS = 4096   # species_rank_ids: above the slots of any event


class EventRNG:
    """Samples random numbers for ``B`` events that depend on an event's key, not on its batch or its row.

    ``keys`` (B,) are int64 and unique. ``elem`` gives the elements' ids and with them the shape of the result:

    ```
    an int         (B,)
    (n,)           (B, n)           the same ids for every event
    (B, n, ...)    (B, n, ...)      each event's own ids
    ```
    """

    def __init__(self, keys, seed: int = 0):
        self.keys = torch.as_tensor(keys, dtype=torch.int64)
        self.seed = int(seed)
        if self.keys.unique().numel() != self.keys.numel():
            raise ValueError("EventRNG keys must be unique: two events with one key get the same randomness")

    def sub(self, rows) -> "EventRNG":
        """Returns the ``EventRNG`` of the events ``rows`` (a subset or a reordering): each keeps its random numbers.

        Used for generating the same events however a batch is divided (``rng_sub``).
        """
        return self._with_keys(self.keys[rows])

    def _with_keys(self, keys: Tensor) -> "EventRNG":
        """Returns a copy with other keys, which the caller knows to be unique: saves the constructor's check.

        Shared by ``sub`` and ``rng_on``.
        """
        out = copy.copy(self)
        out.keys = keys
        return out

    def uniform(self, stream: int, elem=0) -> Tensor:
        """Samples uniforms in (0, 1), float64.

        ```
        event = mix(mix(seed) + key)            mix: one step of SplitMix64
        site  = mix(event + mix(stream))
        h     = mix(site + elem)
        u     = (h's top 53 bits + 1/2) / 2**53
        ```

        Used for comparing two models event by event, with the same noise in both (e.g. ``uniform_like``).
        """
        seed, stream, elem = (_int64(v, self.keys) for v in (self.seed, stream, elem))
        mix   = _splitmix64
        event = mix(mix(seed) + self.keys)
        site  = mix(event + mix(stream))
        h     = mix(_over_elements(site, elem) + elem)
        top_53_bits = _shift_right(h, 64 - 53).double()   # as many as a float64 holds
        return (top_53_bits + 0.5) * 2.0**-53             # the middle of its bin

    def normal(self, stream: int, elem=0) -> Tensor:
        """Samples standard normals, float64.

        Used for starting two flows from the same noise, to compare them event by event (e.g. ``Noise.normal``).
        """
        return torch.special.ndtri(self.uniform(stream, elem))

    def randint(self, high: int, stream: int, elem=0) -> Tensor:
        """Samples integers in ``[0, high)``.

        Used for comparing two models on events with the same random orientation (``randint_like``).
        """
        return (self.uniform(stream, elem) * high).long()

    def categorical(self, probs: Tensor, stream: int, elem=0, n_ids: int | None = None) -> Tensor:
        """Samples class indices from the unnormalised ``probs``, (B, K) or (B, n, K).

        (B, K) is a distribution per event: an int ``elem`` takes one sample of it, ids (n,) take n. (B, n, K) is a
        distribution per id of ``elem`` (n,), and each gives one sample.

        Class ``c`` of element ``i`` takes the uniform with the id ``i * n_ids + c``: each element has ``n_ids``
        uniforms of its own, K by default. Where the elements of a stream differ in K, ``n_ids`` must be at least the
        largest K: with fewer, two elements would take the same uniforms.

        Used for comparing two multiplicity models event by event, with the same noise (``legofmt.rng.categorical``).
        """
        K       = probs.shape[-1]
        classes = torch.arange(K, device=self.keys.device)
        ids     = _int64(elem, self.keys).unsqueeze(-1) * (n_ids or K) + classes    # (K,) or (n, K)
        u       = self.uniform(stream, ids.flatten()).unflatten(1, ids.shape)
        return gumbel_max(probs, exponential=-torch.log(u).to(probs.device))


def gumbel_max(probs: Tensor, exponential: Tensor) -> Tensor:
    """Samples class indices from the unnormalised ``probs`` (..., K), given one exponential number per class.

    ```
    k = argmax_c (log p_c + g_c),   g_c = -log e_c,   e_c ~ Exp(1)
    ```

    ``g_c`` is a standard Gumbel, so ``P(k = c) = p_c / sum p``. ``exponential`` is shaped like ``probs``, or
    (..., n, K) for n samples of each distribution.

    Used for getting mostly the same counts from two similar models, given the same noise (e.g.
    ``EventRNG.categorical``).
    """
    log_p  = torch.log(probs)
    gumbel = -torch.log(exponential)
    has_n_samples = gumbel.dim() > log_p.dim()
    if has_n_samples:
        log_p = log_p.unsqueeze(-2)
    return (log_p + gumbel).argmax(-1)


def species_rank_ids(pid: Tensor) -> Tensor:
    """Returns the id (species, rank within the species) of each slot of ``pid`` (B, n), int64, unique in its event.

    The rank counts the slots of the same species in slot order. So a slot keeps its id when a particle of another
    species is added, wherever that particle is inserted.

    Used for giving a particle the same noise in two models that sample different counts (e.g. ``Noise.per_slot``).
    """
    return pid * _MAX_RANKS + _rank_among_equal(pid)


# ---- both behind one call: the keyed numbers with an rng, torch's without --------------------------------------------

class Noise:
    """Samples random numbers for a fixed set of elements, stream by stream: torch's or, with an ``rng``, keyed ones.

    A wrapper around ``EventRNG`` and torch's generator, so that a sampler is written once for both. For one call in the
    shape, dtype and device of a given tensor there are ``uniform_like`` and ``normal_like``.

    Torch's numbers have the shape ``shape`` and torch's default dtype, are on ``device`` and follow its generator in
    the order of the calls. The keyed ones are float64 and on the device of the keys; their shape is that of the element
    ids ``elem`` (``EventRNG``), which must fit ``shape``.
    """

    def __init__(self, shape, device, rng: EventRNG | None = None, elem=0):
        self.shape, self.device, self.rng, self.elem = shape, device, rng, elem

    @classmethod
    def per_slot(cls, pid: Tensor, rng: EventRNG | None = None) -> "Noise":
        """Constructs the noise of the slots ``pid`` (B, n), keyed on each slot's (species, rank).

        Used for starting each outgoing particle from its own noise, repeatable if wanted (``GenerateBase``).
        """
        return cls(pid.shape, pid.device, rng, None if rng is None else species_rank_ids(pid.long()))

    def normal(self, stream: int) -> Tensor:
        """Samples a standard normal per element.

        Used for sampling the prior's energies and angles, from which the flow starts (e.g. ``GenerateBase``).
        """
        if self.rng is None:
            return torch.randn(self.shape, device=self.device)
        return self.rng.normal(stream, self.elem)

    def uniform(self, stream: int) -> Tensor:
        """Samples a uniform per element: torch's in [0, 1), a keyed one in (0, 1).

        Used for spreading the prior's directions evenly around the incoming particle's (``sample_directions``).
        """
        if self.rng is None:
            return torch.rand(self.shape, device=self.device)
        return self.rng.uniform(stream, self.elem)


def uniform_like(p: Tensor, rng: EventRNG | None, stream: int, elem=0) -> Tensor:
    """Samples uniforms shaped like ``p``, in its dtype and on its device: torch's or, with an ``rng``, keyed ones.

    A wrapper around ``torch.rand_like`` and ``EventRNG.uniform``, so that the caller need not know which it gets.

    ``p`` is (B,) for an int ``elem``, (B, n) for the ids (n,). Torch's are in [0, 1). A keyed one is in (0, 1), but can
    round to 1 in a float32 ``p``.

    Used for random choices in an event, such as a pass-through (e.g. ``MultModelBase.sample_passthrough``).
    """
    return torch.rand_like(p) if rng is None else rng.uniform(stream, elem).to(p)


def normal_like(p: Tensor, rng: EventRNG | None, stream: int, elem=0) -> Tensor:
    """Samples standard normals shaped like ``p``, in its dtype and on its device: torch's or, with an ``rng``, keyed.

    A wrapper around ``torch.randn_like`` and ``EventRNG.normal``; ``elem`` as in ``uniform_like``.

    Used for generating particle counts and the deposit of every layer from noise (e.g. ``Solvers._edep_latent_noise``).
    """
    return torch.randn_like(p) if rng is None else rng.normal(stream, elem).to(p)


def randint_like(high: int, x: Tensor, rng: EventRNG | None, stream: int) -> Tensor:
    """Samples an integer in ``[0, high)`` per event of ``x`` (B,), on its device: torch's or, with an ``rng``, keyed.

    A wrapper around ``torch.randint`` and ``EventRNG.randint``.

    Used for giving generated events the exact symmetry of the true ones (``CubeSymmetry.sample``).
    """
    if rng is None:
        return torch.randint(high, x.shape, device=x.device)
    return rng.randint(high, stream).to(x.device)


def categorical(probs: Tensor, rng: EventRNG | None, stream: int, elem=0, n_ids: int | None = None) -> Tensor:
    """Samples class indices from the unnormalised ``probs``, with torch's noise or, with an ``rng``, keyed noise.

    A wrapper around ``gumbel_max`` and ``EventRNG.categorical``, whose arguments it takes. Without an ``rng`` one
    sample per distribution is what ``torch.multinomial(probs, 1)`` samples at the same seed.

    Used for sampling how many particles of each species leave the cuboid (e.g. ``MultModel._decode``).
    """
    if rng is not None:
        return rng.categorical(probs, stream, elem, n_ids)
    elem_shape = torch.as_tensor(elem).shape   # () or (n,)
    e          = probs.new_empty(len(probs), *elem_shape, probs.shape[-1]).exponential_()
    return gumbel_max(probs, e)


def rng_sub(rng: EventRNG | None, rows) -> EventRNG | None:
    """Wraps ``EventRNG.sub``: returns ``rng`` for the events ``rows``, a subset or a reordering; None stays None.

    Used for generating a batch in parts, with keyed noise or without (e.g. ``GenerateOut._run_flow``).
    """
    return None if rng is None else rng.sub(rows)


def rng_on(rng: EventRNG | None, events: Tensor) -> EventRNG | None:
    """Returns ``rng`` for the rows of ``events``, its keys on their device (None stays None).

    The keys go to the events' device because ``sub`` indexes them with masks on that device, and the numbers are
    combined with tensors on it.

    Used for generating on the GPU with keys that the caller made on the CPU (``GenerateOut.__call__``).

    Raises:
        ValueError: ``rng`` does not hold one key per row of ``events``.
    """
    if rng is None:
        return None
    if len(rng.keys) != len(events):
        raise ValueError(f"rng needs one key per event: {len(rng.keys)} keys for {len(events)} events")
    return rng._with_keys(rng.keys.to(events.device))


def fixed_shuffle(n: int, device="cpu") -> Tensor:
    """Returns the indices of ``n`` events in a random order, the same every run: its start is a fixed random subset.

    Used for repeatable runs on a random part of a dataset (e.g. ``PackedData.in_random_order``).
    """
    return torch.randperm(n, device=device, generator=torch.Generator(device=device).manual_seed(0))


# ---- plumbing --------------------------------------------------------------------------------------------------------

def _splitmix64(z: Tensor) -> Tensor:
    """Applies one step of SplitMix64 to ``z``, int64: the increment, then the finaliser; the products wrap.

    Part of ``EventRNG.uniform``.
    """
    z = z + (0x9E3779B97F4A7C15 - 2**64)                             # - 2**64: as an int64
    z = (z ^ _shift_right(z, 30)) * (0xBF58476D1CE4E5B9 - 2**64)
    z = (z ^ _shift_right(z, 27)) * (0x94D049BB133111EB - 2**64)
    return z ^ _shift_right(z, 31)


def _shift_right(z: Tensor, n: int) -> Tensor:
    """Shifts the bits of ``z`` (int64) right by ``n``, filling with zeros; ``>>`` fills with the sign.

    Shared by ``_splitmix64`` and ``EventRNG.uniform``.
    """
    return (z >> n) & ((1 << (64 - n)) - 1)


def _int64(v, like: Tensor) -> Tensor:
    """Converts ``v`` to an int64 tensor on the device of ``like``.

    Shared by ``EventRNG.uniform`` and ``EventRNG.categorical``.
    """
    return torch.as_tensor(v, dtype=torch.int64, device=like.device)


def _over_elements(of_event: Tensor, elem: Tensor) -> Tensor:
    """Shapes ``of_event`` (B,) to broadcast against the ids ``elem``: (), (n,) or (B, n, ...).

    Part of ``EventRNG.uniform``.
    """
    has_event_axis = elem.dim() >= 2
    n_axes         = elem.dim() - 1 if has_event_axis else elem.dim()   # of an event's elements
    return of_event.reshape(-1, *[1] * n_axes)


def _rank_among_equal(v: Tensor) -> Tensor:
    """Ranks each entry of ``v`` (B, n) among the entries of its row with the same value, in slot order.

    Part of ``species_rank_ids``.
    """
    ordered, slot = v.sort(dim=1, stable=True)
    place         = torch.arange(v.shape[1], device=v.device)
    first_equal   = torch.searchsorted(ordered, ordered)
    return torch.empty_like(v).scatter_(1, slot, place - first_equal)
