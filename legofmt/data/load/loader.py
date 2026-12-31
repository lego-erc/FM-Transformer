"""From a loaded dataset to its batches: the validation split, the samplers of the training batches, the DataLoader.

```
split_val                  the train / validation split, by ``val_conf``
ShuffledBatchSampler       a training run's batches, shuffled anew in every epoch
LengthBucketBatchSampler   the same, with events of similar length in a batch; ``merge_sparse`` merges the buckets with
                           few events
make_loader                the DataLoader (``trainable.py``)
loader_seed, epoch_seed    the shuffle's seed, the same on every DDP rank, and an epoch's
```
"""

import hashlib
import os

import torch
from torch import Tensor
from torch.utils.data import BatchSampler, DataLoader, DistributedSampler, RandomSampler, SequentialSampler

from legofmt.data.load.packed import EventView
from legofmt.data.struct import smallest_bucket  # noqa: F401  temporary: modules.py, train_step.py import it from here
from legofmt.numerics import ceil_div

PACK_FILL        = 0.97   # a pack batch's tokens fill at most this share of its rows' slots (cfm/packing.py)
AUTO_MIN_BATCHES = 16     # len_buckets: auto: a bucket with fewer batches per epoch is merged into a longer one


def split_val(dataset, val_conf: dict) -> tuple[EventView, EventView]:
    """Splits ``dataset`` into ``(train, val)``, two ``EventView``s on it.

    The validation set is a random ``val_conf.val_frac`` of the events (default 0.01, at least one event), picked with
    ``val_conf.seed`` (default 0). Both views hold the events ``torch.utils.data.random_split`` picks, as index
    tensors.

    Used for validating a model on events that it was not trained on (``LEGOLtng``, ``MultTraining``).
    """
    n_val = max(1, int(len(dataset) * val_conf.get("val_frac", 0.01)))
    gen   = torch.Generator().manual_seed(val_conf.get("seed", 0))
    perm  = torch.randperm(len(dataset), generator=gen)
    return EventView(dataset, perm[:-n_val]), EventView(dataset, perm[-n_val:])


class ShuffledBatchSampler(DistributedSampler):
    """A training run's batches: the events in random order, another one in every epoch.

    The order depends on ``epoch_seed(seed, epoch)`` only. So a resumed run goes on with the batches that the stopped
    one had left, and a loader made anew in every epoch (a sharded dataset's) does not repeat an order.

    Every DDP rank cuts the same batches and takes its own one of every ``world_size`` consecutive ones; the last few,
    fewer than ``world_size``, are left out. It is a ``DistributedSampler`` so that Lightning does not wrap it.

    Args:
        n_events:   the number of events.
        bs:         events per batch; one batch of an epoch may hold fewer.
        seed:       the shuffle's seed.
        rank:       this process's DDP rank.
        world_size: the number of DDP processes.
        start:      ``(epoch, n)``: a run resumed in ``epoch`` after ``n`` batches, which are left out of that epoch.
    """

    def __init__(self, n_events: int, bs: int, seed: int = 0, rank: int = 0, world_size: int = 1,
                 start: tuple[int, int] = (0, 0)) -> None:
        self.n_events, self.bs = n_events, bs
        self.seed, self.rank, self.world_size = seed, rank, world_size
        self.start = start
        self.epoch = start[0]

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return ceil_div(self.n_events, self.bs) // self.world_size

    def __iter__(self):
        gen     = torch.Generator().manual_seed(epoch_seed(self.seed, self.epoch))
        batches = self._cut(torch.randperm(self.n_events, generator=gen))
        order   = torch.randperm(len(batches), generator=gen).tolist()

        resumed_epoch, n_done = self.start
        n_seen = n_done if self.epoch == resumed_epoch else 0   # before the run was resumed
        return (batches[i].tolist() for i in order[n_seen:])

    def _cut(self, events: Tensor) -> list[Tensor]:
        """Cuts an epoch's shuffled ``events`` into batches and returns this rank's.

        Separate from ``__iter__`` so that ``LengthBucketBatchSampler`` can override it.
        """
        return self._of_this_rank(events.split(self.bs), len(self))

    def _of_this_rank(self, batches, n: int) -> list[Tensor]:
        """Returns this rank's ``n`` of the ``batches``, which every rank has cut alike.

        Shared by ``_cut`` and ``LengthBucketBatchSampler._batches_of``.
        """
        return list(batches[:n * self.world_size][self.rank::self.world_size])


class LengthBucketBatchSampler(ShuffledBatchSampler):
    """A ``ShuffledBatchSampler`` whose batches hold events of one length bucket, so that each can be cut to its length.

    One epoch (``__iter__``):

    ```
    shuffle   the events, then sorted by bucket
    cut       each bucket into batches (``_batches_of``); events that do not fill a batch for every rank are left out
    shuffle   the batches
    ```

    Args:
        lengths:     (N,), the tokens per event.
        buckets:     the bucket lengths, ascending; an event goes to the shortest bucket that holds it, and the last
            one must hold the longest event.
        bs:          events per batch.
        max_tokens:  a bucket of length ``b`` takes ``max_tokens // b`` events per batch (at least one) instead of
            ``bs``.
        min_batches: a bucket with fewer batches per epoch is merged into a longer one (``merge_sparse``); the pack
            bucket never is. 0: no merging; a bucket with too few events for one batch is never sampled.
        seq_delta:   ``len_mode: pack`` (``cfm/packing.py``): an event's tokens in a packed row minus its length
            (``CFMTrafo_x.seq_delta``). The first bucket, of length ``L``, is then packed: its batch holds random
            events of it until their tokens reach ``budget``, so that they fill at most ``PACK_FILL`` of
            ``max_tokens // L`` rows of L slots. None: no packing.
        kwargs:      ``seed``, ``rank``, ``world_size`` and ``start``, as ``ShuffledBatchSampler`` takes them.
    """

    def __init__(self, lengths: Tensor, buckets, bs: int, max_tokens: int | None = None, min_batches: int = 0,
                 seq_delta: int | None = None, **kwargs) -> None:
        seq_delta = kwargs.pop("pack_delta", seq_delta)   # temporary: the old name, from main/modules.py
        super().__init__(len(lengths), bs, **kwargs)
        self.packed = seq_delta is not None
        buckets     = torch.as_tensor(buckets)
        self.bs_of  = torch.full_like(buckets, bs) if max_tokens is None else (max_tokens // buckets).clamp(min=1)

        # each event's bucket: the shortest that holds it, or the longer one that this is merged into
        shortest       = torch.searchsorted(buckets, lengths, out_int32=True)
        n_events       = torch.bincount(shortest, minlength=len(buckets))
        need           = min_batches * self.bs_of * self.world_size
        merged_into    = merge_sparse(n_events, need, n_apart=int(self.packed))   # the pack bucket stays as it is
        self.bucket_of = merged_into.to(torch.int32)[shortest]

        self.counts    = torch.bincount(self.bucket_of, minlength=len(buckets))   # each bucket's events
        self.n_batches = self.counts // (self.bs_of * self.world_size)            # and its batches per rank
        if self.packed:   # the first bucket's batches are cut by their tokens instead
            row_length  = int(buckets[0])
            n_slots     = max_tokens // row_length * row_length
            self.tokens = lengths.long() + seq_delta             # each event's, in a packed row
            self.budget = int(PACK_FILL * n_slots) - row_length   # a batch goes over it by less than a row
            n_tokens    = self.tokens[self.bucket_of == 0].sum()
            self.n_batches[0] = n_tokens // self.budget // self.world_size

    def __len__(self) -> int:
        return int(self.n_batches.sum())

    def _cut(self, events: Tensor) -> list[Tensor]:
        """Cuts an epoch's shuffled ``events`` into batches, bucket by bucket, and returns this rank's.

        Overrides ``ShuffledBatchSampler._cut``.
        """
        by_bucket = events[self.bucket_of[events].argsort(stable=True)].split(self.counts.tolist())
        batches   = []
        for k, in_bucket in enumerate(by_bucket):
            batches += self._batches_of(k, in_bucket)
        return batches

    def _batches_of(self, k: int, events: Tensor) -> list[Tensor]:
        """Cuts bucket ``k``'s shuffled ``events`` into batches and returns this rank's. Part of ``_cut``."""
        if self.packed and k == 0:   # a new batch wherever the running token count passes a multiple of the budget
            batch_of = self.tokens[events].cumsum(0) // self.budget
            batches  = events.split(torch.bincount(batch_of).tolist())
        else:
            batches  = events.split(int(self.bs_of[k]))
        return self._of_this_rank(batches, int(self.n_batches[k]))


def merge_sparse(counts: Tensor, need: Tensor, n_apart: int = 0) -> Tensor:
    """Merges neighbouring buckets until every bucket in use holds at least its ``need`` of events.

    From the longest bucket down, a bucket takes the events of the shorter ones until it holds its ``need``; the next
    shorter bucket starts a new group. If the shortest group stays below its ``need``, it joins the next longer
    group. One exception: if all events together are fewer than the ``need`` of the longest bucket that holds any, that
    bucket takes them all and holds fewer than its ``need``. Without the merge, fine buckets leave the longest events
    short of one batch, and they are never trained on.

    Used for training on the longest events too, although they are few (``LengthBucketBatchSampler``).

    Args:
        counts:  (K,), the events per bucket, the buckets ascending.
        need:    (K,), the events a bucket must hold to be used.
        n_apart: the first ``n_apart`` buckets stay out of it.

    Returns:
        (K,), the index of the bucket that takes each bucket's events: the longest bucket of its group.
    """
    def is_full(group):
        longest = max(group)   # it takes the events of all
        return counts[group].sum() >= need[longest]

    groups = []   # of buckets that hold events
    for k in reversed(range(n_apart, len(counts))):   # the longest first
        if counts[k] == 0:
            continue
        if not groups or is_full(groups[-1]):
            groups.append([])
        groups[-1].append(k)
    if len(groups) > 1 and not is_full(groups[-1]):
        shortest = groups.pop()
        groups[-1].extend(shortest)

    merged_into = torch.arange(len(counts))
    for group in groups:
        merged_into[group] = max(group)
    return merged_into


def make_loader(dataset, *, bs: int, shuffle: bool, num_workers: int = 4, batch_sampler=None, seed: int = 0,
                persistent: bool = True) -> DataLoader:
    """Constructs a loader that gets each batch from the dataset in one call: ``dataset[indices]``.

    A wrapper around PyTorch's ``DataLoader``, which by default indexes the dataset event by event. The worker processes
    index the next batches while the model trains on this one.

    Used for loading from datasets that are in memory and give a whole batch at once (``Trainable._make_loader``).

    Args:
        dataset:         a ``PackedData``, a ``MultDataset``, or an ``EventView`` of one (legacy: a ``PaddedData``).
        bs:              events per batch.
        shuffle:         shuffle the events, in every pass in another order, for the fit of the base head. A loader made
            anew begins with the first order again, so a training run has a ``ShuffledBatchSampler`` instead.
        num_workers:     worker processes.
        batch_sampler:   the sampler of index lists, e.g. a ``ShuffledBatchSampler``, in place of ``bs``, ``shuffle``
            and ``seed``; None: plain batches of ``bs``.
        seed:            the shuffle's seed.
        persistent:      keep the workers between epochs; false for a loader made anew every epoch (a sharded dataset:
            pinned memory with persistent workers is unstable under Lightning's reloads, pytorch#91252).
    """
    if batch_sampler is None:
        if shuffle:
            sampler = RandomSampler(dataset, generator=torch.Generator().manual_seed(seed))
        else:
            sampler = SequentialSampler(dataset)
        batch_sampler = BatchSampler(sampler, bs, drop_last=False)
    has_workers = num_workers > 0
    return DataLoader(
        dataset,
        sampler=batch_sampler,   # with batch_size None the dataset is indexed by its whole lists
        batch_size=None,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=persistent and has_workers,
        multiprocessing_context="fork" if has_workers else None,   # they share the dataset's memory
    )


# ---- the shuffle's seeds ---------------------------------------------------------------------------------------------

def loader_seed(dl_conf: dict) -> int:
    """Returns the shuffle seed, identical on every DDP rank.

    ``dl_conf.seed`` (scripts/train.py sets it from ``run.data_seed``), else Lightning's global seed, else 0.

    Used for splitting the events between the GPUs without overlap (``Trainable``).
    """
    return int(dl_conf.get("seed", os.environ.get("PL_GLOBAL_SEED", 0)))


def epoch_seed(seed: int, epoch: int) -> int:
    """Returns the shuffle seed of ``epoch``: 63 bits of a hash of ``seed:epoch``.

    ``seed + epoch`` would shuffle ``(seed, epoch + 1)`` and ``(seed + 1, epoch)`` alike.

    Used for shuffling every epoch differently, yet the same in a repeated run (``ShuffledBatchSampler``).
    """
    digest = hashlib.blake2b(f"{seed}:{epoch}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big") >> 1


# ---- temporary: old names that files still use until they change too -------------------------------------------------

def event_lengths(ds):
    return ds.lengths
