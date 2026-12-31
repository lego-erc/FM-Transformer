"""``epoch_seed``: the shuffle seed of an epoch, which the samplers of the training batches use."""

from __future__ import annotations

import torch

from legofmt.data.load.loader import LengthBucketBatchSampler, epoch_seed


def test_epoch_seed_no_collision() -> None:
    """(seed, epoch) and (seed + 1, epoch - 1) give different shuffles, which ``seed + epoch`` would not."""
    assert all(epoch_seed(s, e + 1) != epoch_seed(s + 1, e) for s in range(5) for e in range(5))
    lengths, orders = torch.arange(64) % 7 + 3, []
    for seed, epoch in ((1, 2), (2, 1)):
        sampler = LengthBucketBatchSampler(lengths, [10], 8, seed=seed)
        sampler.set_epoch(epoch)
        orders.append(list(sampler))
    assert orders[0] != orders[1]
