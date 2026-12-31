"""``ShuffledBatchSampler``: the order of a training run's batches depends on the seed and the epoch only.

Under DDP every rank must build the same list of batches, of which it takes every W-th. With the shuffle drawn from each
rank's global RNG (an unseeded run, or rank 0 after it pretrained the base head) the lists would differ and the shares
overlap: on 2 GPUs a quarter of every epoch would never be seen and another quarter would be seen twice.
"""

import torch

from legofmt.data.load.loader import ShuffledBatchSampler, loader_seed


def test_ddp_ranks_partition_every_epoch() -> None:
    N, W, bs = 4096, 2, 64
    seen = [[], []]  # per epoch
    for rank in range(W):
        torch.manual_seed(1000 + rank)  # each rank's global RNG is in another state
        sampler = ShuffledBatchSampler(N, bs, seed=3, rank=rank, world_size=W)
        for epoch in range(2):
            sampler.set_epoch(epoch)
            batches = list(sampler)
            assert len(batches) == len(sampler) == N // bs // W
            seen[epoch] += [i for b in batches for i in b]
    for epoch, s in enumerate(seen):
        assert sorted(s) == list(range(N)), f"epoch {epoch}: overlapping shares"
    assert seen[0] != seen[1]


def test_only_batches_without_a_partner_on_every_rank_are_left_out() -> None:
    """On one device the last batch of an epoch holds the remaining events; two ranks share 4 of these 5 batches."""
    assert sorted(len(b) for b in ShuffledBatchSampler(45, 10)) == [5, 10, 10, 10, 10]
    ranks = [list(ShuffledBatchSampler(45, 10, rank=r, world_size=2)) for r in range(2)]
    assert [[len(b) for b in batches] for batches in ranks] == [[10, 10], [10, 10]]


def test_loader_seed_resolution(monkeypatch) -> None:
    monkeypatch.delenv("PL_GLOBAL_SEED", raising=False)
    assert loader_seed({}) == 0
    monkeypatch.setenv("PL_GLOBAL_SEED", "7")
    assert loader_seed({}) == 7 and loader_seed({"seed": 2}) == 2
