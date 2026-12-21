"""Writes a packed dataset file with its events in random order (``PackedData.shuffled``), as ``gen_data.py`` writes a
new one, so that ``load_dataset``'s ``frac`` reads only the start of the file:

    python shuffle_packed.py IN OUT      # OUT is written via OUT.part

The order is ``torch.randperm(N)`` of seed 0, the permutation ``frac`` draws its fixed subset from: a fraction of OUT
is the same events, in the same order, as that fraction of IN. A legofmt from before the ``shuffled`` field cannot read
OUT: write it next to IN, not over it, while older checkouts read the data. The file is read whole (sequentially), so
the script needs about twice its size in memory.
"""

import os
import sys

import torch

from legofmt.data.load.packed import PackedData

torch.set_num_threads(8)   # torch defaults to every core; on a busy box the extra threads only spin-wait
src, dst = sys.argv[1:3]
events = PackedData.from_dict(torch.load(src, map_location="cpu", weights_only=False))
events = events.select(torch.randperm(len(events), generator=torch.Generator().manual_seed(0)))
events.shuffled = True
torch.save(events.to_dict(), dst + ".part")
os.replace(dst + ".part", dst)
