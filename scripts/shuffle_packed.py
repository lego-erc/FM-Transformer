"""Puts the events of a packed dataset file in random order, so that ``load_dataset``'s ``frac`` reads only its start.

```
python scripts/shuffle_packed.py IN OUT      # OUT is written via OUT.part
```

``gen_data.py`` writes a new file like that (``PackedData.shuffled``). The order is ``torch.randperm(N)`` of seed 0,
the permutation ``frac`` takes its fixed subset from: a fraction of OUT is the same events, in the same order, as that
fraction of IN. An older legofmt, without the ``shuffled`` field, cannot read OUT: while older checkouts read the data,
write it not over IN, but as the ``data_packed.pt`` of a folder of its own, with a copy of ``meta.json``. The file is
read whole, so the script needs about twice its size in memory.
"""

import os
import sys

import torch

from legofmt.data.load.packed import PackedData


def main(src: str, dst: str) -> None:
    """Writes the events of the packed file ``src`` to ``dst`` in random order.

    Used for training on a share of an older dataset without reading all of it (run by hand).
    """
    torch.set_num_threads(8)   # torch defaults to every core; on a busy box the extra threads only spin-wait
    events = PackedData.from_dict(torch.load(src, map_location="cpu", weights_only=False))
    torch.save(events.in_random_order().to_dict(), f"{dst}.part")
    os.replace(f"{dst}.part", dst)


if __name__ == "__main__":
    main(*sys.argv[1:3])
