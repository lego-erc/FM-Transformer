"""The multiplicity models' dataset: ``MultDataset``, which hands out ``MultBatch``es."""

from typing import NamedTuple

import torch
from torch import Tensor

from legofmt.data.load.packed import load_dataset, passed_through
from legofmt.data.struct import cond_scalars, vocab_index
from legofmt.data.write.norm import DataPrep
from legofmt.legacy.mult_model import inverse_tensors


class MultBatch(NamedTuple):
    """N events as the multiplicity models read them."""

    in_tok: Tensor                 # (N, in_dim), [*cond_scalars, e, mom (3), pos (3)] of the incoming particle
    counts: Tensor                 # (N, S), the outgoing particles per species of ptypes, at most max_count - 1
    pdgid_in_idx: Tensor           # (N,), the incoming species' index into ptypes_in
    passed: Tensor | None = None   # (N,) bool, a pass-through event: no deposit and one outgoing particle
    inverse: tuple | None = None   # legacy (train_inverse): the inputs of InvModel


class MultDataset(torch.utils.data.Dataset):
    """The events of a dataset, or of several shards of a sharded one (``lds_args.shard`` a list), as one ``MultBatch``.

    Args:
        config: the multiplicity model's config, with the defaults ``resolve_mult_config`` fills in. The ``DataPrep``
            that is made from it sets the token layout to ``mm_conf.cond_scalars``, which must be the dataset's own.
    """

    def __init__(self, config: dict):
        mm_conf, lds_conf = config["mm_conf"], config["dl_conf"]["lds_args"]
        shards = lds_conf.get("shard")
        shards = shards if isinstance(shards, list) else [shards]
        prep   = DataPrep(config)
        parts  = [_load_events(mm_conf, {**lds_conf, "shard": s, "prep": prep})._asdict() for s in shards]
        # popped: a column's parts are freed once it is joined, so one column at most is in memory twice
        self.events = MultBatch(**{name: _joined([part.pop(name) for part in parts]) for name in MultBatch._fields})

    def __len__(self) -> int:
        return len(self.events.in_tok)

    def __deepcopy__(self, memo):   # the EMA callback copies the model, whose config holds the dataset: shared
        return self

    def __getitem__(self, idx) -> MultBatch:
        ev = self.events
        return MultBatch(
            in_tok       = ev.in_tok[idx],
            counts       = ev.counts[idx].long(),   # stored int16, read as classes
            pdgid_in_idx = ev.pdgid_in_idx[idx],
            passed       = None if ev.passed is None else ev.passed[idx],
            inverse      = None if ev.inverse is None else tuple(t[idx] for t in ev.inverse),   # legacy
        )


def _load_events(mm_conf: dict, lds_conf: dict) -> MultBatch:
    """Loads one dataset file (``load_dataset(**lds_conf)``) as a ``MultBatch``, its counts int16.

    Part of ``MultDataset.__init__``, which runs it once per shard.

    Raises:
        ValueError: an incoming species is missing from ``ptypes_in``.
    """
    ptypes, ptypes_in = (torch.as_tensor(mm_conf[key]) for key in ("ptypes", "ptypes_in"))   # a YAML holds lists
    # a resumed model's heads count to max_count - 1; a fresh one's are made for the counts loaded here
    most     = mm_conf.get("max_count", mm_conf["max_out_particles"] + 1) - 1
    lds      = load_dataset(**lds_conf)
    incoming = lds.incoming
    scalars  = torch.column_stack([lds.cond(name) for name in cond_scalars()])
    pid_in   = lds.in_pdgid.long()
    pdgid_in_idx, known = vocab_index(ptypes_in, pid_in)
    if not known.all():
        missing = pid_in[~known].unique().tolist()
        raise ValueError(f"incoming pdgids {missing} not in ptypes_in {ptypes_in.tolist()}")
    return MultBatch(
        in_tok       = torch.cat((scalars, incoming[:, :7]), dim=-1),
        counts       = lds.species_counts(ptypes).clamp(max=most),
        pdgid_in_idx = pdgid_in_idx,
        passed       = passed_through(lds) if mm_conf.get("passthrough_head") else None,
        inverse      = inverse_tensors(lds.data, scalars, ptypes) if mm_conf.get("train_inverse") else None,   # legacy
    )


def _joined(parts: list):
    """Returns the shards' tensors as one; a column that no shard has stays None. Part of ``MultDataset.__init__``."""
    if parts[0] is None:
        return None
    return torch.cat(parts) if len(parts) > 1 else parts[0]
