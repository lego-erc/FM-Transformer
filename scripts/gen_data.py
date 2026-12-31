"""Simulates the training events with pyg4lego and writes them as a dataset.

The events are simulated in chunks, each in its own process (Geant4 is seeded from std::random_device, so chunks are
independent and may run in parallel), and merged once into ``data_packed.pt`` (the prepped tokens without their
padding, see ``legofmt/data/load/packed.py``) and ``meta.json`` (what a fresh model's config is completed from). OUT is
the first CLI argument, or ``$LEGO_DATA_DIR`` if none is given:

```
python scripts/gen_data.py [OUT]             # all chunks, one after the other, then the merge, keeping every event
python scripts/gen_data.py OUT chunk I       # I = 0 .. n_chunks-1 -> OUT/chunks/chunk_I.pt (cut at the cutoff)
python scripts/gen_data.py OUT merge stats   # outgoing multiplicity, and what each cap would drop
python scripts/gen_data.py OUT merge MAX_OUT # drop events with > MAX_OUT outgoing (none: keep all), prep, write
```
"""

import json
import os
import subprocess
import sys

import numpy as np
import torch
import torch.nn.functional as F
import pyg4lego

from legofmt.data.load.packed import PackedData
from legofmt.data.write.cut import GetLEGOData
from legofmt.data.write.norm import DataPrep
from legofmt.data.write.pack import concat, pack

# ---- the dataset -----------------------------------------------------------------------------------------------------

n_items = 500        # density points swept per material
n_events_per_item = 4000
n_chunks = 10

pos = np.array([-50.0, 0.0, 0.0])   # ignored with random_gun=True
mom = np.array([1.0, 0.0, 0.0])

energy_max = 300.0
energy_min = 10.0   # of the incoming particles; also the cutoff: an outgoing particle below it is left out
energy = np.array([energy_max])   # ignored with random_energy=True
pdgids_in = np.array([-11, 11, 22], dtype=np.int32)

materials = [               # (Z, A, cube edge [mm])
    (18.0, 39.95, 100.0),   # argon
    (29.0, 63.546, 10.0),   # copper
]
density_space = np.linspace(0.5, 10.0, n_items)

density = np.tile(density_space, len(materials))
atomic_number, mass_number, size = np.repeat(np.array(materials).T, n_items, axis=1)

# The per-event conditioning scalars, in the order of their tokens: per_event keys of pyg4lego's output. meta.json hands
# the list to the training configs; a config that has its own must name the same scalars in the same order. An entry may
# be a list of names, one token for their values side by side, e.g. ["Density", ["Z", "A"], "Size"].
cond_scalars = ["Density", "Z", "A", "Size"]

# Edge lengths [Lx, Ly, Lz] of a cuboid target (only their ratios are used); None = cube. Positions are stored as the
# direction of x / cuboid_dim, so the model needs the same value. A cuboid per event instead: pass pyg4lego dims
# (n_items, 3) and keep None. Its (N, 3) Size then holds each event's edges (DataPrep decides from it: three equal
# edges everywhere are a cube), and the positions are stored as the direction of x / the event's own edges.
cuboid_dim = None


# ---- the steps -------------------------------------------------------------------------------------------------------

def main(out_dir: str, step: str | None = None, arg: str | None = None) -> None:
    """Runs the ``step`` that the command line names, chunk or merge; without one, every step.

    Used for making a dataset to train the models on (run by hand).
    """
    os.makedirs(f"{out_dir}/chunks", exist_ok=True)
    if step is None:
        simulate_all(out_dir)
        merge(out_dir)
    elif step == "chunk":
        simulate(out_dir, chunk=int(arg))
    elif step == "merge" and arg == "stats":
        print_stats(out_dir)
    elif step == "merge":
        merge(out_dir, max_out=float("inf") if arg == "none" else int(arg))
    else:
        raise SystemExit(__doc__)


def simulate_all(out_dir: str) -> None:
    """Simulates every chunk, one after the other, each in its own process: Geant4 has one run manager per process.

    Used for making a whole dataset with a single command (``main``).
    """
    for chunk in range(n_chunks):
        print(f"chunk {chunk + 1}/{n_chunks}", flush=True)
        subprocess.run([sys.executable, os.path.abspath(__file__), out_dir, "chunk", str(chunk)], check=True)
    print(f"all {n_chunks} chunks written to {out_dir}/chunks, merging", flush=True)


def simulate(out_dir: str, chunk: int) -> None:
    """Simulates the chunk and writes its events, cut at the cutoff.

    Used for getting the Geant4 events that the models learn from (``main``).

    Raises:
        ValueError: pyg4lego does not write one of ``cond_scalars``.
    """
    rows = np.array_split(np.arange(len(density)), n_chunks)[chunk]
    # pyg4lego takes one incoming species per batch item: every density point gets one item per species, which share
    # its n_events_per_item events
    items   = np.repeat(rows, len(pdgids_in))
    species = np.tile(pdgids_in, len(rows))
    # the chunk's materials (density, Z, A): Geant4 builds their physics tables once, instead of at every change
    chunk_materials = np.unique(np.stack((density[rows], atomic_number[rows], mass_number[rows]), axis=1), axis=0)
    data = pyg4lego.run_simulation(
        n_events_per_item // len(pdgids_in), pos, mom, energy,
        random_energy_emax=energy_max,
        random_energy_emin=energy_min,
        random_gun=True,
        density=density[items],
        atomic_number=atomic_number[items],
        mass_number=mass_number[items],
        size=np.unique(size[rows]),   # pyg4lego takes one cube edge per call: a chunk holds one material's items
        random_energy=True,
        SourceParticles=species,
        preregistered_materials=chunk_materials,
    )
    missing = [k for k in np.hstack(cond_scalars) if k not in data["per_event"]]
    if missing:   # here, not in the merge after every chunk has run
        raise ValueError(f"pyg4lego wrote no per_event {missing}, which cond_scalars needs: this pyg4lego lacks main's "
                         "writeout of Z, A and Size (f3d358e)")
    data.pop("seed", None)   # the run's Geant4 seed (pyg4lego since a483579), the one entry that is no group
    data = {group: {k: torch.as_tensor(v) for k, v in arrays.items()} for group, arrays in data.items()}
    if "per_slab" in data:   # per-layer E_dep (slab geometry): stored as a 4th tensor next to (f, m, am)
        data["per_event"]["E_dep_layers"] = data["per_slab"]["E_dep"]
    # float64 up to pack: a nucleus' 10-digit PDG id (100ZZZAAAI) is not exact in float32
    cut = GetLEGOData(cutoff_mev=energy_min, min_particles=0, dtype=torch.float64)
    torch.save(cut(data), chunk_file(out_dir, chunk))


def print_stats(out_dir: str) -> None:
    """Prints the outgoing multiplicity, and how many events a cap on it (``MAX_OUT``) would drop.

    Used for deciding how many particles an event of the dataset may have (``main``).
    """
    n_out = torch.cat(outgoing_counts(out_dir))
    print(f"{len(n_out)} events, outgoing mean {n_out.float().mean():.2f}, max {int(n_out.max())}")
    for cap in (32, 64, 96, 128, 160, 192, 256):
        dropped = n_out > cap
        print(f"MAX_OUT {cap:4d} drops {int(dropped.sum()):8d} events ({dropped.float().mean():.5f})")


def merge(out_dir: str, max_out: float = float("inf")) -> None:
    """Preps and packs the events of at most ``max_out`` outgoing particles, and writes the dataset.

    The raw events of one chunk are in memory at a time. ``DataPrep`` works per event, so this gives what one call over
    all events would. Only whether ``Size`` holds a cube's edge or a cuboid's three is decided by the first chunk
    (``DataPrep.fit_size_to_layout``).

    Used for turning the simulated events into a dataset that the models can train on (``main``).
    """
    torch.set_num_threads(8)   # torch defaults to every core; on a busy box the extra threads only spin-wait
    prep = DataPrep({   # no max_energy: the file keeps every energy in MeV (DataPrep.norm_e scales them at load time)
        "cutoff_mev": energy_min, "proj_ray": True, "cond_scalars": cond_scalars, "cuboid_dim": cuboid_dim,
        "manifold": [{"name": "euclidean", "dim": 1}, {"name": "sphere", "dim": 3}, {"name": "sphere", "dim": 3}],
    })
    n_out   = outgoing_counts(out_dir)   # per chunk
    all_out = torch.cat(n_out)
    L       = 1 + int(all_out[all_out <= max_out].max())   # the particles of the longest event that is kept
    chunks, edep_excess, out_excess = [], {}, {}
    for chunk in range(n_chunks):
        packed, chunk_edep_excess, chunk_out_excess = prep_chunk(prep, out_dir, chunk, n_out[chunk] <= max_out, L)
        chunks.append(packed)
        keep_largest(edep_excess, chunk_edep_excess)
        keep_largest(out_excess, chunk_out_excess)
    events = concat(chunks)
    del chunks
    # in random order: they come by chunk and density point
    events = events.select(torch.randperm(len(events), generator=torch.Generator().manual_seed(0)))
    events.shuffled = True   # temporary: these two lines become ``events = events.in_random_order()``
    torch.save(events.to_dict(), f"{out_dir}/data_packed.pt")
    write_meta(out_dir, events, prep.cond_dims, edep_excess, out_excess)


def write_meta(out_dir: str, events: PackedData, cond_dims: dict | None, edep_excess: dict, out_excess: dict) -> None:
    """Writes the dataset's ``meta.json``; ``edep_excess`` and ``out_excess`` as in ``prep_chunk``.

    Part of ``merge``.
    """
    species = events.pdgids.unique()
    meta = {
        "ntokens": events.L,
        "particles": species[species != 0].tolist(),   # nuclei included
        "particles_in": pdgids_in.tolist(),
        "max_energy": energy_max,                      # the default of a fresh model
        "cutoff_mev": energy_min,
        "cond_scalars": cond_scalars,
        "energy_kin": True,
        "cuboid_dim": cuboid_dim,
        "cond_dims": cond_dims or {},                  # {"Size": 3}: a cuboid's edges, as the data decided
        "n_edep_layers": None if events.edep_layers is None else events.edep_layers.shape[1],
        "edep_excess_max_mev": dict(sorted(edep_excess.items())),
        "out_excess_max_mev": {pid: dict(sorted(row.items())) for pid, row in sorted(out_excess.items())},
        "format": "packed",
        "n_events": len(events),
    }
    with open(f"{out_dir}/meta.json", "w") as file:
        json.dump(meta, file, ensure_ascii=True, indent=4)


# ---- plumbing --------------------------------------------------------------------------------------------------------

def chunk_file(out_dir: str, chunk: int) -> str:
    """Returns the path of a chunk's file. Shared by ``simulate``, ``prep_chunk`` and ``outgoing_counts``."""
    return f"{out_dir}/chunks/chunk_{chunk}.pt"


def outgoing_counts(out_dir: str) -> list[torch.Tensor]:
    """Returns the number of outgoing particles of each chunk's events.

    mmap reads the attention masks alone. The merge reads a whole chunk, for which a plain load is faster on GPFS.

    Shared by ``merge`` and ``print_stats``.
    """
    counts = []
    for chunk in range(n_chunks):
        _particles, _m, am, _per_event = torch.load(chunk_file(out_dir, chunk), weights_only=False, mmap=True)
        counts.append(am.sum(1) - 1)   # without the incoming particle
    return counts


def prep_chunk(prep: DataPrep, out_dir: str, chunk: int, keep: torch.Tensor, L: int) -> tuple:
    """Preps and packs the events ``keep`` of a chunk, each padded to ``L`` particles.

    Part of ``merge``, which runs it once per chunk.

    Returns:
        ``(events, edep_excess, out_excess)``: the packed events, and their largest E_dep - E_in per incoming pdgid
        and E_out - E_in per pair of pdgids (``DataPrep.edep_excess_max``, ``out_excess_max``).
    """
    particles, m, am, per_event = torch.load(chunk_file(out_dir, chunk), weights_only=False)
    n_pad     = max(0, L - particles.shape[1])
    particles = F.pad(particles[keep, :L], (0, 0, 0, n_pad), value=float("nan"))
    m         = F.pad(m[keep, :L], (0, n_pad))
    am        = F.pad(am[keep, :L], (0, n_pad))
    per_event = {k: v[keep] for k, v in per_event.items()}
    f, m, am, *edep_layers = prep((particles, m, am, per_event))
    del particles, per_event
    events = pack(f, m, am, len(cond_scalars) + 1, *edep_layers)
    return events, prep.edep_excess_max(f), prep.out_excess_max(f)


def keep_largest(table: dict, other: dict) -> None:
    """Keeps in ``table`` the larger of its own and ``other``'s entry for each key, in nested tables too; in place.

    Part of ``merge``.
    """
    for key, value in other.items():
        if isinstance(value, dict):
            keep_largest(table.setdefault(key, {}), value)
        else:
            table[key] = max(table.get(key, 0.0), value)


if __name__ == "__main__":
    if sys.argv[1:] and sys.argv[1].startswith("-"):   # --help, not a directory
        sys.exit(__doc__)
    main(*(sys.argv[1:] or [os.environ.get("LEGO_DATA_DIR", ".")]))
