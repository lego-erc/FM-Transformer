"""``load_dataset`` of a fraction maps the file and normalises only the subset: equal to the whole file read,
normalised and then cut, at under half its peak memory."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import torch

from legofmt.data.load.packed import PackedData, load_dataset
from test_helpers import PACKED_COND, packed_prep, write_two_dirs

N_EVENTS, N_OUT = 200_000, 20
FRAC = 0.02   # a mapped file counts the pages it touched (16 around each read) in its RSS: 0.1 of the events touch most


def _write_mev_file(path) -> None:
    """Writes a packed file of ``N_EVENTS`` events of ``N_OUT`` outgoing particles, the energies in MeV."""
    g = torch.Generator().manual_seed(0)
    n_out = torch.randint(N_OUT // 2, N_OUT * 3 // 2, (N_EVENTS,), generator=g)
    offsets = torch.nn.functional.pad((n_out + 1).cumsum(0), (1, 0))
    R = int(offsets[-1])
    tokens = torch.nn.functional.normalize(torch.randn(R, 8, generator=g), dim=-1)
    tokens[:, 0] = 11 + 50 * torch.rand(R, generator=g)                  # outgoing energies, MeV
    tokens[offsets[:-1], 0] = 200.0                                      # incoming energies
    tokens[:, 7] = 22.0
    tokens[offsets[:-1], 7] = 2212.0
    prefix = torch.rand(N_EVENTS, len(PACKED_COND) + 1, generator=g) * 10 + 1
    pk = PackedData(prefix=prefix, tokens=tokens, offsets=offsets, pad_e0=torch.full((N_EVENTS,), float("nan")),
                    pad_token=torch.ones(8), prefix_token=torch.ones(8), n_prefix=len(PACKED_COND) + 1,
                    L=int(n_out.max()) + len(PACKED_COND) + 2, edep_layers=torch.rand(N_EVENTS, 3, generator=g) * 30,
                    out_energy_mev=True)
    torch.save(pk.to_dict(), path)


# The reference: the whole file read, normalised, then the subset taken (the old load_dataset). It runs in a process of
# its own so that its peak RSS is its own.
_RUN = textwrap.dedent("""
    import hashlib, json, sys
    import torch
    sys.path.insert(0, "tests")
    from test_helpers import packed_prep
    from legofmt.data.load.packed import PackedData, load_dataset
    from legofmt.rng import fixed_shuffle

    mode, path, frac = sys.argv[1], sys.argv[2], float(sys.argv[3])
    prep = packed_prep()

    def hwm():   # peak resident set, kB
        return int([l for l in open("/proc/self/status") if l.startswith("VmHWM")][0].split()[1])

    open("/proc/self/clear_refs", "w").write("5")   # the peak from here on, not the imports'
    base = hwm()
    if mode == "old":
        ev = PackedData.from_dict(torch.load(path, map_location="cpu", weights_only=False))
        ev.norm_e(prep)
        if frac < 1.0:
            ev = ev.select(fixed_shuffle(len(ev))[:int(len(ev) * frac)])
    else:
        ev = load_dataset(path, prep=prep, frac=frac)
    peak = hwm() - base
    sha = {k: hashlib.sha1(v.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
           for k, v in ev.to_dict().items() if isinstance(v, torch.Tensor)}
    print(json.dumps({"sha": sha, "n": len(ev), "mev": ev.out_energy_mev, "peak_kb": peak}))
""")


def _run(mode: str, path, frac: float) -> dict:
    out = subprocess.run([sys.executable, "-c", _RUN, mode, str(path), str(frac)], capture_output=True, text=True,
                         check=True, env={**os.environ, "OMP_NUM_THREADS": "4"},
                         cwd=Path(__file__).resolve().parents[1])   # the legofmt of this checkout
    return json.loads(out.stdout.splitlines()[-1])


def _sha1(path) -> str:
    with open(path, "rb") as fh:
        return hashlib.file_digest(fh, "sha1").hexdigest()


def test_load_dataset_frac_memory(tmp_path) -> None:
    """A fraction loads equal to the old path's subset, field by field, from a file the load leaves unwritten, at under
    half its peak memory; all of the events load equal too."""
    path = tmp_path / "data_packed.pt"
    _write_mev_file(path)
    before = _sha1(path)
    old, new = _run("old", path, FRAC), _run("new", path, FRAC)
    assert new["sha"] == old["sha"] and new["n"] == old["n"] == int(N_EVENTS * FRAC) and not new["mev"]
    assert new["peak_kb"] < 0.5 * old["peak_kb"], (new["peak_kb"], old["peak_kb"])
    full_old, full_new = _run("old", path, 1.0), _run("new", path, 1.0)
    assert full_new["sha"] == full_old["sha"] and not full_new["mev"]
    assert _sha1(path) == before   # the normalisation in place wrote to private pages only


def test_a_fraction_keeps_no_page_of_the_file(tmp_path) -> None:
    """A fraction owns its tensors: the mapped file is released once it is loaded, so that rewriting the file does not
    kill a run that reads it (SIGBUS)."""
    _, pk, _ = write_two_dirs(tmp_path)
    ds = load_dataset(str(pk), prep=packed_prep(), frac=0.5)
    with open("/proc/self/maps") as fh:
        assert os.path.realpath(pk / "data_packed.pt") not in fh.read() and len(ds) > 0
