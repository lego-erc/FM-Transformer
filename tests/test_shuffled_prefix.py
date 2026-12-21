"""A ``shuffled`` packed file (``scripts/gen_data.py``, ``scripts/shuffle_packed.py``): ``load_dataset``'s ``frac``
takes its first events, a random subset read from the start of the file only."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import torch

from test_helpers import write_two_dirs
from test_load_fraction import _run, _write_mev_file
from legofmt.data.load.packed import PackedData, load_dataset

ROOT = Path(__file__).resolve().parents[1]


def _equal(a: PackedData, b: PackedData) -> bool:
    """Whether two datasets hold the same events, field by field, bit by bit (NaN padding too; ``shuffled`` aside)."""
    da, db = a.to_dict(), b.to_dict()
    da.pop("shuffled", None), db.pop("shuffled", None)
    bits = lambda t: t.contiguous().view(torch.uint8)   # noqa: E731
    return da.keys() == db.keys() and all(
        torch.equal(bits(v), bits(db[k])) if isinstance(v, torch.Tensor) else v == db[k] for k, v in da.items())


def _shuffle(src, dst) -> None:
    """Runs ``scripts/shuffle_packed.py`` on this checkout's ``legofmt``."""
    subprocess.run([sys.executable, str(ROOT / "scripts" / "shuffle_packed.py"), str(src), str(dst)],
                   check=True, env={**os.environ, "PYTHONPATH": str(ROOT), "OMP_NUM_THREADS": "4"})


def _read(path) -> PackedData:
    return PackedData.from_dict(torch.load(path, weights_only=False))


def test_shuffle_script_permutes_and_marks(tmp_path) -> None:
    _, pk, _ = write_two_dirs(tmp_path)
    whole = _read(pk / "data_packed.pt")
    _shuffle(pk / "data_packed.pt", tmp_path / "shuffled.pt")
    out = _read(tmp_path / "shuffled.pt")
    assert out.shuffled and not whole.shuffled and not (tmp_path / "shuffled.pt.part").exists()
    assert "shuffled" not in whole.to_dict()   # an unshuffled file stays readable by a legofmt from before the field
    assert _equal(out, whole.select(torch.randperm(len(whole), generator=torch.Generator().manual_seed(0))))


def test_shuffled_frac_is_the_files_start(tmp_path) -> None:
    """A fraction of a shuffled file is its first events, a smaller one the start of a larger one; an unshuffled file
    keeps its fixed random subset."""
    _, pk, _ = write_two_dirs(tmp_path)
    _shuffle(pk / "data_packed.pt", tmp_path / "shuffled.pt")
    shuffled = _read(tmp_path / "shuffled.pt")
    half, quarter = (load_dataset(str(tmp_path / "shuffled.pt"), frac=f) for f in (0.5, 0.25))
    assert _equal(half, shuffled.select(torch.arange(len(shuffled) // 2)))
    assert _equal(quarter, half.select(torch.arange(len(quarter))))
    plain = load_dataset(str(pk / "data_packed.pt"), frac=0.5)
    assert not _equal(plain, load_dataset(str(pk / "data_packed.pt")).select(torch.arange(len(plain))))


def test_shuffled_frac_reads_only_the_files_start(tmp_path) -> None:
    """2 % of a shuffled file reads the start of each stored tensor only: the same events, bit for bit, as 2 % of the
    file before the shuffle (whose random subset touches most of the file's pages), at under half its peak memory."""
    plain, shuffled = tmp_path / "plain.pt", tmp_path / "shuffled.pt"
    _write_mev_file(plain)
    _shuffle(plain, shuffled)
    a, b = _run("new", shuffled, 0.02), _run("new", plain, 0.02)
    assert a["sha"] == b["sha"] and a["peak_kb"] < 0.5 * b["peak_kb"], (a["peak_kb"], b["peak_kb"])
