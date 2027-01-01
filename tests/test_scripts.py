"""Tests for ``scripts/``: the ones that share ``scripts/_config.py`` start from any launcher."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("script", ["train.py", "preflight.py", "train_edep_ae.py"])
def test_a_launcher_can_start_the_script(script) -> None:
    """``runpy.run_path`` does not put the script's folder on ``sys.path``, as ``python <script>`` does."""
    launcher = "import runpy, sys; del sys.argv[0]; runpy.run_path(sys.argv[0], run_name='__main__')"
    done = subprocess.run([sys.executable, "-c", launcher, str(ROOT / "scripts" / script), "--help"], text=True,
                          capture_output=True, env={**os.environ, "PYTHONPATH": str(ROOT)})
    assert done.returncode == 0, done.stderr
