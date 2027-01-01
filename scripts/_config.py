"""What the scripts read of a run's YAML config: the file, ``.env``, and the values that follow from them.

Imports no torch: ``comet_ml``, which ``train.py`` imports after ``read_config``, must precede it.
"""

import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent

# what ``run`` takes for these keys when a config leaves them out
RUN_DEFAULTS = {"train_model": "fm", "nodes": 1, "accumulate_grad_batches": 1}


def config_path(config: Path) -> Path:
    """Returns the YAML file ``config``: a path, or a name in ``configs/``; the suffix may be left out.

    Used for starting a script with just the name of a config (e.g. ``read_config``).
    """
    path = config if config.suffix else config.with_suffix(".yaml")
    return path if path.is_file() else ROOT / "configs" / path


def read_config(config: Path) -> dict:
    """Returns the content of ``config_path``, ``run`` with its defaults, and adds ``.env`` to the environment.

    ``.env`` is optional: LEGO_DATA_DIR, LEGO_CKPT_DIR, the comet key. A variable that is set already wins.

    Used for telling a script which model to train, and on which data (e.g. ``scripts/train.py``).
    """
    if (ROOT / ".env").is_file():
        for line in (ROOT / ".env").read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"\''))
    cfg = yaml.safe_load(config_path(config).read_text())
    cfg["run"] = RUN_DEFAULTS | cfg.get("run", {})
    return cfg


def data_root() -> str:
    """Returns the directory of the datasets: ``$LEGO_DATA_DIR``, by default ``./data/``.

    Used for running the same config on several machines, each with its own data folder (e.g. ``data_dir``).
    """
    return os.environ.get("LEGO_DATA_DIR", "./data/")


def data_dir(config: dict) -> str:
    """Returns the directory of the config's dataset: ``dl_conf.lds_args.data`` under ``data_root``.

    Used for naming a dataset in the config without its whole path (e.g. ``scripts/train.py``).
    """
    return os.path.join(data_root(), config["dl_conf"]["lds_args"]["data"])


def ckpt_dir(run: dict) -> str:
    """Returns ``run.ckpt_dir``, or by default ``$LEGO_CKPT_DIR`` (``./checkpoints/``) plus ``flow/`` or ``mult/``.

    Used for saving a model without naming a folder in every config (``scripts/train.py``, ``scripts/preflight.py``).
    """
    if run.get("ckpt_dir"):
        return run["ckpt_dir"]
    root = os.environ.get("LEGO_CKPT_DIR", "./checkpoints/")
    return os.path.join(root, "flow" if run["train_model"] == "fm" else "mult")
