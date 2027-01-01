"""Checks a training config without a GPU.

It catches what fails before the first CUDA kernel: the data paths, devices against the allocation, ``ckpt_dir``,
optional dependencies, the config's resolution and, with ``--build``, the model's construction. A misspelt key is found
in ``model_args`` and ``opt_conf`` only (``--build``): elsewhere it is ignored, and its option takes the default.

```
CONDA_OVERRIDE_CUDA=13.0 pixi run -e train-comet python scripts/preflight.py <config>
```

The override is needed only where no GPU is visible (a login node): the cuda-gated environment declares
``cuda = "13.0"``, so a lower value still fails. Exit code 0: clear to submit; 1: at least one blocking problem.
"""

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))   # for _config: python adds a script's folder itself, runpy does not
from _config import ROOT, ckpt_dir, config_path, data_dir, data_root, read_config

FAIL, WARN = [], []   # the messages of ``bad`` and ``warn``; a FAIL blocks


def bad(m):  FAIL.append(m); print(f"  FAIL  {m}")
def warn(m): WARN.append(m); print(f"  warn  {m}")
def ok(m):   print(f"  ok    {m}")


def main(name: Path, build: bool) -> None:
    """Runs every check on the config ``name``, prints what it finds and exits with the result.

    Used for finding mistakes in a config before waiting for a GPU (run by hand).
    """
    cfg = read(name)
    run, config = cfg["run"], cfg["config"]
    is_flow = run["train_model"] == "fm"
    from legofmt.config import scale_batch
    try:
        scale_batch(cfg)   # as scripts/train.py
    except ValueError as e:
        bad(str(e))
    meta    = check_data(run, config, is_flow)
    if meta and is_flow:
        check_energies(config.get("model_conf", {}), meta)
    check_devices(run)
    check_ckpt_dir(run)
    check_dependencies(cfg, is_flow)
    if not FAIL:
        check_model(config, is_flow, build)
    print(f"\n==== {len(FAIL)} blocking, {len(WARN)} warning(s) ====")
    sys.exit(1 if FAIL else 0)


def read(name: Path) -> dict:
    """Reads the config and ``.env`` and prints what it found; exits if there is no such config.

    A wrapper around ``read_config``.

    Used for checking the same settings that the training will use (``main``).
    """
    if not config_path(name).is_file():
        print(f"  FAIL  config not found: {name}")
        sys.exit(1)
    ok(f"config {config_path(name)}")
    env_file = ROOT / ".env"
    if env_file.is_file():
        ok(f".env read from {env_file}")
    else:
        warn(f"no .env at {env_file}: LEGO_DATA_DIR, LEGO_CKPT_DIR and the comet key come from the environment alone")
    cfg = read_config(name)
    run = cfg["run"]
    print(f"\n[run] name={run.get('name')}  train_model={run['train_model']}  epochs={run.get('epochs')}")
    return cfg


def check_data(run: dict, config: dict, is_flow: bool) -> dict | None:
    """Checks the dataset's directory, and returns its meta.json; None without one.

    Used for noticing a missing or incomplete dataset before the run starts (``main``).
    """
    print(f"\n[data] LEGO_DATA_DIR={data_root()}")
    folder = Path(data_dir(config))
    if not folder.is_dir():
        bad(f"data dir missing: {folder}")
        return None
    ok(f"data dir {folder}")
    meta      = None
    meta_file = folder / "meta.json"
    if meta_file.is_file():
        meta = json.loads(meta_file.read_text())
        ok(f"meta.json: ntokens={meta['ntokens']} species={len(meta['particles'])} "
           f"particles_in={meta.get('particles_in')} max_energy={meta.get('max_energy')}")
    else:
        bad(f"meta.json missing: {meta_file}")

    n_shards = (meta or {}).get("shards")
    lds_args = config["dl_conf"]["lds_args"]
    shard    = lds_args.get("shard")
    if n_shards:
        check_shards(folder, n_shards)
        if not is_flow and shard is None:
            bad("the multiplicity model needs lds_args.shard on a sharded folder: a shard, or a list of shards to join")
    if isinstance(shard, list):   # the multiplicity model joins them
        n_shards_held = len(shard)
    elif n_shards and is_flow:    # one per epoch; while the next is read, the old loaders' workers still hold the last
        n_shards_held = 2
    else:
        n_shards_held = 1
    files_per_rank = n_shards_held * (lds_args.get("frac") or 1.0)
    check_memory(folder, bool(n_shards), count_ranks(run.get("devices")), files_per_rank)
    return meta


def count_ranks(devices) -> int:
    """Returns how many ranks ``run.devices`` starts: a list's length, or the number itself; 1 for "auto" and -1.

    Part of ``check_data``.
    """
    if isinstance(devices, list):
        return max(1, len(devices))
    return devices if isinstance(devices, int) and devices > 0 else 1   # "auto", -1: every GPU of the node


def check_shards(folder: Path, n_shards: int) -> None:
    """Checks that the file of every shard is there. Part of ``check_data``."""
    missing = [k for k in range(n_shards) if not (folder / f"data_packed_{k:02d}.pt").is_file()]
    if missing:
        bad(f"{len(missing)} of {n_shards} shard files missing in {folder}, e.g. data_packed_{missing[0]:02d}.pt")
    else:
        ok(f"{n_shards} shards (data_packed_00.pt ...)")


def check_memory(folder: Path, sharded: bool, n_ranks: int, files_per_rank: float) -> None:
    """Checks the file that ``load_dataset`` would read, and says how much memory the run needs for the events.

    Every one of the ``n_ranks`` ranks holds ``files_per_rank`` such files, whole or in part (``lds_args.frac``).

    Part of ``check_data``.
    """
    from legofmt.data.load.packed import dataset_file
    try:
        file = Path(dataset_file(str(folder), shard=0 if sharded else None))
    except ValueError as e:   # a stale packed file
        bad(str(e))
        return
    if not file.is_file():
        bad(f"no dataset file in {folder}")
        return
    gb = file.stat().st_size / 1e9
    ok(f"{file.name} {gb:.1f} GB")
    warn(f"every rank holds its events in memory: ~{gb * n_ranks * files_per_rank:.0f} GB across {n_ranks} rank(s) "
         "-- size --mem accordingly")


def check_energies(model_conf: dict, meta: dict) -> None:
    """Checks the flow's energy scales against the dataset's.

    Used for noticing before the run that an older dataset does not match the config (``main``).
    """
    ours, theirs = model_conf.get("max_energy"), meta.get("max_energy")
    if ours is None:
        pass   # the dataset's is taken
    elif float(ours) == float(theirs or -1):
        ok(f"max_energy matches dataset ({ours})")
    else:
        warn(f"max_energy {ours} != dataset's {theirs}: fine if it is the larger one and the file is in MeV; an older "
             "file, already normalised, must match")
    if model_conf.get("out_margin") and "out_excess_max_mev" not in meta:
        bad("model_conf.out_margin needs a dataset that stores the outgoing energy in MeV (meta.json "
            "out_excess_max_mev): regenerate it with scripts/gen_data.py")


def check_devices(run: dict) -> None:
    """Checks a list of devices against the SLURM allocation.

    Used for avoiding runs that Lightning refuses to start (``main``).
    """
    devices = run.get("devices")
    print(f"\n[devices] config devices={devices}")
    if not isinstance(devices, list):
        return
    n     = len(devices)
    tasks = os.environ.get("SLURM_NTASKS_PER_NODE")
    if tasks and int(tasks) != n:
        bad(f"len(devices)={n} != SLURM_NTASKS_PER_NODE={tasks}: Lightning will refuse")
    elif tasks:
        ok(f"len(devices)={n} matches SLURM_NTASKS_PER_NODE")
    else:
        warn(f"len(devices)={n}; not under SLURM here -- it must equal "
             f"--ntasks-per-node AND --gres=gpu:N on the target node")
    if max(devices) >= n:
        warn(f"device indices go up to {max(devices)}; a node with only {n} GPUs "
             f"exposes 0..{n - 1} and Lightning will refuse")
    if run.get("strategy") == "ddp" and n == 1:
        warn("strategy: ddp with a single device pulls in NCCL for nothing; use 'auto'")


def check_ckpt_dir(run: dict) -> None:
    """Checks that the trained model can be saved, and what that would overwrite.

    Used for not losing a trained model, neither the new one nor an older one (``main``).
    """
    folder = Path(ckpt_dir(run))
    print(f"\n[ckpt] dir={folder}")
    try:
        folder.mkdir(parents=True, exist_ok=True)
        probe = folder / ".preflight_write_probe"
        probe.touch()
        probe.unlink()
        ok("ckpt_dir exists and is writable")
    except Exception as e:
        bad(f"ckpt_dir not writable ({type(e).__name__}: {e}) -- this fails AFTER training completes")
    target = folder / f"{run.get('name')}.pt"
    if target.exists():
        warn(f"{target.name} already exists and WILL be overwritten (train.py does a bare torch.save)")


def check_dependencies(cfg: dict, is_flow: bool) -> None:
    """Checks that the optional packages this config needs can be imported.

    Used for noticing a missing package before the run starts (``main``).
    """
    print("\n[deps]")
    if is_flow and cfg["config"].get("model_conf", {}).get("ot_coupling"):
        try:
            import torch_linear_assignment  # noqa: F401
            ok("ot_coupling=True and torch_linear_assignment importable")
        except ImportError:
            bad("ot_coupling=True but torch_linear_assignment missing -> on_fit_start raises. "
                "It is a pixi dependency: run `pixi install -e <env>`")
    if cfg.get("logging", {}).get("comet"):
        try:
            import comet_ml  # noqa: F401
            ok("comet: true and comet_ml importable")
        except ImportError:
            bad("comet: true but comet_ml missing -- use a *-comet environment")


def check_model(config: dict, is_flow: bool, build: bool) -> None:
    """Resolves the config, with ``build`` constructs the model too, on the CPU.

    Used for noticing wrong or contradictory options before the run starts (``main``).
    """
    print("\n[resolve]")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    config["dl_conf"]["lds_args"]["data"] = data_dir(config)
    try:
        if is_flow:
            from legofmt.config import resolve_legoltng_config
            rc = resolve_legoltng_config(config)
            ok(f"resolved: max_seq_l={rc.max_seq_l} npdgids={rc.model_args['npdgids']} "
               f"n_prefix={rc.n_prefix} cond_scalars={rc.cond_scalars}")
        else:
            from legofmt.config import resolve_mult_config
            rc = resolve_mult_config(config)
            ok(f"resolved: species={rc.n_ptypes} counts={rc.n_counts} "
               f"in_dim={rc.in_dim} ptypes_in={rc.ptypes_in.tolist()}")
        if build:
            from legofmt.main.modules import LEGOLtng
            from legofmt.multiplicity.training import build_mult_ltng
            model = LEGOLtng(rc.config) if is_flow else build_mult_ltng(rc.config)
            ok(f"model built on CPU: {sum(p.numel() for p in model.parameters()):,} params")
    except Exception as e:
        bad(f"{type(e).__name__}: {e}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("config", type=Path, help="bare name (-> configs/<name>.yaml) or a path")
    ap.add_argument("--build", action="store_true",
                    help="also construct the model on CPU (slower; catches shape errors)")
    args = ap.parse_args()
    main(args.config, args.build)
