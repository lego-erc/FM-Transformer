"""Checks a training config without a GPU.

It catches what fails before the first CUDA kernel: the data paths, devices against the allocation, ``ckpt_dir``,
optional dependencies, the config's resolution and, with ``--build``, the model's construction. It takes ~30 s, so a
typo does not cost a wait for a GPU.

    CONDA_OVERRIDE_CUDA=13.0 pixi run -e train python scripts/preflight.py <config>

The override is needed only where no GPU is visible (a login node): the cuda-gated environment declares
``cuda = "13.0"``, so a lower value still fails. Exit code 0: clear to submit; 1: at least one blocking problem.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
FAIL, WARN = [], []


def bad(m):  FAIL.append(m); print(f"  FAIL  {m}")
def warn(m): WARN.append(m); print(f"  warn  {m}")
def ok(m):   print(f"  ok    {m}")


ap = argparse.ArgumentParser()
ap.add_argument("config", help="bare name (-> configs/<name>.yaml) or a path")
ap.add_argument("--build", action="store_true",
                help="also construct the model on CPU (slower; catches shape errors)")
args = ap.parse_args()

cfg_path = Path(args.config)
cfg_path = cfg_path if cfg_path.suffix else cfg_path.with_suffix(".yaml")
if not cfg_path.is_file():
    cfg_path = ROOT / "configs" / cfg_path
if not cfg_path.is_file():
    print(f"  FAIL  config not found: {args.config}"); sys.exit(1)
ok(f"config {cfg_path}")

env_file = ROOT / ".env"
if env_file.is_file():
    for _l in env_file.read_text().splitlines():
        if "=" in _l and not _l.strip().startswith("#"):
            k, v = _l.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"\''))
    ok(f".env read from {env_file}")
else:
    warn(f"no .env at {env_file}; LEGO_DATA_DIR/LEGO_CKPT_DIR fall back to defaults")

cfg = yaml.safe_load(cfg_path.read_text())
run, config = cfg["run"], cfg["config"]
train_model = run.get("train_model", "fm")
print(f"\n[run] name={run.get('name')}  train_model={train_model}  epochs={run.get('epochs')}")

# ---- data -----------------------------------------------------------------
prefix = os.environ.get("LEGO_DATA_DIR", "./data/")
dpath = Path(prefix + config["dl_conf"]["lds_args"]["data"])
print(f"\n[data] LEGO_DATA_DIR={prefix}")
meta = None
if not dpath.is_dir():
    bad(f"data dir missing: {dpath}")
else:
    ok(f"data dir {dpath}")
    mp = dpath / "meta.json"
    pp = dpath / "data_packed.pt"           # what load_dataset loads when the dir has both
    if not pp.is_file():
        pp = dpath / "data_prepped.pt"
    if not mp.is_file():
        bad(f"meta.json missing: {mp}")
    else:
        meta = json.loads(mp.read_text())
        ok(f"meta.json: ntokens={meta['ntokens']} species={len(meta['particles'])} "
           f"particles_in={meta.get('particles_in')} max_energy={meta.get('max_energy')}")
    shards = (meta or {}).get("shards")
    listed = config["dl_conf"]["lds_args"].get("shard")
    if shards:   # one file per shard: the flow holds one at a time, the count model those of lds_args.shard, joined
        missing = [k for k in range(shards) if not (dpath / f"data_packed_{k:02d}.pt").is_file()]
        if missing:
            bad(f"{len(missing)} of {shards} shard files missing in {dpath}, e.g. data_packed_{missing[0]:02d}.pt")
        else:
            ok(f"{shards} shards (data_packed_00.pt ...)")
        if train_model == "mult" and listed is None:
            bad("the count model needs lds_args.shard on a sharded folder: a shard, or a list of shards to join")
        pp = dpath / "data_packed_00.pt"
    if not pp.is_file():
        bad(f"neither data_packed.pt nor data_prepped.pt in {dpath}")
    else:
        gb = pp.stat().st_size / 1e9
        ok(f"{pp.name} {gb:.1f} GB")
        nranks = len(run.get("devices", [0])) or 1
        need = gb * nranks * (len(listed) if isinstance(listed, list) else 1)
        warn(f"load_dataset torch.loads {pp.name} per rank with no mmap: "
             f"~{need:.0f} GB across {nranks} rank(s) -- size --mem accordingly")

mc = config.get("model_conf", {})
if meta and train_model == "fm" and "max_energy" in mc:
    if float(mc["max_energy"]) != float(meta.get("max_energy", -1)):
        warn(f"max_energy {mc['max_energy']} != dataset's {meta.get('max_energy')}: fine for a MeV file "
             "(norm_e normalises at load); a pre-split, already-normalised file must match")
    else:
        ok(f"max_energy matches dataset ({mc['max_energy']})")
if meta and train_model == "fm" and mc.get("out_margin") and "out_excess_max_mev" not in meta:
    bad("model_conf.out_margin needs a dataset that stores the outgoing energy in MeV (meta.json out_excess_max_mev): "
        "regenerate it with scripts/gen_data.py")

# ---- devices vs allocation ------------------------------------------------
dev = run.get("devices")
print(f"\n[devices] config devices={dev}")
if isinstance(dev, list):
    ntpn = os.environ.get("SLURM_NTASKS_PER_NODE")
    if ntpn and int(ntpn) != len(dev):
        bad(f"len(devices)={len(dev)} != SLURM_NTASKS_PER_NODE={ntpn} (DDP will hang or idle GPUs)")
    elif ntpn:
        ok(f"len(devices)={len(dev)} matches SLURM_NTASKS_PER_NODE")
    else:
        warn(f"len(devices)={len(dev)}; not under SLURM here -- it must equal "
             f"--ntasks-per-node AND --gres=gpu:N on the target node")
    if max(dev) >= len(dev):
        warn(f"device indices go up to {max(dev)}; a node with only {len(dev)} GPUs "
             f"exposes 0..{len(dev)-1} and Lightning will refuse")
    if run.get("strategy") == "ddp" and len(dev) == 1:
        warn("strategy: ddp with a single device pulls in NCCL for nothing; use 'auto'")

# ---- checkpoint destination ----------------------------------------------
ckpt_dir = run.get("ckpt_dir") or os.path.join(
    os.environ.get("LEGO_CKPT_DIR", "./checkpoints/"), "flow" if train_model == "fm" else "mult")
print(f"\n[ckpt] dir={ckpt_dir}")
try:
    os.makedirs(ckpt_dir, exist_ok=True)
    probe = Path(ckpt_dir) / ".preflight_write_probe"
    probe.touch(); probe.unlink()
    ok("ckpt_dir exists and is writable")
except Exception as e:
    bad(f"ckpt_dir not writable ({type(e).__name__}: {e}) -- this fails AFTER training completes")
target = Path(ckpt_dir) / f"{run.get('name')}.pt"
if target.exists():
    warn(f"{target.name} already exists and WILL be overwritten (train.py does a bare torch.save)")

# ---- schedule / walltime -------------------------------------------------
sched = config.get("opt_conf", {}).get("scheduler")
ts = None
if sched is not None and "total_steps" not in sched and isinstance(dev, list):
    bs = config["dl_conf"]["bs"]
    ts = run["epochs"] * int(run["dataset_size"] / (bs * len(dev)))
    ok(f"total_steps~{ts} (epochs {run['epochs']} x dataset {run['dataset_size']} / (bs {bs} x {len(dev)})); "
       "fit replaces it with the trainer's exact step count")

# ---- optional-dependency gates ------------------------------------------
print("\n[deps]")
if train_model == "fm" and mc.get("ot_coupling"):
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

# ---- resolve (+ optionally build) on CPU --------------------------------
if not FAIL:
    print("\n[resolve]")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    try:
        config["dl_conf"]["lds_args"]["data"] = str(dpath)
        if ts is not None:
            sched["total_steps"] = ts
        if train_model == "fm":
            from legofmt.config import resolve_legoltng_config
            rc = resolve_legoltng_config(config)
            ok(f"resolved: max_seq_l={rc.max_seq_l} npdgids={rc.model_args['npdgids']} "
               f"n_prefix={rc.n_prefix} cond_scalars={rc.cond_scalars}")
            if args.build:
                from legofmt.main.modules import LEGOLtng
                m = LEGOLtng(config)
                ok(f"model built on CPU: {sum(p.numel() for p in m.parameters()):,} params")
        else:
            from legofmt.config import resolve_mult_config
            rc = resolve_mult_config(cfg if "state_dict" in cfg else {"config": config})
            ok(f"resolved: species={rc.max_seq_len} max_particles={rc.max_particles} "
               f"in_dim={rc.in_dim} ptypes_in={rc.ptypes_in.tolist()}")
            if args.build:
                from legofmt.multiplicity.count_flow import mult_model
                m = mult_model({"config": config})
                ok(f"model built on CPU: {sum(p.numel() for p in m.parameters()):,} params")
    except Exception as e:
        bad(f"{type(e).__name__}: {e}")

print(f"\n==== {len(FAIL)} blocking, {len(WARN)} warning(s) ====")
sys.exit(1 if FAIL else 0)
