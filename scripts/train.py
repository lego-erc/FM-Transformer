"""Trains the flow (``LEGOLtng``) or a multiplicity model (``mm_conf.kind``) from a YAML config.

    python scripts/train.py <config>

Rank 0 saves ``{"state_dict", "config"}`` as ``<run.name>.pt``; a flow's config carries the fitted base head and the
learned loss weights. With ``run.ema_decay`` that is the trained weights, and ``<run.name>_ema.pt`` the weight average.
"""

import argparse
import json
import os
import subprocess
from pathlib import Path

import yaml

parser = argparse.ArgumentParser(description="Train from a YAML config (see configs/).")
parser.add_argument("config", type=Path, help="config name (configs/<name>.yaml) or path to a YAML file")
args = parser.parse_args()

ROOT = Path(__file__).resolve().parent.parent

cfg_path = args.config if args.config.suffix else args.config.with_suffix(".yaml")
if not cfg_path.is_file():
    cfg_path = ROOT / "configs" / cfg_path

cfg = yaml.safe_load(cfg_path.read_text())
run, log_conf, config = cfg["run"], cfg["logging"], cfg["config"]

if (ROOT / ".env").is_file():  # optional: LEGO_DATA_DIR, LEGO_CKPT_DIR, the comet key; the environment wins
    for _l in (ROOT / ".env").read_text().splitlines():
        if "=" in _l and not _l.lstrip().startswith("#"):
            _k, _v = _l.split("=", 1)
            os.environ.setdefault(_k.strip(), _v.strip().strip('"\''))

if log_conf["comet"]:
    import comet_ml  # noqa: F401  must precede torch/lightning for auto-logging

import lightning as ltng
import torch
from legofmt.cfm.project_model import uncompiled
from legofmt.compat import dynamic_shape_attention
from legofmt.main.modules import LEGOLtng, flow_checkpoint
from legofmt.config import migrate_loss_weight_keys
from legofmt.multiplicity.count_flow import mult_model

if "OMP_NUM_THREADS" not in os.environ:
    torch.set_num_threads(8)
d_dtype = getattr(torch, run["dtype"])
torch.set_default_dtype(d_dtype)
torch.set_float32_matmul_precision(run["matmul_precision"])

if run.get("compile"):
    import torch._dynamo

    torch._dynamo.config.recompile_limit = 128   # a graph per (length bucket, plain or flow-map step); beyond it: eager

epochs = run["epochs"]
devices = run["devices"]
nodes = run.get("nodes", 1)
name = run["name"]

# the YAML values as the types the models expect
config["dl_conf"]["dtype"] = d_dtype
if "base_conf" in config:  # the flow only: a multiplicity config has no base_conf
    config["base_conf"]["kappa"] = torch.tensor(config["base_conf"]["kappa"])
if "adamw_betas" in config["opt_conf"]:
    config["opt_conf"]["adamw_betas"] = tuple(config["opt_conf"]["adamw_betas"])

dpath_prefix = os.environ.get("LEGO_DATA_DIR", "./data/")
config["dl_conf"]["lds_args"]["data"] = dpath_prefix + config["dl_conf"]["lds_args"]["data"]
meta = Path(config["dl_conf"]["lds_args"]["data"], "meta.json")
shards = json.loads(meta.read_text()).get("shards") if meta.is_file() else None   # one shard per Lightning epoch

if run.get("data_seed") is not None:  # the shuffle order, identical on every DDP rank
    config["dl_conf"]["seed"] = int(run["data_seed"])

# total_steps: a placeholder to construct the scheduler with; configure_optimizers sets the trainer's exact count
scheduler = config["opt_conf"].get("scheduler")
if scheduler is not None and "total_steps" not in scheduler:
    bs = config["dl_conf"]["bs"]
    scheduler["total_steps"] = epochs * int(
        run["dataset_size"] / (bs * len(devices) * nodes * run.get("accumulate_grad_batches", 1))
    )

if log_conf["comet"]:
    from lightning.pytorch.loggers import CometLogger

    logger = CometLogger(
        api_key=os.environ["COMET_API_KEY"],
        project=log_conf["project"],
        workspace=os.environ.get("COMET_WORKSPACE"),
        mode="get_or_create",
        name=name,
    )
elif log_conf.get("csv_dir"):
    from lightning.pytorch.loggers import CSVLogger

    logger = CSVLogger(save_dir=log_conf["csv_dir"], name=name)
else:
    logger = False

config["additional"]["epochs"] = epochs
config["additional"]["precision"] = f"{run['precision']}, {torch.get_float32_matmul_precision()}"
config["additional"]["comet_exp_key"] = getattr(logger, "_experiment_key", None) if logger else None
try:
    git_rev = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
except (subprocess.CalledProcessError, FileNotFoundError):
    git_rev = None
config["additional"]["git_rev"] = git_rev

if logger:
    logger.log_hyperparams(config)
if log_conf["comet"]:
    logger.experiment.log_asset(str(cfg_path), file_name=cfg_path.name)

# run.ckpt_every_n_steps: a Lightning checkpoint every N optimizer steps, all kept (scripts/ckpt_to_pt.py: one as a .pt)
# run.ema_decay: a weight EMA (Lightning >= 2.6), the average in those checkpoints' state_dict
callbacks, trained = [], {}
if run.get("ckpt_every_n_steps"):
    from lightning.pytorch.callbacks import ModelCheckpoint

    callbacks.append(ModelCheckpoint(save_top_k=-1, every_n_train_steps=int(run["ckpt_every_n_steps"]),
                                     filename="{epoch}-{step}"))
if run.get("ema_decay"):   # fit ends by copying the average into the model: the trained weights are kept first
    from lightning.pytorch.callbacks import LambdaCallback, WeightAveraging
    from torch.optim.swa_utils import get_ema_multi_avg_fn

    callbacks += [LambdaCallback(on_train_end=lambda _, m: trained.update(
                      {k: v.detach().clone() for k, v in m.state_dict().items()})),
                  # buffers copied: averaged, the species table's PDG ids round to other species. The average is a lerp,
                  # which keeps a frozen tensor exact. On the GPU: the callback is set up before the model moves there,
                  # and a copy on the CPU takes 5 ms per step instead of 1
                  WeightAveraging(device="cuda", use_buffers=False,
                                  multi_avg_fn=get_ema_multi_avg_fn(float(run["ema_decay"])))]

trainer = ltng.Trainer(
    max_epochs=epochs * (shards or 1),   # epochs: passes over the dataset, all of its shards
    reload_dataloaders_every_n_epochs=1 if shards else 0,
    max_steps=run.get("max_steps") or -1,  # optimizer steps; whichever of the two ends first (and sets the LR schedule)
    accelerator="gpu",
    devices=devices,
    num_nodes=nodes,
    precision=run["precision"],
    strategy=run["strategy"],
    logger=logger,
    val_check_interval=run["val_check_interval"],
    limit_val_batches=run["limit_val_batches"],
    gradient_clip_val=run["gradient_clip_val"],
    accumulate_grad_batches=run.get("accumulate_grad_batches", 1),
    callbacks=callbacks,
)

train_model = run["train_model"]
if run.get("init_seed") is not None:
    ltng.seed_everything(int(run["init_seed"]), workers=True)
compile_mode = run["compile"]  # false | model
model = LEGOLtng(config) if train_model == "fm" else mult_model(config)

resume_from = run.get("resume_from")
if resume_from:
    prev = torch.load(resume_from, map_location="cpu", weights_only=False)
    # a Lightning .ckpt holds the whole module (lv, base_head included), keyed through the compile wrapper
    is_ltng = "pytorch-lightning_version" in prev
    target = model.model.vf if train_model == "fm" and not is_ltng else model
    sd = {k.replace("_orig_mod.", ""): v for k, v in prev["state_dict"].items()}
    incompat = target.load_state_dict(sd, strict=False)
    assert not incompat.unexpected_keys, f"resume_from arch mismatch: {incompat}"
    head = prev.get("config", {}).get("base_conf", {}).get("base_head")   # a flow's .pt holds its head in the config
    if hasattr(model, "base_head") and (is_ltng or head) and not config["base_conf"].get("base_head"):
        if head:   # keep the head the field was trained with: setup does not refit a frozen one
            model.base_head.load_state_dict(head)
        model.base_head.requires_grad_(False)
    prev_mc = migrate_loss_weight_keys(prev.get("config", {}).get("model_conf", {}))   # a multiplicity model has none
    for k, v in prev_mc.get("loss_weights", {}).items():
        if hasattr(model, k):
            getattr(model, k).data.copy_(v)

if compile_mode == "model":  # fm: the ProjectModel as CUDA graphs (one launch per call); mult: the trunk
    # ROCm: no graphs (HIP graph replay segfaults in libamdhip64, ROCm 7.2 / torch 2.12), so one dynamic graph serves
    # every batch shape (the flow-map teachers' event subsets change the number of rows every step). Nor with
    # accumulate_grad_batches: a backward read a graph output that the next micro-batch's replay had overwritten.
    if torch.version.hip:
        dynamic_shape_attention()
    graphs = train_model == "fm" and not torch.version.hip and run.get("accumulate_grad_batches", 1) == 1
    model.model = torch.compile(model.model, dynamic=bool(torch.version.hip),
                                mode="reduce-overhead" if graphs else None)
    if train_model == "fm":  # the base draw: fused kernels instead of ~100 small eager ones
        model._draw_prior = torch.compile(model._draw_prior)

if run.get("data_seed") is not None:
    torch.manual_seed(int(run["data_seed"]))
# resume_ckpt: a Lightning checkpoint (optimizer, scheduler, epoch) to continue from. fit restores it only after
# setup, so freeze the base head here: otherwise setup pretrains a new one that the restore then overwrites.
resume_ckpt = run.get("resume_ckpt")
if resume_ckpt and hasattr(model, "base_head"):
    model.base_head.requires_grad_(False)
trainer.fit(model=model, ckpt_path=resume_ckpt)
if not trainer.is_global_zero:  # one writer: concurrent torch.save to one path can corrupt it
    raise SystemExit(0)

model.rc.config["dl_conf"]["lds_args"]["data"] = "<dataset_path>"
model.rc.config["dl_conf"]["data_path"] = None
model.rc.config["additional"]["comet_exp_key"] = None

# an explicit ckpt_dir is used as is; otherwise $LEGO_CKPT_DIR (or ./checkpoints/) plus flow/ or mult/
ckpt_dir = run.get("ckpt_dir") or os.path.join(os.environ.get("LEGO_CKPT_DIR", "./checkpoints/"),
                                               "flow" if train_model == "fm" else "mult")
os.makedirs(ckpt_dir, exist_ok=True)

model._opt_eval()
model.model = uncompiled(model.model)  # keep state_dict keys free of the compile wrapper


def save(file: str) -> None:
    """Saves the model's current weights: a flow's field, its config carrying the base head and the learned loss
    weights (``flow_checkpoint``); a multiplicity model whole."""
    pt = (flow_checkpoint(model.state_dict(), model.rc.config) if train_model == "fm"
          else {"state_dict": model.state_dict(), "config": model.rc.config})
    torch.save(pt, os.path.join(ckpt_dir, file))


if trained:   # run.ema_decay: the model holds the average now
    save(f"{name}_ema.pt")
    model.load_state_dict({k.replace("_orig_mod.", ""): v for k, v in trained.items()})
save(f"{name}.pt")
