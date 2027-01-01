"""Trains the flow (``LEGOLtng``) or a multiplicity model (``mm_conf.kind``) from a YAML config.

```
python scripts/train.py <config>
```

Rank 0 saves ``{"state_dict", "config"}`` as ``<run.name>.pt``; a flow's config carries the fitted base head and the
learned loss weights. With ``run.ema_decay`` that is the trained weights, and ``<run.name>_ema.pt`` the weight average.
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))   # for _config: python adds a script's folder itself, runpy does not
from _config import ROOT, ckpt_dir, config_path, data_dir, read_config

parser = argparse.ArgumentParser(description="Train from a YAML config (see configs/).")
parser.add_argument("config", type=Path, help="config name (configs/<name>.yaml) or path to a YAML file")
CONFIG = parser.parse_args().config
cfg = read_config(CONFIG)
if cfg["logging"]["comet"]:
    import comet_ml  # noqa: F401  must precede torch/lightning for auto-logging

import lightning as ltng
import torch
from lightning.pytorch.callbacks import LambdaCallback, ModelCheckpoint
from torch.optim.swa_utils import get_ema_multi_avg_fn

from legofmt.cfm.project_model import compiled, uncompiled
from legofmt.main.checkpoint import continue_from, flow_checkpoint, uncompiled_state
from legofmt.main.modules import LEGOLtng
from legofmt.multiplicity.training import build_mult_ltng


def main(run: dict, log_conf: dict, config: dict) -> None:
    """Trains the model of ``config`` as the section ``run`` says, and saves it.

    Used for getting the trained models that generate events (run by hand).
    """
    set_up_torch(run)
    complete(config, run)
    logger  = make_logger(log_conf, run["name"])
    record(config, run, logger, comet=log_conf["comet"])
    trained = {}   # with run.ema_decay: the trained weights, which the average replaces when fit ends
    model   = make_model(run, config)
    shards  = model.rc.shards if run["train_model"] == "fm" else None   # a multiplicity model reads its shards at once
    trainer = make_trainer(run, logger, make_callbacks(run, trained), shards)
    if run.get("data_seed") is not None:
        torch.manual_seed(int(run["data_seed"]))
    trainer.fit(model=model, ckpt_path=run.get("resume_ckpt"))
    if trainer.is_global_zero:   # one writer: concurrent torch.save to one path can corrupt it
        save(model, run, trained)


def make_model(run: dict, config: dict):
    """Constructs the model the run trains; loads ``resume_from``'s weights and compiles it where ``run`` says so.

    Used for training the flow and the multiplicity models with one script (``main``).
    """
    if run.get("init_seed") is not None:
        ltng.seed_everything(int(run["init_seed"]), workers=True)
    model = LEGOLtng(config) if run["train_model"] == "fm" else build_mult_ltng(config)
    if run.get("resume_from"):
        continue_from(model, run["resume_from"])
    if run["compile"] == "model":
        compile_model(model, run)
    # resume_ckpt: a Lightning checkpoint (optimizer, scheduler, epoch) to continue from. fit restores it only after
    # setup, so freeze the base head here: otherwise setup pretrains a new one that the restore then overwrites.
    if run.get("resume_ckpt") and hasattr(model, "base_head"):
        model.base_head.requires_grad_(False)
    return model


def compile_model(model, run: dict) -> None:
    """Compiles what every training step calls: the flow's field and base, or the multiplicity model's network.

    The field runs as CUDA graphs, one launch per call, recorded for every batch shape; not with
    ``accumulate_grad_batches``, where the next micro-batch's replay overwrites outputs that a backward still reads. One
    dynamic graph for all shapes takes their place on ROCm, which has no CUDA graphs (``compiled``), and with the flow
    map (``psd_fac``): its teachers run another number of events every step, unless ``len_mode: pack`` rounds it.

    Part of ``make_model``.
    """
    is_flow     = isinstance(model, LEGOLtng)
    many_shapes = is_flow and model.rc.psd_fac > 0 and model.rc.len_mode != "pack"
    model.model = compiled(model.model, dynamic=many_shapes or bool(torch.version.hip),
                           cuda_graphs=is_flow and not many_shapes and run["accumulate_grad_batches"] == 1)
    if is_flow:   # sampling the base: fused kernels instead of ~100 small eager ones
        model._sample_prior = torch.compile(model._sample_prior)


def make_trainer(run: dict, logger, callbacks: list, shards: int | None) -> ltng.Trainer:
    """Constructs the trainer: wraps Lightning's ``Trainer``.

    ``run.epochs`` counts passes over the dataset, ``run.max_steps`` optimizer steps: the first of the two limits ends
    the fit and the LR schedule. The flow reads one of a dataset's ``shards`` in each of Lightning's epochs, so there
    are ``epochs * shards`` of them.

    Used for running the training on the GPUs and for as many steps as the config says (``main``).
    """
    return ltng.Trainer(
        max_epochs=run["epochs"] * (shards or 1),
        max_steps=run.get("max_steps") or -1,
        reload_dataloaders_every_n_epochs=1 if shards else 0,
        accelerator="gpu",
        devices=run["devices"],
        num_nodes=run["nodes"],
        precision=run["precision"],
        strategy=run["strategy"],
        logger=logger,
        val_check_interval=run["val_check_interval"],
        limit_val_batches=run["limit_val_batches"],
        gradient_clip_val=run["gradient_clip_val"],
        accumulate_grad_batches=run["accumulate_grad_batches"],
        callbacks=callbacks,
    )


def make_callbacks(run: dict, trained: dict) -> list:
    """Returns the callbacks of two ``run`` keys.

    ```
    ckpt_every_n_steps   a Lightning checkpoint every N optimizer steps, all kept (scripts/ckpt_to_pt.py turns a flow's
                         into a .pt)
    ema_decay            a weight EMA, the average in those checkpoints' state_dict. fit ends by copying it into the
                         model: the trained weights are kept in ``trained`` first
    ```

    Used for getting more models out of a run than just the last one (``main``).
    """
    callbacks = []
    if run.get("ckpt_every_n_steps"):
        callbacks.append(ModelCheckpoint(save_top_k=-1, every_n_train_steps=int(run["ckpt_every_n_steps"]),
                                         filename="{epoch}-{step}"))
    if run.get("ema_decay"):
        from lightning.pytorch.callbacks import WeightAveraging   # Lightning >= 2.6

        def keep_trained(_trainer, model) -> None:
            trained.update({k: v.detach().clone() for k, v in model.state_dict().items()})

        callbacks.append(LambdaCallback(on_train_end=keep_trained))
        # use_buffers=False copies the buffers: averaged, the species table's PDG ids would round to other species. The
        # average is a lerp, which keeps a frozen tensor exact. device: the callback is set up before the model moves to
        # the GPU, and an average on the CPU would slow down every step.
        callbacks.append(WeightAveraging(device="cuda", use_buffers=False,
                                         multi_avg_fn=get_ema_multi_avg_fn(float(run["ema_decay"]))))
    return callbacks


def save(model, run: dict, trained: dict) -> None:
    """Saves the model as ``<run.name>.pt``.

    An ``ema_decay`` run's model holds the average now: that is ``<run.name>_ema.pt``, and the ``trained`` weights are
    ``<run.name>.pt``.

    Used for generating events with the trained model later on (``main``).
    """
    config = model.rc.config
    config["dl_conf"]["lds_args"]["data"] = "<dataset_path>"
    config["additional"]["comet_exp_key"] = None
    model._opt_eval()
    model.model = uncompiled(model.model)   # keep state_dict keys free of the compile wrapper
    folder = Path(ckpt_dir(run))
    folder.mkdir(parents=True, exist_ok=True)

    if trained:
        states = {f"{run['name']}_ema": model.state_dict(), run["name"]: uncompiled_state(trained)}
    else:
        states = {run["name"]: model.state_dict()}
    for name, state in states.items():
        if isinstance(model, LEGOLtng):
            ckpt = flow_checkpoint(state, config)
        else:
            ckpt = {"state_dict": {k: v.cpu() for k, v in state.items()}, "config": config}
        torch.save(ckpt, folder / f"{name}.pt")


# ---- plumbing --------------------------------------------------------------------------------------------------------

def set_up_torch(run: dict) -> None:
    """Sets torch's threads, default dtype, matmul precision and number of compiled graphs.

    Used for training faster than torch's default settings allow (``main``).
    """
    if "OMP_NUM_THREADS" not in os.environ:
        torch.set_num_threads(8)
    torch.set_default_dtype(getattr(torch, run["dtype"]))
    torch.set_float32_matmul_precision(run["matmul_precision"])
    if run["compile"]:
        from torch import _dynamo
        _dynamo.config.recompile_limit = 128   # a graph per (length bucket, plain or flow-map step); beyond it: eager


def complete(config: dict, run: dict) -> None:
    """Completes the config for this run: the data's directory and the loaders' seed.

    Used for loading the dataset that the config names (``main``).
    """
    dl_conf = config["dl_conf"]
    dl_conf["lds_args"]["data"] = data_dir(config)
    if run.get("data_seed") is not None:   # the shuffle order, identical on every DDP rank
        dl_conf["seed"] = int(run["data_seed"])


def make_logger(log_conf: dict, name: str):
    """Constructs the logger: wraps Lightning's ``CometLogger`` or ``CSVLogger``; False without either.

    Used for following the loss and the metrics of a run (``main``).
    """
    if log_conf["comet"]:
        from lightning.pytorch.loggers import CometLogger
        return CometLogger(api_key=os.environ["COMET_API_KEY"], project=log_conf["project"],
                           workspace=os.environ.get("COMET_WORKSPACE"), mode="get_or_create", name=name)
    if log_conf.get("csv_dir"):
        from lightning.pytorch.loggers import CSVLogger
        return CSVLogger(save_dir=log_conf["csv_dir"], name=name)
    return False


def record(config: dict, run: dict, logger, comet: bool) -> None:
    """Writes how the run was started into ``config.additional``, and the config to the logger.

    Used for finding out later how a model was trained, and with which code (``main``).
    """
    try:
        git_rev = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        git_rev = None
    config.setdefault("additional", {}).update(
        epochs=run["epochs"],
        precision=f"{run['precision']}, {torch.get_float32_matmul_precision()}",
        comet_exp_key=getattr(logger, "_experiment_key", None),
        git_rev=git_rev,
    )
    if logger:
        logger.log_hyperparams(config)
    if comet:
        logger.experiment.log_asset(str(config_path(CONFIG)), file_name=config_path(CONFIG).name)


main(cfg["run"], cfg["logging"], cfg["config"])
