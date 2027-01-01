"""Trains the autoencoder of the E_dep layers (``legofmt/cfm/edep_ae.py``) that a flow's config names.

```
python scripts/train_edep_ae.py <flow config> [--K 16] [--steps 20000]
```

Run it before that flow's training. It reads the events with a deposit from the flow's own training split, so that the
flow's validation events stay unseen, and writes ``{"config", "state_dict"}`` to ``model_conf.edep_ae.path``.
"""

import argparse
import copy
import sys
import time
from pathlib import Path

import torch
from torch import Tensor

sys.path.append(str(Path(__file__).parent))   # for _config: python adds a script's folder itself, runpy does not
from _config import data_dir, read_config
from legofmt.cfm.edep_ae import LOG_OFFSET, EdepLayerAE
from legofmt.data.scales import EnergyScales   # temporary, as the two lines marked below
from legofmt.main.modules import LEGOLtng

DEVICE = "cuda"


def main(config: dict, args: argparse.Namespace) -> None:
    """Fits the autoencoder that the flow config ``config`` names, and saves it.

    Used for generating the deposit of every layer, not only the total (run by hand).
    """
    deposits = training_deposits(config).to(DEVICE)
    print(f"{deposits.shape[0]} training events with a deposit, {deposits.shape[1]} layers", flush=True)

    torch.manual_seed(0)
    sizes = {"n_layers": deposits.shape[1], "K": args.K, "hidden": args.hidden, "n_mix": args.n_mix}
    ae = EdepLayerAE(**sizes).to(DEVICE)
    fit(ae, deposits, args.steps, args.bs, args.lr)
    set_scales(ae, deposits)

    path = Path(config["model_conf"]["edep_ae"]["path"])
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": sizes, "state_dict": {k: v.cpu() for k, v in ae.state_dict().items()}}, path)
    print(f"saved {path}", flush=True)


def training_deposits(config: dict) -> Tensor:
    """Returns the per-layer E_dep [MeV], (N, n_layers), of the flow's training events that have a deposit.

    Of a sharded dataset it takes the first shard.

    Used for fitting the autoencoder without showing it the flow's validation events (``main``).
    """
    config = copy.deepcopy(config)
    config["dl_conf"]["lds_args"]["data"] = data_dir(config)
    del config["model_conf"]["edep_ae"]   # it does not exist yet
    (config["opt_conf"].get("scheduler") or {}).setdefault("total_steps", 1)   # temporary: a flow builds its optimizer
    lego = LEGOLtng(config)
    lego.scales = EnergyScales(lego.rc.config["model_conf"], lego.rc.cutoff_mev)   # temporary: a flow has none yet
    lego.setup("fit")                     # without a trainer the base head is not fitted
    deposits = lego.scales.denorm_edep_layer(lego._train_ds.edep_layers.float())
    return deposits[deposits.sum(1) > 0]


def fit(ae: EdepLayerAE, deposits: Tensor, steps: int, bs: int, lr: float) -> None:
    """Minimises ``ae.nll`` on random batches of the ``deposits``: AdamW with a one-cycle schedule.

    Used for generating deposits per layer that look like Geant4's (``main``).
    """
    opt   = torch.optim.AdamW(ae.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05)
    g     = torch.Generator(device=DEVICE).manual_seed(1)
    start = time.time()
    for step in range(steps):
        batch = deposits[torch.randint(0, len(deposits), (bs,), device=DEVICE, generator=g)]
        loss  = ae.nll(batch)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ae.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 2500 == 0 or step == steps - 1:
            print(f"  step {step:6d} {time.time() - start:5.0f}s  nll {loss.item():.4f}", flush=True)


@torch.no_grad()
def set_scales(ae: EdepLayerAE, deposits: Tensor) -> None:
    """Sets the latents' mean and std, on at most 1M events, and each layer's largest log deposit.

    Used for putting the latents on the scale of the noise that the flow starts from (``main``).
    """
    some = deposits[torch.randperm(len(deposits), device=DEVICE)[:1_000_000]]
    z    = torch.cat([ae.enc(torch.log(E + LOG_OFFSET)) for E in some.split(65536)])
    ae.z_mu.copy_(z.mean(0))
    ae.z_sd.copy_(z.std(0).clamp(min=1e-6))
    ae.log_e_max.copy_(torch.log(deposits.amax(0).clamp(min=1e-12)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path, help="flow config (configs/<name>.yaml or a path)")
    parser.add_argument("--K", type=int, default=16, help="latents per event")
    parser.add_argument("--hidden", type=int, default=512, help="width of the MLPs")
    parser.add_argument("--n-mix", type=int, default=8, help="components of each layer's mixture")
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--bs", type=int, default=4096)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()
    main(read_config(args.config)["config"], args)
