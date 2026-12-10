"""Turns a flow run's Lightning checkpoint (``run.ckpt_every_n_steps``, ``resume_ckpt``) into the flow's checkpoint
``{"state_dict", "config"}`` that ``LEGOLtng(...)`` and ``GenerateOut`` load.

    python scripts/ckpt_to_pt.py RUN.ckpt OUT.pt [--ema]

The trained weights; ``--ema``: the weight average of a ``run.ema_decay`` run, which its checkpoints hold as
``state_dict`` (the trained weights as ``current_model_state``).
"""

import argparse

import torch

from legofmt.main.modules import flow_checkpoint

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("ckpt", help="a Lightning checkpoint of a flow run")
parser.add_argument("out", help="the .pt to write")
parser.add_argument("--ema", action="store_true", help="the weight average (run.ema_decay) instead")
args = parser.parse_args()

ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
if "legofmt_config" not in ck:
    raise SystemExit(f"{args.ckpt}: no legofmt_config (saved before LEGOLtng.on_save_checkpoint stored it)")
averaged = "current_model_state" in ck
if args.ema and not averaged:
    raise SystemExit(f"{args.ckpt}: no weight average (the run had no run.ema_decay)")
state = ck["current_model_state"] if averaged and not args.ema else ck["state_dict"]
pt = flow_checkpoint(state, ck["legofmt_config"])
torch.save(pt, args.out)
print(f"{args.out}: {len(pt['state_dict'])} tensors, {'average' if args.ema else 'trained'} weights of step "
      f"{ck.get('global_step')}")
