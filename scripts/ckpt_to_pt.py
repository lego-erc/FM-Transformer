"""Turns a flow run's Lightning checkpoint (``run.ckpt_every_n_steps``, ``resume_ckpt``) into the flow's checkpoint
``{"state_dict", "config"}`` that ``LEGOLtng(...)`` and ``GenerateOut`` load.

    python scripts/ckpt_to_pt.py RUN.ckpt OUT.pt
"""

import argparse

import torch

from legofmt.main.modules import flow_checkpoint

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("ckpt", help="a Lightning checkpoint of a flow run")
parser.add_argument("out", help="the .pt to write")
args = parser.parse_args()

ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
if "legofmt_config" not in ck:
    raise SystemExit(f"{args.ckpt}: no legofmt_config (saved before LEGOLtng.on_save_checkpoint stored it)")
pt = flow_checkpoint(ck["state_dict"], ck["legofmt_config"])
torch.save(pt, args.out)
print(f"{args.out}: {len(pt['state_dict'])} tensors of step {ck.get('global_step')}")
