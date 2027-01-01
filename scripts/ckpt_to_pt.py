"""Makes the flow's checkpoint, which ``LEGOLtng`` and ``GenerateOut`` load, from a run's Lightning checkpoint.

```
python scripts/ckpt_to_pt.py RUN.ckpt OUT.pt [--ema]
```

OUT holds the trained weights, or with ``--ema`` their average, which the checkpoints of a ``run.ema_decay`` run hold
too. ``run.ckpt_every_n_steps`` keeps such checkpoints along a run.
"""

import argparse

import torch

from legofmt.main.checkpoint import flow_checkpoint


def main(ckpt: str, out: str, ema: bool) -> None:
    """Writes the flow's checkpoint ``{"state_dict", "config"}`` of the Lightning checkpoint ``ckpt`` to ``out``.

    Used for generating events with any checkpoint of a run, finished or not (run by hand).
    """
    saved = torch.load(ckpt, map_location="cpu", weights_only=False)
    if "legofmt_config" not in saved:
        raise SystemExit(f"{ckpt}: no legofmt_config (a multiplicity run's checkpoint, or one of an older legofmt)")
    has_average = "current_model_state" in saved   # an ema_decay run's
    if ema and not has_average:
        raise SystemExit(f"{ckpt}: no weight average (the run had no run.ema_decay)")

    if has_average and not ema:
        weights = saved["current_model_state"]   # the trained ones, next to the average in state_dict
    else:
        weights = saved["state_dict"]
    flow = flow_checkpoint(weights, saved["legofmt_config"])
    torch.save(flow, out)
    print(f"{out}: {len(flow['state_dict'])} tensors, {'average' if ema else 'trained'} weights of step "
          f"{saved.get('global_step')}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("ckpt", help="a Lightning checkpoint of a flow run")
    parser.add_argument("out", help="the .pt to write")
    parser.add_argument("--ema", action="store_true", help="the weight average (run.ema_decay) instead")
    args = parser.parse_args()
    main(args.ckpt, args.out, args.ema)
