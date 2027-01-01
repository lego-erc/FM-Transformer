# legofmt

`legofmt` generates the events of a Geant4 simulation: one particle enters a cuboid of material, and the model returns
the particles that leave it and the energy it deposits there (`E_dep`). It is a Riemannian flow-matching transformer,
conditioned on the incoming particle and on the material (density, atomic and mass number, size).

- [How it works](#how-it-works)
- [Install](#install)
- [Generate events](#generate-events)
- [Train](#train)
- [The data](#the-data)
- [The config](#the-config)
- [Development](#development)

---

## How it works

Two models generate an event, one after the other (`GenerateOut`, `legofmt/main/generate.py`):

1. The **multiplicity model** samples how many particles of each species leave the cuboid, or (with
   `mm_conf.passthrough_head`) that the incoming particle passes through without interacting. There are two kinds
   (`mm_conf.kind`): `ar` (`MultModel`) counts one species after the other, `count_flow` (`CountFlow`) samples all
   counts at once.
2. The **flow** (`Flow`, `legofmt/cfm/flow.py`) generates these particles and `E_dep` together. A particle is a point on
   `Euclidean(1) × Sphere(3) × Sphere(3)`: its energy, the direction of its momentum, the direction of its exit point.

```
incoming particle, material
  │  _to_flow_scales  onto the flow's scales; the position moved on to where the straight line leaves the cuboid
  │  sample_counts    the multiplicity model: pass-through or not, the count per species
  │  build_batch      one token per outgoing particle, one for E_dep
  │  Flow.forward     x_0 from the event's prior, integrated along dx/dt = v(x, t) from t = 0 to 1
  │  finish_flow      corrections: E_dep held at the most the event can deposit, exit points moved onto their face
  ▼  decode           MeV and mm                                                              (physical=True)
event
```

One training step of the flow (`TrainStep`, `legofmt/main/train_step.py`):

```
x_1, x_0   an event of the data, and a sample of its prior (legofmt/base/); with ot_coupling the particles of the two
           are paired by optimal transport
x_t        the geodesic from x_0 to x_1 at a random time t; u_t its velocity there
loss       the mean |v(x_t, t) - u_t|² of each loss cell: energy, momentum, position, and with edep_cell E_dep (else in
           the energy cell); with learned_loss_weights each is weighted by its own learned variance
           + the flow-map term (psd_fac): a large step lands where two half steps do, so few solver steps suffice
```

The docstring of `legofmt/__init__.py` is the map of the package; the docstring of each module holds its formulas.

---

## Install

[pixi](https://pixi.sh) builds the environments of `pixi.toml`, each with this package in it:

```
pixi run python ...                   generates and trains: Linux, a GPU with CUDA 13
pixi run -e train-comet python ...    the same, and logs to Comet
pixi run -e ci python ...             the tests, and generation on the CPU: Linux or macOS
```

On Linux without a GPU (a login node) `CONDA_OVERRIDE_CUDA=13.0` has to be set, else pixi refuses all three.

---

## Generate events

```python
import torch
from legofmt.main.generate import GenerateOut

device = "cuda" if torch.cuda.is_available() else "cpu"
gen = GenerateOut("flow.pt", "mult.pt", device=device)     # the two checkpoints

event = gen.gen_model_w_g4_args(
    n       = 1000,                                 # events per incoming particle
    pos     = torch.tensor([[0.0, 0.0, -50.0]]),    # (B, 3), where it enters [mm], the cuboid centred at 0
    mom     = torch.tensor([[0.0, 0.0, 1.0]]),      # (B, 3), its direction; the length is ignored
    energy  = torch.tensor([300.0]),                # (B,), its kinetic energy [MeV]
    pdgids  = torch.tensor([11]),                   # (B,), its PDG id: an electron
    density = torch.tensor([8.96]),                 # (B,), the material: density [g/cm³], atomic and mass number,
    Z       = torch.tensor([29.0]),
    A       = torch.tensor([63.55]),
    size    = torch.tensor([100.0]),                # (B,), and the cube's edge [mm]; (B, 3): a cuboid's three edges
    physical=True,
)

event["E_dep"]                         # (1000,) [MeV]
event["pdgid"][event["mask"]]          # the outgoing particles of all events, one after the other
event["E_kin"][event["mask"]]          # [MeV]; also "direction" (unit vectors) and "position" [mm]
```

An argument has `B` rows, or one that serves all; the output has `B * n`. Every name in the flow's `cond_scalars` is
needed. `physical=True` returns named quantities in MeV and mm; `GenerateOut.__call__` lists them all.

**The model's own output.** Without `physical` the result stays on the flow's scales, as the evaluation package
`lego-eval` reads it:

```python
out = gen.gen_model_w_g4_args(...)
out["per_particle"]["Outgoing"]        # (B * n, slots, 8), the tokens (see "The data"); also "Incoming". Channel 7 is
                                       # the species' index, 0 in an empty slot; gen.pdgids_of turns it into the PDG id
out["per_event"]["E_dep"]              # (B * n,), normalised, not MeV; also the conditioning scalars by name

sols, mask, attn_mask = gen(cond)      # cond: (B, n_cond + 7), [*cond_scalars, p (3) with |p| = E, x (3), PDG id]
```

**Options of a call.** `passthrough=False` samples interacting events only; `gt_mult` takes the counts from the caller
instead of the multiplicity model; `rng=EventRNG(keys, seed)` (`legofmt/rng.py`) makes every random number a function of
its event, so that two models can be compared event by event. `passthrough_prob_w_g4_args` returns the probability of a
pass-through. The solver's options can be changed in a loaded flow, e.g. to 8 Euler steps:
`gen.model.rc.odeint_conf.update(method="euler", step_size=0.125)`.

---

## Train

```
python scripts/preflight.py fm_default      checks the data, the devices and the config, without a GPU
python scripts/train.py fm_default          trains; the argument is a path, or a name in configs/
bash scripts/submit_slrm.sh fm_default      the same as a SLURM job; fill in the script's paths first
```

Before a first run set `dl_conf.lds_args.data`, `run.devices` and, to train without Comet, `logging.comet: false`. A
file `.env` next to `pixi.toml` may hold `LEGO_DATA_DIR` (default `./data/`), `LEGO_CKPT_DIR` (`./checkpoints/`) and,
for Comet, `COMET_API_KEY` and `COMET_WORKSPACE`.

| Config | Model |
|---|---|
| `configs/fm_default.yaml` | the flow |
| `configs/mult_default.yaml` | the multiplicity model `ar` |
| `configs/count_flow_default.yaml` | the multiplicity model `count_flow` |

A run ends with one file, `<run.name>.pt`: `{"state_dict", "config"}`. The config carries everything the weights need:
the fitted prior (`base_conf.base_head`), the learned loss weights, the vocabulary of species. `GenerateOut` loads two
such files. `LEGOLtng(torch.load(path))` and `build_mult_ltng(torch.load(path))` build the model of one; given a bare
config, they build a fresh model.

Without the script:

```python
import lightning as ltng
import torch
import yaml
from legofmt.main.checkpoint import flow_checkpoint
from legofmt.main.modules import LEGOLtng

config = yaml.safe_load(open("configs/fm_default.yaml"))["config"]
config["dl_conf"]["lds_args"]["data"] = "data/rp_010726"   # the whole path: the script would add $LEGO_DATA_DIR

model = LEGOLtng(config)
ltng.Trainer(max_epochs=10, accelerator="gpu", devices=1).fit(model)
torch.save(flow_checkpoint(model.state_dict(), model.rc.config), "flow.pt")
```

### `run` and `logging`

These two sections of the YAML belong to `scripts/train.py`; the third, `config`, is the model's.

| Key | Effect |
|---|---|
| `train_model` | `fm` or `mult` |
| `name`, `ckpt_dir` | the saved file and its directory; without `ckpt_dir`: `$LEGO_CKPT_DIR/flow/` or `/mult/` |
| `devices`, `nodes`, `strategy`, `precision`, `gradient_clip_val`, `accumulate_grad_batches`, `val_check_interval`, `limit_val_batches` | as in Lightning's `Trainer` |
| `matmul_precision`, `dtype`, `compile` | torch's matmul precision and default dtype; `compile: model` compiles the network |
| `epochs`, `max_steps` | passes over the dataset (of a multiplicity model: over its `lds_args.shard`), optimizer steps: the first limit that is reached ends the run |
| `init_seed` | the seed of the initial weights; under DDP the training noise starts from it too |
| `data_seed` | the seed of the shuffle, and on one device of the training noise |
| `resume_from` | starts with the weights of a `.pt` file or of a Lightning checkpoint |
| `resume_ckpt` | goes on from a Lightning checkpoint, at the batch where it stopped: weights, optimizer, schedule, step and epoch |
| `ckpt_every_n_steps` | keeps a Lightning checkpoint every N steps, under `logging.csv_dir` or else the working directory; `scripts/ckpt_to_pt.py RUN.ckpt OUT.pt` turns a flow's into a `.pt` |
| `ema_decay` | averages the weights (Lightning >= 2.6): validation sees the average, the run saves it as `<name>_ema.pt` |
| `logging.comet`, `logging.project` | logs to Comet; key and workspace come from `.env` |
| `logging.csv_dir` | without Comet: logs to a `metrics.csv` under this directory |

The weight average has no bias correction: after `n` steps it still holds a share `decay^n` of the first weights. Read
it from about `4.6 / (1 - decay)` steps on, where that share is 1 %. `ckpt_to_pt.py --ema` takes the average from a
Lightning checkpoint.

A flow config is written for one GPU: with N `run.devices` the total batch is N times larger, and
`legofmt.config.scale_batch` sets the learning rates and steps for it. `run.batch_scale: k` sets another total batch (8
GPUs with k = 4), `false` keeps the config's values as they are, `bs` then per GPU. k = 4 with a cooldown over half the
run kept W, and test MSE within 0.3 %, in 3.2 times fewer steps (128x6 and 280x10); other k are not thoroughly tested.
Outside SLURM `scripts/train.py` starts one process per GPU itself.

---

## The data

```
Geant4 events ─► GetLEGOData ─► DataPrep.prep ─► pack ─► data_packed.pt, meta.json         scripts/gen_data.py
                 the cutoff     tokens, in MeV   no padding

data_packed.pt ─► load_dataset ─► batches of tokens on the model's scales                  LEGOLtng, MultTraining
                  norm_e
```

`python scripts/gen_data.py OUT` makes a dataset. It simulates the events with `pyg4lego`, which `pixi.toml` does not
install; the materials, sizes and energies stand at the top of the script. A dataset is a directory with two files:

- `data_packed.pt`: the tokens of all events without their padding, every energy in MeV (`legofmt/data/load/packed.py`).
- `meta.json`: what a fresh config takes from the data: the species (`particles`, `particles_in`), `ntokens`,
  `max_energy`, `cutoff_mev`, `cond_scalars`, `cond_dims`, and the largest energies above `E_in`
  (`edep_excess_max_mev`, `out_excess_max_mev`), which set the margins of the energy scales.

A large dataset may be split into shards: with `shards: N` in `meta.json` its files are `data_packed_00.pt`,
`data_packed_01.pt`, …. The flow trains on one shard after the other, so each must hold an equal, random share of the
events (no script here splits them).

### An event as tokens

`DataStruct(f, m, am)` (`legofmt/data/struct.py`) holds a batch:

| Field | Shape | |
|---|---|---|
| `f` | `(B, L, 8)` | the tokens |
| `m` | `(B, L)` | 1 where the flow generates the token, 0 where it is given |
| `am` | `(B, L)` | True on a real token, False on padding |

```
token  0               Density                          given
       1               E_dep                            generated
       2 .. n_prefix-1 the other conditioning scalars   given
       n_prefix        the incoming particle            given
       n_prefix+1 ..   the outgoing particles           generated, then padding
```

| Channel | A particle | Another token |
|---|---|---|
| `0` | its energy, on `[0, 1]` | its value; a token of several values holds them in channels `0`, `1`, … |
| `1:4` | the unit direction of its momentum | `1` |
| `4:7` | the unit direction of its position: where it leaves the surface; of the incoming particle, where its straight line would | `1` |
| `7` | its species: the PDG id, or its index in the vocabulary (`pdgid_is_idx`) | `0` |

The table in `legofmt/data/scales.py` holds the formulas of the energy scales. Read a tensor by name, with `_F(f)` or a
`DataStruct`, not by index: `_F(f).out_energy`, `.out_mom`, `.edep`, `.cond("Size")`, … are views of it. The layout
follows from `cond_scalars` and is one for the whole process: the last model or loader that was built has set it
(`set_layout`).

`cond_scalars` lists the conditioning scalars, one token each; an entry that is itself a list shares one token:
`["Density", ["Z", "A"], "Size"]` is three tokens. `Size` is a cube's edge, or a cuboid's three edges: the data decides
(`cond_dims`). A cuboid is stored with its axes relabelled so that its edges run longest first.

---

## The config

`config` has a section per part of the model, and a checkpoint stores it as it was resolved. A key that is absent takes
its default. A misspelt key is ignored without a message; only `model_args` and `opt_conf` refuse it.

| Section | Sets | Its keys |
|---|---|---|
| `dl_conf` | the dataset and its batches | [below](#dl_conf), `ResolvedLEGOConfig` |
| `model_conf` | the flow: the energy scales, the loss, the flow map, the frame | [below](#model_conf), `ResolvedLEGOConfig` |
| `model_conf.model_args` | the flow's network | [below](#model_confmodel_args) |
| `base_conf` | the prior that the flow starts from | [below](#base_conf) |
| `odeint_conf` | the solve at generation: method, steps, grouping, compilation | `SolveOptions` |
| `mm_conf` | the multiplicity model | [below](#mm_conf), `ResolvedMultConfig` |
| `opt_conf` | the optimizer and the schedule of either model | [below](#opt_conf) |
| `val_conf` | validation | [below](#val_conf) |
| `additional` | a record of the run; read back: `precision`, `x_transformers_version`, and of `data_meta` its `shards` | |

The three classes are the tables at the top of `legofmt/config.py`: a line per option with its default and its meaning.
The sections below hold the other keys, most of them filled in from the dataset or read by another module. The rules
between options are in `legofmt/config_checks.py`.

Settings for a purpose; a key without a section belongs to `model_conf`:

| For | Set |
|---|---|
| few solver steps (4 to 8) | `psd_fac: 0.5`, `psd_long_n_steps: 4`, `psd_short_n_steps: 8`, `psd_cell_weights: true`, `model_args.step_cond: true`; at generation `odeint_conf: {method: euler, step_size: 0.125}` (the default: 25 midpoint steps) |
| thin targets, whose survivors lose little energy and turn by mrad | `dir_zoom: 3.0e-3`, `dir_zoom_mag: 10`, `energy_zoom: 3.0e-3`, `energy_zoom_mag: 10`. `zoom_fn: sinh` has its inverse in closed form; its effect on the metrics is not measured yet |
| lines in the outgoing energy (511 keV) | `model_args.energy_feats: {n_freq: 16, f_max: 1024.0}` |
| events of very different lengths | `dl_conf.len_buckets: auto`, `dl_conf.len_mode: pack`, `dl_conf.len_max_tokens`; at generation `odeint_conf.len_mode: pack` |
| events of more than ~500 particles | `ot_coupling: sinkhorn` |
| a large vocabulary of species (`ar`) | `mm_conf.sample_tail: 0.0`: with the default a species that is in fewer than 1 of 1000 events of the same incoming particle is never generated |
| pass-through events | `mm_conf.passthrough_head: true`: the multiplicity model samples them; without it no event is flagged, and `passthrough_prob_w_g4_args` returns 0. For the flow `exclude_passthrough: true`: it does not train on them |
| short events | `model_args.cond_pool: true`: the conditioning scalars as one token |
| fast generation | `odeint_conf.fwd_compile: true`, `odeint_conf.amp: bf16`, `mm_conf.fwd_compile: true` |

### `dl_conf`

| Key | Default | Effect |
|---|---|---|
| `lds_args.data` | | the dataset's directory, under `$LEGO_DATA_DIR` |
| `lds_args.cutoff_mev` | `meta.json` | the energy cutoff the data was made with [MeV], the lower end of the energy scales; a value here counts only where `meta.json` has none |
| `lds_args.frac` | `1.0` | the share of the events to read |
| `lds_args.shard` | | multiplicity models: the shard to train on, or a list of them |
| `len_buckets` | `null` | the lengths that batches are cut to: `auto` (four per octave) or a list; `len_mode` says how |
| `seed` | `run.init_seed`, else `0` | the seed of the shuffle, the same on every DDP rank; `run.data_seed` replaces it |

### `val_conf`

| Key | Default | Effect |
|---|---|---|
| `val_frac`, `seed` | `0.01`, `0` | the share of the events held out, and the seed that picks them |
| `count_floor` | `0.005` | multiplicity models: a species with a smaller mean count is left out of `val/count_mae` |
| `val_data` | | flow: the directory (its whole path) of a test set to validate on instead, a few batches per check (`legofmt/main/val_metrics.py`) |

### `model_conf`

| Key | Default | Effect |
|---|---|---|
| `manifold` | | the factors of a token's manifold; their dims sum to 7 |
| `max_energy`, `energy_kin`, `cond_scalars`, `cond_dims`, `cuboid_dim` | `meta.json` | what the data was made with; `max_energy` [MeV] is the upper end of the energy scales |
| `out_margin`, `out_excess_mev` | `false`, `meta.json` | the outgoing energy's cap at `E_in` plus the data's largest excess per pair of species; off: at `E_in` (legacy) |
| `edep_log_min` | | the floor of `E_dep`'s log scale [MeV]; none: a linear scale (legacy) |
| `edep_margin`, `edep_excess_mev` | `false`, `meta.json` | `E_dep` on the margin scale, which resolves small deposits, and also those just below the cap, `E_in` plus the largest excess (to within cap / `edep_cap_odds` of it) |
| `edep_margin_species` | all | the incoming species whose `E_dep` is on the margin scale |
| `edep_cap_odds` | | where that scale diverges: at `1 + 1 / edep_cap_odds` times the cap; none: at the cap (legacy) |
| `max_loss_weight_flow`, `max_loss_weight_edep` | `max_loss_weight` | the floor of the learned log-variance of the flow-map term and of the `E_dep` cell |
| `edep_ae` | | `{path: ae.pt}`: also generates `E_dep` per layer, through the autoencoder that `scripts/train_edep_ae.py` trains (`legofmt/cfm/edep_ae.py`) |
| `mask_conf.p_forward` | `1` without `mask_conf` | below 1, a share of the events generates the incoming particle instead (legacy) |

### `model_conf.model_args`

The arguments of `CFMTrafo_x` (`legofmt/cfm/cfm_trafo_x.py`), whose docstring gives the formulas:

| Key | Default | Effect |
|---|---|---|
| `h_dim`, `nlayers`, `nhead`, `ff_mult`, `dropout` | `256`, `4`, `8`, `1`, `0.1` | the encoder's size |
| `in_dim` | `7` | the channels of a token that the network reads |
| `max_seq_l`, `ntypes`, `npdgids` | `meta.json` | the longest event in tokens; the number of token types; the number of species, plus 1 for padding |
| `step_cond` | `false` | the network also reads the step size `d`; the flow-map term needs it |
| `energy_feats` | | `{n_freq, f_max}`: each outgoing particle's `ln E` with its sinusoids |
| `cond_pool` | `false` | the conditioning scalars as one token instead of one each |
| `geom_encoder` | | `{layers: [[thickness, density, Z, A], ...], repeat, tokens, ...}`: a layered target as summary tokens (`legofmt/cfm/geom_encoder.py`) |

A key that is not an argument of `CFMTrafo_x` goes to the x-transformers `Encoder` (`use_adaptive_rmsnorm`,
`attn_qk_norm`, `attn_flash`, …).

### `base_conf`

The prior is the noise that the flow starts from: directions around those of the incoming particle, energies between the
cutoff and the largest possible one (`legofmt/base/gen_base.py`). The recipe is `configs/fm_default.yaml`'s: a head
(`legofmt/base/nn.py`) predicts the parameters of every event's prior. It is fitted by likelihood before the flow
trains, then frozen (`legofmt/base/nn_fit.py`).

| Key | Default | Effect |
|---|---|---|
| `base_head_lik` | `false` | the head; it needs the options that `configs/fm_default.yaml` sets beside it |
| `base_head_hidden` | `[256, 256]` | its widths: the trunk's and each output group's |
| `base_head` | | a fitted head, used as it is: its file, or that of a flow that carries one. Fitted without this run's zooms (`dir_zoom`, `energy_zoom`) it is the wrong prior |
| `kappa`, `sm_scale` | `10`, `0.5` | the width of the angles and of the energies without a head; the head starts from them |
| `e_dep_max` | `1.0` | the largest deposit, on the scale of the E_dep token: the prior is a normal of `logit(E_dep / e_dep_max)` |

The other options (`base_dist`, `bs_frac`, other values of `scale_dist`, the moment head) are legacy:
`legofmt/legacy/gen_base.py`, `legofmt/legacy/base_nn.py`.

### `mm_conf`

| Key | Default | Effect |
|---|---|---|
| `cond_scalars`, `max_energy` | `meta.json` | what the data was made with; `GenerateOut` takes a flow with the same `cond_scalars`, or with more after them |
| `ptypes`, `ptypes_in` | `meta.json` | the outgoing and the incoming species |
| `max_out_particles`, `max_count`, `count_max` | the data | the most particles of an event; the size of the count heads; each species' largest count |
| `pos_scale` | `50.0` | the half-width of the cube that the incoming position is projected onto, or one per axis |
| `model_args` | | the arguments of the x-transformers `Decoder` (`ar`; it needs an adaptive norm, `use_adaptive_rmsnorm: true`) or `Encoder` (`count_flow`) |
| `fwd_compile` | `false` | `GenerateOut` compiles the network |

### `opt_conf`

```yaml
opt_conf:
  opt: muon                    # Muon for the matrices, AdamW for the rest (legofmt/optimizers.py)
  lr: 1.0e-3                   # Muon's; momentum, nesterov, ns_steps, weight_decay
  adamw_lr: 3.0e-3             # AdamW's; adamw_betas, adamw_wd, adamw_eps
  scheduler:
    cls: warmup_cosine         # warmup_frac, eta_min
```

| `scheduler.cls` | After a linear warmup |
|---|---|
| `warmup_cosine` | a cosine to `eta_min` at the run's last step |
| `warmup_linear` | a line to zero at the run's last step |
| `warmup_constant` | the peak learning rate; from `cooldown_start` on, a decay to zero over `cooldown_steps` |

The warmup of `warmup_cosine` is a share of the run (`warmup_frac`), that of the other two a number of `warmup_steps`.
`warmup_constant` with `run.ema_decay` gives usable checkpoints all along one run. For an annealed one at step `b`,
branch off: a run with `resume_ckpt` at step `b`, `cooldown_start: b`, `cooldown_steps: c` (at its default of 0 the
learning rate drops to zero at once) and `max_steps: b + c`. The learned loss weights, the flow map's step gain and the
count heads (of `count_flow` all of its network but the trunk) train on AdamW without weight decay.

### Older checkpoints

Superseded options still run, so that every checkpoint and config keeps working: `legofmt/legacy/` holds them, reached
by the lines marked `# legacy` or as a base class. `legofmt/compat.py` renames older keys and weights when a checkpoint
is loaded. A checkpoint from x-transformers < 2.25.5 gets its `attn_qk_norm_scale` cubed, because the library applied
the scale three times then.

---

## Development

`pixi run -e ci pytest tests/` runs the tests: small models in memory, on the CPU. The few that need a GPU skip without
one; `tests/test_generate.py` runs a published pair of checkpoints, `HF_FLOW_CKPT` and `HF_MULT_CKPT`, when
`HF_FLOW_CKPT_DECOUPLED` is set (the default pair is older than today's token layout).
`tests/test_layering.py` keeps the import order of the package map.
