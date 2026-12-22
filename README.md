# legofmt

Riemannian continuous flow-matching transformer that generates the outgoing particles of a calorimeter-style
(LEGO/Geant4) shower event from the incoming particle and the material (density, atomic and mass number, size).
Each event has one incoming particle and a variable number of outgoing particles labelled by PDG id.

Generation is **two-stage**:

1. **Multiplicity model** draws how many outgoing particles of each PDG id the event has, and optionally a pass-through
   token ("the primary did not interact"). `mm_conf.kind` picks it: `ar` (`MultModel`, an autoregressive
   `x-transformers` Decoder, one species after the other) or `count_flow` (`CountFlow`, a flow on the counts, all
   species at once).
2. **Flow-matching model** (`LEGOLtng` wrapping the vector field `CFMTrafo_x`, an `x-transformers` Encoder)
   integrates an ODE on `Euclidean(1) × Sphere(3) × Sphere(3)` (energy scalar, momentum direction, surface-position
   direction) for that many outgoing slots, plus the event's `E_dep`.

Both are `lightning.LightningModule`s configured by one nested `config` dict and saved as `{"state_dict", "config"}`.

---

## Quickstart — generate an event

```python
import torch
from legofmt.main.generate import GenerateOut

FLOW_CKPT = "PATH_TO_CHECKPOINTS/flow_ckpt.pt"   # flow-matching checkpoint: {"state_dict", "config"}
MULT_CKPT = "PATH_TO_CHECKPOINTS/mult_ckpt.pt"   # multiplicity checkpoint:  {"state_dict", "config"}
device = "cuda" if torch.cuda.is_available() else "cpu"

gen = GenerateOut(FLOW_CKPT, MULT_CKPT, device=device)

# One incoming particle; n samples are drawn from it.
n       = 1                                  # number of samples              total events will be n * B
pos     = torch.tensor([[0.0, 0.0, -50.0]])  # entry position (on surface)    (B, 3) or (1, 3)
mom     = torch.tensor([[0.0, 0.0, 1.0]])    # direction (auto-normalised)    (B, 3) or (1, 3)
energy  = torch.tensor([300.0])              # incoming energy, MeV           (B,) or (1,)
density = torch.tensor([3.0])                # material density               (B,) or (1,)
size    = torch.tensor([100.0])              # material size (the Size scalar) (B,) or (1,); a cuboid's edges (B, 3)
Z, A    = torch.tensor([29.0]), torch.tensor([63.5])  # atomic / mass number  (B,) or (1,)
pdgids  = torch.tensor([11])                 # a PDG-id, e^- in this case;    (B,) or (1,)

with torch.no_grad():
    out = gen.gen_model_w_g4_args(n, pos, mom, energy, density, size, pdgids, Z=Z, A=A)

# out["per_particle"]["Outgoing"] : [B*n, max_seq_l - n_prefix - 1, 8]   model layout (see Data structure)
# out["per_particle"]["Incoming"] : [B*n, 1, 8]
# out["per_event"]                : {"E_dep", *cond_scalars}   -- E_dep in model normalisation, not MeV
# out["per_voxel"]                : {"E_dep": empty [B*n, 0, 4]}
# out["per_slab"]                 : {"E_dep": per-layer E_dep}, only for a flow with model_conf.edep_ae
print(out["per_particle"]["Outgoing"].shape)
```

Each input has batch size `1` or `B`; `n` samples are drawn per event, so the output has `B*n` rows. `mom` is a
**direction**: it is normalised and scaled by `energy` internally, and `pos` is ray-traced onto the conditioning
cube (the raw `gen(cond)` path below needs energy-scaled momentum). Every name in the flow's `cond_scalars` must be
supplied -- `Density`, `Z`, `A`, `Size` for current checkpoints; a legacy `("Density",)` checkpoint ignores `Z` and
`A`, and one without `Size` takes a single `size`. `passthrough=False` skips the pass-through token;
`passthrough_prob_w_g4_args(...)` returns its probability.

---

## Workflow

```
raw event dict ─► GetLEGOData ─► DataPrep.prep ─► folder/{data_packed.pt, meta.json}         scripts/gen_data.py
                  (cutoff, NaN,    (projx, ray trace,
                   sort)            scalar tokens)

folder ─► load_dataset(folder, prep=DataPrep(cfg)) ─► LEGOLtng / MultModel ─► {"state_dict", "config"}   scripts/train.py
          (DataPrep.norm_e scales the MeV channels at load)

flow + multiplicity checkpoints ─► GenerateOut: sample counts, solve the ODE on the product manifold
```

`load_dataset` reads a folder or a `.pt` path: the packed file as a `PackedData`, normalised by `prep.norm_e` when a
`prep` is given; indexing it with a batch of event indices gives a `DataStruct`.
Superseded inputs (`legofmt/legacy/dataset.py`): a padded `data_prepped.pt`, the padded tuple in memory, and a raw
dict, which needs `prep=DataPrep(config)` and runs `GetLEGOData` + `DataPrep.prep`.

### Training

`python scripts/train.py <config>` (`configs/fm_default.yaml`, `configs/mult_default.yaml`, `configs/count_flow_default.yaml`) is the entry point.
Devices, precision, compile, seeds (`init_seed`, `data_seed`), logging (Comet, or a CSV logger via
`logging.csv_dir`), `ckpt_dir` and resuming (`resume_from`: weights; `resume_ckpt`: a Lightning checkpoint with
optimizer state) come from the YAML's `run` / `logging` sections. `warmup_cosine`'s `total_steps` is the trainer's
exact step count (`run.dataset_size` only sizes a construction placeholder); an optional `run.max_steps` ends
training after that many optimizer steps if `run.epochs` has not, and the schedule then spans exactly those steps.
`run.ckpt_every_n_steps: N` keeps a Lightning checkpoint every N optimizer steps; `scripts/ckpt_to_pt.py RUN.ckpt
OUT.pt` turns one into the flow's `.pt` (the checkpoints carry the config).
`run.ema_decay` (Lightning >= 2.6) keeps a weight EMA: its checkpoints hold the average as `state_dict` and the trained
weights as `current_model_state`, validation sees the average, and the run saves the trained weights as `<name>.pt`
and the average as `<name>_ema.pt` (`ckpt_to_pt.py --ema`: the average). A run that resumes such a checkpoint without
`ema_decay` continues from the trained weights. The average has no bias correction: after n steps it still holds
`decay^n` of the initial weights (8 % at 25k steps with 0.9999), so use it from about `4.6 / (1 - decay)` steps on.
With `warmup_constant` (below) this is the scaling study's protocol: one constant-LR run whose checkpoints are usable
as they are (EMA 0.9993: test MSE 1.098 against 1.143 raw at 38.7k steps on P4), and cooldown branches, each a run
that resumes the checkpoint of step `b` with `cooldown_start: b`, for annealed points (1.082 after the cooldown at
38.7k; the EMA adds nothing there, so score a branch's trained weights).
`run.accumulate_grad_batches > 1` compiles the flow without CUDA graphs: a backward read a graph output that the next
micro-batch's replay had overwritten.
`scripts/preflight.py <config> [--build]` checks data, devices, `ckpt_dir` and config resolution on CPU before you
queue for a GPU; `scripts/submit_slrm.sh <config>` submits a run to SLURM.

The same thing by hand:

```python
import lightning as ltng
import torch
from legofmt.cfm.project_model import uncompiled
from legofmt.main.modules import LEGOLtng

model = LEGOLtng(config)                      # see the config reference below
ltng.Trainer(max_epochs=10, accelerator="gpu", devices=[0, 1, 2, 3], strategy="ddp").fit(model)
model._opt_eval()                             # schedule-free optimizers: switch to the averaged weights
vf_sd = uncompiled(model.model).vf.state_dict()   # model.model is a ProjectModel around the CFMTrafo_x field
torch.save({"state_dict": vf_sd, "config": model.rc.config}, "flow.pt")
```

`scripts/train.py` also writes the frozen base head (`base_conf.base_head`) and the learned loss weights
(`model_conf.loss_weights`) into the saved config; a multiplicity model saves its whole `state_dict()`. `LEGOLtng(ckpt)`
/ `mult_model(ckpt)` reload from the loaded dict (a bare config builds a fresh model).

### Generation — lower-level API

Underneath `gen_model_w_g4_args` (see [Quickstart](#quickstart--generate-an-event)) sits the raw `cond` API:

```python
from legofmt.main.generate import GenerateOut

gen = GenerateOut("flow.pt", "mult.pt", device="cuda",
                  couple_in_out_pdgids=False)  # True: NaN out generated slots whose pdgid is not one of
                                               # the multiplicity model's incoming species (filter_pdgid)

# Raw call: cond is [B, n_cond + 7] = [*cond_scalars, px,py,pz (energy-scaled), x,y,z, pdgid_raw]
# (gen.cond_pid_is_idx = True: the last column is the species' vocabulary index; float32 merges d and t)
sols, mask, attn_mask = gen(cond)              # gen(cond, prepped=False, passthrough=True)
# sols : [B, ntokens, 8]  in the model layout: [energy scalar, mom dir(3), pos dir(3), species' vocabulary index]
# mask / attn_mask : [B, ntokens]

# The outgoing energies in MeV, [B, n_slots]; e_in [B] the incoming energy [MeV], pid_in [B] its raw pdgid
out = sols[:, gen.n_prefix + 1:]
e_mev = gen.dp.denorm_out_energy(out[..., 0], e_in[:, None], pid_in[:, None], gen.pdgids_of(out[..., -1]))
```

`gen(cond, physical=True)` returns a dict of named quantities in MeV and mm instead.

After the solve `GenerateOut` clamps E_dep. With `model_conf.exclude_absorbed`, an event without an outgoing particle
skips the flow and deposits `E_in` (an e+: `E_in + 1.022 MeV`).

Superseded, in `legofmt/legacy/generate.py`: the optional
`odeint_conf.energy_balance` / `exit_consistency`, and `GenerateIn`, the reverse direction (incoming PID from the
outgoing set), which needs a `train_inverse` multiplicity checkpoint.

---

## Data structure

### On disk

Each prepared dataset is a folder containing:

- `data_packed.pt` — the tensors `(f, m, am)` of `DataStruct` without their padding (`legofmt/data/load/packed.py`),
  plus `edep_layers` (per-layer E_dep) when the raw data has one. Every energy (incoming, outgoing, `E_dep`) is
  stored in MeV and put on the model scale at load time by `DataPrep.norm_e`. A dataset from before stores the
  outgoing energy on the legacy log scale `1 - log(E_out / cutoff) / log(E_in / cutoff)`, clamped at `E_in`; a model
  without `out_margin` reads it as before, one with `out_margin` refuses it.
- `meta.json` — `ntokens`, `particles` (sorted outgoing PDG-ids), `particles_in` (incoming PDG-ids the multiplicity
  model knows), `max_energy`, `cutoff_mev`, `cond_scalars`, `energy_kin`, `cuboid_dim`, `n_edep_layers`,
  `edep_excess_max_mev` (per incoming PDG-id, the largest `E_dep - E_in`: the `edep_margin` margin) and
  `out_excess_max_mev` (per incoming and outgoing PDG-id, the largest `E_out - E_in`: the `out_margin` margin).

`ntokens = n_prefix + 1 + max_outgoing`, where `n_prefix = len(cond_scalars) + 1` (one token per entry)
(the conditioning-scalar tokens plus the generated `E_dep` token).

### In memory (`DataStruct`)

`DataStruct(f, m, am, edep_layers=None)` wraps the tensors. `N = ntokens`.

| Field | Shape | Meaning |
|---|---|---|
| `f` (features) | `[B, N, 8]` | Per-slot features, see layout below. |
| `m` (loss mask) | `[B, N]` int | `1` where the slot is a random variable the flow must produce; `0` where it is a condition or pad. |
| `am` (attn mask) | `[B, N]` bool | `True` for valid slots (transformer attention mask). |

Token layout along `N` (slot roles depend on `model_conf.cond_scalars`, default
`("Density",)`; current configs use `("Density", "Z", "A", "Size")`). An entry is one token: a name, or a list of
names whose values the token holds side by side in channels 0, 1, ... (`["Density", ["Z", "A"], "Size"]` is three
tokens). `Size` holds a cube's edge, or a cuboid's three edges (`cond_dims: {Size: 3}`, decided by the data: a
`(N, 3)` Size whose three edges are equal in every event is a cube). A token with several values reaches the field
unprojected (`ProjectModel._prep_x`), and the packed file stores its prefix as `(N, n_prefix, W)`:

```
token 0              : cond_scalars[0] (Density)                    mask=0  attn=1
token 1              : E_dep (normalised) -- generated, not a condition    mask=1  attn=1
tokens 2..n_prefix-1 : cond_scalars[1:] (Z, A, Size, ...)           mask=0  attn=1
token n_prefix       : incoming particle (condition)                mask=0  attn=1
tokens n_prefix+1..  : outgoing particles (RVs, padded)             mask=1  attn=1/0
```

Column layout along the last dim of `f` (8 columns):

| Col | Particle tokens | Scalar tokens |
|---|---|---|
| `0` | energy scalar: `log(E/cutoff)/log(max_energy/cutoff)` clamped to `[0, 1]`; **outgoing tokens store `1 - log(E_out/cutoff)/log(E_in/cutoff)`** (relative to the incoming particle; `E_out >= E_in` clamps to `0`) | the scalar's value |
| `1:4` | unit momentum direction | `1` |
| `4:7` | unit position direction (ray-traced onto the cube surface for the incoming token if `proj_ray=True`) | `1` |
| `7` | pdgid (raw, or a vocab index when `pdgid_is_idx`) | `0` |

`model_in = f[..., 0:7]` — seven columns, and `model_args.in_dim` must be 7. Col 0 is
the flow's energy channel (`Euclidean(1)` factor), not a passthrough.

Always index through `_F(f)` / `DataStruct` (plain slices, not copies); the
layout is process-global state set by `set_layout(cond_scalars)`:

| View | Slice | Description |
|---|---|---|
| `d` / `edep` | `f[..., 0, 0]` / `f[..., 1, 0]` | density and `E_dep` scalars |
| `cond(name)` | `f[..., cond_slot(name), cond_channels(name)]` | any conditioning value by name; three channels for a cuboid's `Size` |
| `pdgids` | `f[..., -1:]` | pdgid column, all tokens |
| `non_p` / `in_p` / `out_p` | tokens `[:n_prefix]` / `[n_prefix]` / `[n_prefix+1:]`, all cols | scalar tokens, incoming, outgoing |
| `non_cc` / `in_cc` / `out_cc` | same tokens, cols `0:7` | the 7-d model block of each token group |
| `model_in` / `energy` | `f[..., 0:7]` / `f[..., 0:1]` | what the vector field sees / its energy channel |

`LEGOLtng.forward` / `GenerateOut` return the same `[B, N, 8]` layout (solved
`model_in` in cols `0:7`, pdgid in col 7, conditioning tokens passed through, NaN
outside `attn_mask`), so the same `_F` views apply to generated samples.

---

## Config reference

The config dict has eight top-level sections (`dl_conf`, `val_conf`,
`base_conf`, `model_conf`, `mm_conf`, `opt_conf`, `odeint_conf`, `additional`).
Any key not listed defaults to the value shown in the source.

### `dl_conf` — dataloader

| Key | Default | Effect |
|---|---|---|
| `lds_args.data` | — | Folder with `data_packed.pt` + `meta.json` (fresh training requires the folder; `load_dataset` also loads a bare `.pt` path). A sharded folder (`meta.json` `shards: N`, files `data_packed_00.pt` ...; each shard a random share of the events) trains on shard `epoch % N` in each epoch, one shard in memory; `run.epochs` then counts passes over all shards. |
| `lds_args.cutoff_mev` | from `meta.json` | Lower bound of the energy normalisation (`log(E/cutoff)/log(max_energy/cutoff)`); the file's value wins. The cut itself is applied at prep time (kinetic energy when `energy_kin`, else `\|p\|`, incoming token included). |
| `lds_args.shard` | — | Multiplicity model: the shard of a sharded folder to train on, or a list of them, joined in memory (the flow takes one per epoch by itself). A run passes `run.epochs * N` times over them unless `run.max_steps` ends it first. |
| `lds_args.min_particles` | `0` | Prep time (raw-dict path): drop events left with at most this many particles, the incoming one counted. |
| `lds_args.frac` | `1.0` | Keep a seeded random fraction of the events; of a file written shuffled (`scripts/gen_data.py`, `scripts/shuffle_packed.py`), its first events, read from the start of each stored tensor only. |
| `lds_args.dtype` | `torch.float32` | Prep time (raw-dict path): cast features to this dtype. |
| `bs` | `2**12` | Batch size. |
| `num_workers` | `4` | `DataLoader` workers (uses `fork` start method if >0). |
| `seed` | `run.data_seed`, else Lightning's global seed, else `0` | Shuffle seed, identical on every DDP rank (`loader_seed`). |
| `len_buckets`, `len_mode`, `len_split`, `len_max_tokens`, `len_pack` | `None`, `"split"`, `8`, `None`, `64` | Length buckets (`"auto"` = four lengths per octave from 8 on: 8, 10, 12, 14, 16, 20, ...; a list is taken as given): run each batch (`"group"`: one bucket per batch, `len_max_tokens` events x length per batch) or each sorted piece of it (`"split"`, `len_split` pieces) at its bucket's padded length. With `"auto"` in `"group"` and `"pack"` mode, a bucket the dataset fills fewer than 16 batches an epoch with is merged into a longer one (`loader.merge_sparse`): left alone, the longest events would never fill a batch. The pack bucket is never merged: merged into the sparse buckets above it, every short event trained unpacked (P4, 09.12). `"pack"` (`legofmt/cfm/packing.py`): the events of at most `len_pack` (default 64) tokens are packed, several per row of `len_pack` slots with attention only within an event; a batch is random such events whose tokens fill 97 % of `len_max_tokens` slots. Longer events are batched as in `"group"` and placed in rows of their bucket's length (about one per row, so that the flow-map teacher's random subsets come in few padded shapes); a warning says when they are more than 1 % of the events. Rows of 64 beat `"group"` on both seeds of the 08.12 A/B (P1) at the same steps per second; not with `geom_encoder` or `edep_ae`. |

### `val_conf` — validation split

`LEGOLtng.setup` / `MultModel.setup` carve a held-out split off the loaded training set (`loader.split_val`: two index views, the events `random_split` would pick).

| Key | Default | Effect |
|---|---|---|
| `val_frac` | `0.01` | Fraction of the dataset held out for validation (at least 1 event). |
| `seed` | `0` | Seed of the split's permutation — reproducible train/val partition. |
| `count_floor` | `0.005` | `MultModel` only: species with a lower mean count are left out of `val/count_mae`. |
| `val_data` | `None` | `LEGOLtng` only: a test-set directory (`data_packed.pt`, `meta.json`; the scaling study's). The flow validates on its scored events instead (the split still leaves training): each check reads the next `limit_val_batches` batches, every `val/*` metric is over the latest pass of each batch, the events are made as `GenerateOut` makes them with the draws keyed on the event and the batch, the MMD is the paired, signed `val/mmd2_*`, and once every batch has been read `val/wass/final` and `val/wass/joint` (all events and per incoming species) are the study's Wasserstein yardstick (`val_metrics.py`). Its value depends on the number of events scored, so it is the study's only on the whole study test set. |

### `base_conf` — flow base distribution

| Key | Default | Effect |
|---|---|---|
| `base_dist` | `"poles"` | Direction prior: `"poles"` (vMF-like around the incoming direction), `"iso"` (isotropic momentum and position), `"iso_pos"` (poles for momentum, isotropic position). |
| `kappa` | `tensor(10.)` | Concentration. Higher → tighter around the pole. Overwritten per event by the learned `base_head` when present. |
| `bs_frac` | `0.0` | `"poles"` only: fraction of events whose outgoing base positions (not momenta) sit around the antipode of the incoming position (backscatter). |
| `tanh_theta` | `False` | Use `π·tanh(N(0,1)/κ)` instead of wrapped-normal θ. |
| `scale_dist` | `"trunc_norm"` | Energy prior: `"trunc_norm"`, `"uniform"`, `"sm_norm"` (`1 - tanh(|N(0,1)|·sm_scale)`), `"logit_norm"`. The learned `base_head` requires `"sm_norm"`. |
| `sm_scale` | `0.5` | `sm_norm` tanh temperature; larger → flatter energy base. Per event from `base_head` when present. |
| `e_dep_max` | `1.0` | Sigmoid scale for the sampled E_dep base value. |
| `base_head` | — | Saved `base_head` state dict (written by training), or the path of a file holding one: a head's state dict, or a flow `.pt` whose config carries one, so that runs share one fitted head. Reloaded frozen — the head is never trained alongside the flow — unless its shape no longer matches the config (`base_head_nout`, `base_head_hidden`, `ang_*` toggled), in which case a fresh head is pretrained; a `base_head_lik` head that does not match raises instead. |
| `base_head_hidden` | `[16]` | Hidden widths of the head (16 under-fits E_dep's prior). |
| `base_head_nout` | `False` | Also feed the outgoing multiplicity and per-pdgid composition to the head; only E_dep's `(mu, sig)` see them. |
| `ang_shape`, `ang_nout`, `ang_species`, `ang_weight` | `False`, `False`, `False`, `1.0` | Angular prior (needs `tanh_theta`): a shape exponent next to `kappa` (two matched moments); `kappa` sees the outgoing set; one `(kappa, pow)` per outgoing species, fitted per slot; weight of the angular moment loss. |
| `base_head_lik` | `False` | One head for every base parameter, fitted by likelihood: per outgoing species the energy prior `u = 1 - tanh(sm·\|z\|^q)` (blind to the outgoing set), the E_dep logit-normal `(mu, sig)` and the angular `(kappa, pow)` (both see it). An MLP that embeds every species (32 channels: the incoming one, the outgoing set, and the outgoing species a parameter is for), with a slope per input and embedding channel in its first layer and one hidden layer per output group, so one more species adds one embedding vector; `base_head_hidden` is `[trunk, group]` (default `[256, 256]`). A head saved with one-hot species (per-primary-species slopes) still loads (`legofmt/legacy/base_nn.py`). Loss: the per-unit mean NLLs of the energy (continuum slots), both angles (outgoing slots; `theta < 3e-4·pi` censored) and E_dep (deposit events), the first two with a `1e-3` uniform outlier. Needs `scale_dist: sm_norm`, `tanh_theta`, `base_head_nout`, `ang_shape`, `ang_nout`, `ang_species`; ignores `ang_weight`; under `dir_zoom` fits the zoomed directions, under `energy_zoom` the zoomed energies. Pretraining (9000 × 16384 tested) standardises the inputs on the training set, then Adam 3e-3, 2 % warmup, cosine to 1 %, grad clip 1. Runs at IEEE fp32 whatever `matmul_precision`. `base_head_params` returns a 6th value, `sm_pow` (`None` for the moment heads). |

### `model_conf` — flow-matching model

Top-level FM options:

| Key | Default | Effect |
|---|---|---|
| `manifold` | — | Required. List of factor dicts whose dims sum to 7, e.g. `[{name: euclidean, dim: 1}, {name: sphere, dim: 3}, {name: sphere, dim: 3}]`. The old eval'd string form (`"ProductManifold([...], (3, 3))"`) still loads with a `DeprecationWarning`. |
| `max_energy` | — | Required (here or in `meta.json`). Upper energy bound (MeV) for the `EnergyProjections` normalisation; with `dl_conf.lds_args.cutoff_mev` (lower bound) it maps physical energy to/from the bounded `[0, 1]` energy scalar. A pure normalisation ceiling: it may exceed the gun energy (E_dep can exceed T_kin). |
| `cond_scalars` | from `meta.json`, else `("Density",)` | Per-event conditioning scalars, one entry per token (a name or a list of names); sets the token layout (see Data structure). |
| `cond_dims` | from `meta.json`, else `{}` | Names with several values: `{Size: 3}` is a cuboid (each event's own edges: the ray trace, the stored position direction, the base head's chord). Written by the data's `DataPrep`, which stores every cuboid with its axes relabelled so that its edges run longest first; `GenerateOut` relabels a caller's cuboid the same way and its output back. |
| `energy_kin` | from `meta.json`, else `True` | Use Geant4's recorded kinetic energy as the energy scalar instead of `|p|` (which saturates for hadrons). |
| `edep_log_min` | `None` | Log-scale the E_dep token: `log(E_dep/edep_log_min)/log(max_energy/edep_log_min)`, clamped to `[0, 1]`; `None` keeps the linear `E_dep/max_energy` (superseded, `legofmt/legacy/norm.py`). |
| `overflow_delta` | `0.0` | Legacy (`legofmt/legacy/train_step.py`). Sentinel offset: zero-valued outgoing-energy cells (the full-energy atom, `E_out >= E_in`) and zero-deposit E_dep targets are written to `-overflow_delta`, so the flow can separate the atom from the continuum. |
| `energy_border` | `False` | The field is evaluated with the energy of the generated outgoing particles held in `[0, 1]`, and an energy outside moves on the straight line that reaches the border at `t = 1`: `v = (border - e) / (1 - t)`. No training path leaves `[0, 1]`, so the field is untrained outside (`legofmt/cfm/project_model.py`). Needs `overflow_delta: 0`. |
| `proj_ray` | `True` (read by `DataPrep` only) | At prep-time, ray-trace the incoming position onto the unit-cube surface via `CubeTrace`. |
| `canon_sym` | `False` | Canonicalise directions onto a reference cube face before the flow and undo it after (`CubeSymmetry`). A cuboid with a three-edge `Size` is also mirrored into the (+, +) quadrant of that face, the three numbers of its `Size` swapped like the axes (`CuboidSymmetry`). A `cuboid_dim` with unequal sides (legacy) turns it off with a warning. |
| `sym_aug` | `False` | With `canon_sym`: a random in-face symmetry per event on top of the canonicalisation (training and generation). |
| `cuboid_dim` | from `meta.json`, else a cube | Legacy (the plate and stack datasets): one fixed shape for every event, for the ray trace and the position direction (that of `x / cuboid_dim`). A three-edge `Size` replaces it; the two together raise. |
| `exclude_passthrough` | `False` | Train only on events where the primary interacted (`E_dep > 0` or `n_out != 1`); the count model's pass-through token emits the rest. |
| `exclude_absorbed` | `False` | Train only on events with an outgoing particle. An absorbed event (the multiplicity model samples no outgoing particle) skips the flow in `GenerateOut` and deposits `E_in`, an e+ `E_in + 1.022 MeV`; At a 0.1 MeV cutoff Geant4 closes these to 0.1 MeV for e+- / gamma and exactly for 99.8 % of stopped protons; at a 10 MeV cutoff the particles that escape below it leave the deposit a median 7 MeV below `E_in` (Ar/Cu bricks), so the key is for low cutoffs (it warns above 1 MeV). Not with `edep_ae`. |
| `out_margin`, `out_excess_mev` | `False`, from `meta.json` | The outgoing energy as the log-odds of its fraction of `E_cap = E_in + margin(pid_in, pid_out)`, the E_dep margin scale turned round: `e = 1 - (log E - log(E_cap - E) - z_lo) / (z_hi - z_lo)`, `z_lo = log(cutoff / E_cap)`, `z_hi = log(E_cap / 1e-3 MeV)`; 0 at the cap, about 1 at the cutoff. A survivor's energy loss of 0.3 / 3.3 / 30 MeV at 1 GeV sits at 0.25 / 0.35 / 0.45 instead of within 0.004 of 0. `out_excess_mev` (`{pid_in: {pid_out: MeV}}`, meta.json's `out_excess_max_mev`) is the data's largest `E_out - E_in` per pair, so a decay or capture product keeps an energy above `E_in`; a pair of one species has margin 0, a pair the data lacks takes its incoming species' widest. Needs a dataset whose file stores the outgoing energy in MeV, as `scripts/gen_data.py` writes it. Off: the legacy log scale (`legofmt/legacy/norm.py`). Decode with `GenerateOut.dp.denorm_out_energy`. |
| `edep_cell`, `max_loss_weight_edep` | `False`, `= max_loss_weight` | Give the E_dep token its own loss cell; under `learned_loss_weights` its own learned weight and floor. |
| `edep_ae` | `None` | `{path: <ae.pt>}` from `scripts/train_edep_ae.py <flow config>`: per-layer E_dep (`E_dep_layers` in the data) through the K latents of a frozen autoencoder (`legofmt/cfm/edep_ae.py`), flown with the particles as one extra token of the field (`model_args.lat_dim = K`, own loss cell `loss/lat`). `GenerateOut` decodes them after energy balancing into `edep_layers` (MeV, summing to the E_dep token) and `per_slab` of the G4-shaped output; the flow checkpoint carries the AE's weights. Not with training `len_buckets` in `"split"` or `"pack"` mode, reflow, inverse-mask events or `log_likelihood`. |
| `edep_margin`, `edep_margin_species` | `False`, `None` (all) | (Named `edep_wall`, `edep_wall_species` until 11.2026; the old keys are still read.) E_dep token as the log-odds of the deposited fraction of a pole just beyond `E_cap = E_in + margin(species)`: `log E - log(E_pole - E)` mapped from its values at `edep_log_min` and at `E_cap` to `[0, 1]` (`E_pole` with `edep_cap_odds`, below). Small deposits keep a log scale, a contained shower's peak just below `E_in` gets a wide channel (the 1 GeV e- peak spans 0.0024 of the plain log token), and `E_cap` is the edge, so `GenerateOut` skips its per-species E_dep clamp. The margin is `model_conf.edep_excess_mev`, set from `meta.json`'s `edep_excess_max_mev` (`legofmt/legacy/norm.py:HAND_SET_MARGIN_MEV` for older data). `edep_margin_species` restricts the margin token to those incoming pdgids; the rest keep the log token. The per-layer tensor keeps the plain scale. Train with it. |
| `edep_cap_odds` | `None` | With `edep_margin`: the pole of the margin token's logit lies at `E_pole = E_cap (1 + 1 / edep_cap_odds)`, so `u = 1` is `E_cap` itself and `u = 0` is `edep_log_min`; the scale resolves the missing energy `E_cap - E` down to about `E_cap / edep_cap_odds`. `fm_default.yaml` sets 1000. `None` (legacy, `legofmt/legacy/norm.py`): the pole at `E_cap` and `u = 1` at 1e-3 MeV below it, which put every full absorption at `E_in - 1 keV`. |
| `edep_whiten`, `edep_whiten_max_sig`, `edep_whiten_feed`, `edep_whiten_global` | `False`, `None`, `False`, `None` | E_dep token in units of the frozen base head's per-event prior, `y = (logit(u / e_dep_max) - mu) / sig` (needs the base head; not with `log_likelihood`); a cap on that unit so a broad prior keeps a fine MeV grid; hand each event's `(mu, unit)` to the network; one global `(c, s)` map for every event instead. |
| `dir_zoom` | `None` | `theta_s` (rad). Learn each outgoing momentum direction with its polar angle about the incoming direction remapped to `pi*log1p(theta/theta_s)/log1p(pi/theta_s)` (azimuth kept; applied to the targets in training, undone in `forward`), so a particle that crosses a thin plate nearly undeflected (mrad) is resolvable. `2e-3` magnifies 7 mrad ~47x and compresses 1 rad ~2.3x. Train with it. |
| `dir_zoom_mix` | `0.0` | Linear share of the `dir_zoom` map (`0` = pure log). |
| `dir_zoom_mag` | `None` | With `dir_zoom`: the local zoom instead of the log map, `theta' = c (theta + (m-1) theta_s atan(theta/theta_s))`, `c = pi / (pi + (m-1) theta_s atan(pi/theta_s))`: magnification `c m` at 0, falling as `1/(1+(theta/theta_s)^2)` to `c ~ 1` beyond a few `theta_s`, so the wide angles stay as they are (the log map shrank every angle 10-25 % on P3). P3 screen 26.11: `3e-3` x `10` best (Wasserstein 0.445 vs 0.500); `1e-2` too wide, `1e-3` x 30 over-fills the core. Not with `dir_zoom_mix`. |
| `dir_zoom_nucleons_max` | `None` | With `dir_zoom`: leave events with more outgoing nucleons (p, n) than this unzoomed. `1` skips nuclear interactions (in G4, >= 2 nucleons marks 99.4-99.9% of them in 1.4 mm W, and <= 1 holds for 99.9% of survivor and EM events), whose secondaries spread over the sphere; zooming them cost the W plate ~20% of its nuclear-interaction deposit. Read from the pdgids, which the count model fixes before the flow, so training and generation agree. |
| `energy_zoom` | `None` | `u_s`. Learn each outgoing energy channel `u` (0 at `E_in + margin`, 1 at the cutoff) zoomed at its `E_in` end, `u' = c (u + (m-1) u_s atan(u / u_s))`, `c = 1 / (1 + (m-1) u_s atan(1 / u_s))`: `dir_zoom_mag`'s local zoom on `pi u` (applied to the targets in training, undone in `forward`; forward events only), so a survivor that keeps nearly all of `E_in` is resolvable: without it the field resolves `u` to ~7e-4, i.e. 4-5 MeV on an 800 MeV proton that deposits 13. The field's `energy_feats` read the unzoomed energy, and a `base_head_lik` head is fitted on the zoomed energies (fit a new head; one fitted without the zoom is the wrong prior). P3, from scratch, seeds 1 / 17 against controls on the same code: `3e-3` x `10` takes the proton survivor E_out W1 from 4.8-5.0 to 1.8 MeV (rk4 16) and 8.8-11.4 to 2.0-2.1 MeV (Euler 4), halves the `n_out = 1` energy-balance spread, and lowers the Wasserstein excess (field 0.267 / 0.316 -> 0.234 / 0.259, Euler 4 0.424 / 0.531 -> 0.371 / 0.394). With `energy_feats`, every field call unzooms the energies (10 Newton steps; closed form with `zoom_fn: sinh`). |
| `energy_zoom_mag` | `None` | With `energy_zoom` (required with it): the magnification `m` at `u = 0`; `c m ~ 9.6` for `3e-3` x `10`. |
| `zoom_fn` | `"atan"` | The function of both local zooms (`dir_zoom_mag`, `energy_zoom_mag`). **Use `sinh` for the next training study.** `theta' = pi h(theta/a) / h(pi/a)`, `h(z) = asinh(m sinh z)`, `a = 1.484 theta_s (m-1) / ln m`: the magnification of the `atan` zoom to 10 % for `m <= 10`, but with an inverse in closed form, 4-6x faster than the 10 Newton steps (CPU). Its effect on W is not measured yet. A flow keeps the zoom it was trained with, and a `base_head_lik` head is fitted anew. |
| `ot_coupling` | `False` | At training time, assign base→data slots per event by optimal transport (same pdgid only). `exact` (or `true`): the exact assignment (`torch-linear-assignment`, a pixi dependency, on the GPU; events of 640+ slots on SciPy threads when the batch is narrow); `on_fit_start` raises if it is missing. `sinkhorn`: batches below 500 outgoing slots (padded) exactly, longer ones by entropic OT (compiled torch Sinkhorn, over-relaxed, eps 0.01 x the mean cost) rounded to a permutation within species: on P4 7-17x faster than exact from ~500 slots at ~1 % of the coupling's cost reduction lost. `exact_ahead` (the exact solve ahead of the step) is planned and raises. |
| `t_dist` | `"sd3"` | Training-time `t` sampling: `"sd3"` (mode sampling `1-u + s/3·(sin²(πu/2) - u)`; `s = 0` is uniform) or `"sm_norm"` (`sigmoid(s·N(0,1))`, i.e. logit-normal). |
| `t_dist_scale`, `t_dist_shift` | `1.4`, `1.0` | Scale `s` above; `shift != 1` applies `t ** (1/shift)`. |
| `mask_conf.p_forward` | `0.5` if `mask_conf` is set | Per-event coin flip between the forward mask and its inverse (generate the incoming from the outgoing set); no `mask_conf` = all forward. |
| `learned_loss_weights`, `max_loss_weight`, `max_loss_weight_flow` | `False`, `-6.0`, `= max_loss_weight` | Kendall-style learned per-cell log-variance weights `exp(-lv)·L + lv` (energy / dir / pos, plus the E_dep and latent cells when on), clamped at the floor(s), i.e. `weight_bound = e^-max_loss_weight` (403x at `-6`); the flow-map term has its own cell and floor. Pre-2026-09 `uncert_*` keys are migrated on load. |
| `psd_fac`, `psd_long_n_steps`, `psd_short_n_steps`, `psd_every` | `0.0`, `1`, `128`, `1` | Flow-map self-distillation (PSD) weight; its rungs, the steps `d = 1/n` for `n` = long, 2 long, ..., short (powers of 2); step gating (every n-th step). `> 0` requires `model_args.step_cond`. Configs from before 2026-12 name these `one_step_euler_*` (with `sections`, `short = 2^(sections-1)`) and are renamed on load. |
| `psd_frac` | `0.0` | `> 0` (with `psd_every` 1): this share of each batch's events takes the flow-map loss in the velocity loss's forward, instead of a second forward on the batch. |
| `psd_method`, `psd_steps`, `psd_cell_weights` | `"rk4"`, `2`, `False` | The shortest rung's teacher: the instantaneous velocity solved over the rung by this `solvers.py` method (`euler`, `midpoint`, `rk4`) in this many steps (`euler` in `2`: the half-step anchor before these keys); the flow-map error per loss cell, weighted like the velocity loss. One network at the field's quality in 4 and 8 steps (problem 3, 2026-12): `psd_long_n_steps 4`, `psd_short_n_steps 8`, `psd_unlock 0`, `psd_cell_weights true`. |
| `base_pretrain_batches`, `base_pretrain_bs` | `300`, `dl_conf.bs` | Learned base head: up-front pretraining batches, after which the head is frozen — it is never trained alongside the flow. Needs `Z`, `A`, `Size` in `cond_scalars` and `scale_dist: sm_norm`. |
| `reflow_path`, `reflow_start_epoch`, `reflow_every`, `reflow_kwargs` | `None`, `0`, `1`, `{}` | Reflow against a frozen teacher every `reflow_every` steps: a `reflow_path` teacher from step 0; without one, `reflow_start_epoch > 0` turns on self-reflow (the student's snapshot, refreshed each epoch from that epoch on). |
| `pdgid_is_idx` | `False` | If `True`, the pdgid column is treated as an already-indexed vocab id (skipping `convert_pdgids`). Flipped on by `GenerateOut` at inference. |

`model_conf.model_args` is passed straight to `CFMTrafo_x` and on to the
`x-transformers` Encoder. The wrapper consumes:

| Key | Default | Effect |
|---|---|---|
| `h_dim` | `256` | Encoder hidden dim. |
| `in_dim` | `6` (configs set `7`) | Per-slot feature dim: energy scalar + 3 momentum + 3 position = 7; must equal the manifold's total dim. |
| `max_seq_l` | `meta.json` `ntokens` unless set | Sequence length used for the per-slot type indices. |
| `nlayers`, `nhead` | `4`, `8` | Encoder depth and heads. |
| `ff_mult` | `1` | Feed-forward expansion factor. |
| `dropout` | `0.1` | Shared attn / ff / emb dropout. |
| `nvtypes` | `2` | Vocab size of the mask-id conditional map. The mask tensor only ever contains 0/1, so `2` suffices. |
| `ntypes` | `len(cond_scalars) + 3` unless set | Vocab size of the per-slot type map; indices are `arange(max_seq_l).clamp_max(n_prefix + 1)`. |
| `npdgids` | set at fresh resolve: `len(meta.particles) + 1` | Vocab size of the pdgid conditional map (`+1` for the unknown / pad index `0`). |
| `xavier_gain` | `1.0` | Gain on the init std of the conditional linear maps. |
| `time_cond` | `True` | Sinusoidal `t` embedding as the adaptive-norm condition (conditioning tokens at `t = 1`); `False` uses a learned global vector (`LEGOLtngDirect`). With one `t` per event the adaptive norms compute their gammas on two rows per event instead of one per token. |
| `step_cond` | `False` | Also embed the step size `d` (zero-init gain), required by `psd_fac > 0`; needs `time_cond`. |
| `grad_ckpt` | `False` | Activation checkpointing per attention block. |
| `geom_encoder` | `None` | Layered-stack conditioning: `{layers: [[thickness mm, density, Z, A], ...] (beam side first), repeat: 1, tokens: 4, dim: 128, depth: 3, heads: 4, hide_scalars: true}`. A small bidirectional transformer over one token per layer (plus X0 / lambda_I thicknesses and Fourier features of the cumulative depth) prepends `tokens` summary tokens in `h_dim` to the sequence (conditioning tokens, dropped before the output projection; zero-init read-out). `hide_scalars` masks the composite Density / Z / A / Size rows out of the flow's attention (they stay in the data for the base head and the count model). One stack per model for now (`legofmt/cfm/geom_encoder.py`). |
| `cond_pool` | `False` | The cond scalars reach the field as one token instead of one each (`legofmt/cfm/cond_pool.py`): `rho(sum_k phi([z_k, onehot_k]))` over their standardised values, the mean and std taken from the training data at `setup` and saved with the field. Their own tokens leave the sequence the encoder runs (3 fewer per event with four scalars); the token layout of the data does not change, so `len_max_tokens` still counts data tokens. Needs retraining; not with `geom_encoder`, `time_cond: false` or reflow. |
| `energy_feats` | `None` | `{n_freq: 16, f_max: 1024.0}`: each outgoing token's `ln(E / cutoff)` (scaled by `ln(max_energy / cutoff)`), as the value and `n_freq` sinusoids at frequencies `1 .. f_max` (log-spaced), through a zero-initialised map into its embedding (`CFMTrafo_x._energy_embed`). The field otherwise reads its tokens linearly, so a line (511 keV: one E, at an `E_in`-dependent value of the energy channel) needs differences of its inputs to ~1e-3. E is decoded from the energy channel with the energy scale `LEGOLtng` sets from the data config (`max_energy`, the cutoff, `out_excess_mev`). P3 27.11 (with an angle feature, then dropped): the 511 keV share at 1-10 GeV rises 1.2 -> 3.3 -> 3.7 % at 4 / 16 / 32 Euler steps (without 1.0 -> 1.4 %, Geant4 4.7 %): the field resolves the line, the 4-step flow map does not follow yet. A fresh branch leaves the field as it was (`run.resume_from`). |

All remaining `model_args` keys flow into `x-transformers` `Encoder`, e.g.
`use_adaptive_rmsnorm`, `use_adaptive_layerscale`, `residual_attn`, `ff_swish`,
`ff_glu`, `ff_no_bias`, `gate_residual`, `attn_qk_norm`, `attn_value_rmsnorm`,
`attn_flash`, `rotary_xpos`, …. See `x-transformers` docs for the full list.

`attn_qk_norm_scale` is version-dependent: x-transformers < 2.25.5 applied it
three times (logits `scale³·cosθ`, i.e. `1000·cosθ` at the default 10), newer
versions once. Every config records `additional.x_transformers_version`; a
checkpoint without it (or with an older one) gets its scale cubed at load so it
reproduces exactly, while fresh configs use the library default of 10.

### `mm_conf` — multiplicity model

| Key | Default | Effect |
|---|---|---|
| `kind` | `"ar"` | `"ar"`: `MultModel`, the autoregressive model; `"count_flow"`: `CountFlow` (`configs/count_flow_default.yaml`). `ar` alone reads `train_inverse`, `sample_tail`, `post_emb_norm` and `use_abs_pos_emb`. |
| `event_types` | `64` | `count_flow`: the components of the counts' joint distribution. Costs training time, not generation time. |
| `steps` | `1` | `count_flow`: the sampler's steps. Free to change in a trained checkpoint; `log_prob` needs `1`. |
| `cond_scalars` | from `meta.json`, else `("Density",)` | Per-event conditioning scalars prepended to the incoming token; the input width is derived as `len(cond_scalars) + 7`. |
| `max_energy`, `edep_log_min` | from `meta.json`, `None` | Normalisation of the incoming energy scalar (`GenerateOut` rebases the input when the flow's ceiling differs) and of E_dep, as for the flow. |
| `canon_sym` | `False` | Canonicalise the incoming direction onto a reference cube face (`proj_in`); a cuboid as in `model_conf.canon_sym`. |
| `train_inverse` | `False` | Also train `InvModel` (incoming PID from the outgoing set), needed by `GenerateIn`; `inv_h_dim`, `inv_n_layers`, `inv_n_heads`, `inv_model_args` default to the count model's. |
| `h_dim` | `512` | Hidden dim of the Decoder. |
| `n_layers`, `n_heads` | `6`, `8` | Decoder depth and heads. |
| `dropout` | `0.1` | Shared attn / ff / emb dropout (layer dropout is not plumbed: it breaks DDP). |
| `pos_scale` | `50.0` | Half-width(s) `d` of the box `GeomTrafos.to_cuboid` maps the position direction onto before the input projection: a scalar (a cube) or per axis `[dx, dy, dz]`. |
| `sym_aug` | `False` | With `canon_sym`: random in-face symmetry per event. |
| `passthrough_head`, `passthrough_pdgids`, `passthrough_on`, `passthrough_dim`, `passthrough_depth` | `False`, the neutrals, `"in_embd"`, `h_dim`, `0` | Pass-through token: P(the primary did not interact) for the listed incoming species, read from the input embedding or the trunk's slot 0 (`count_flow`: always the network's first output), an MLP (`depth 0`) or `depth` residual blocks; the count CE is masked for those events. |
| `max_out_particles` | `meta.ntokens - (n_prefix + 1)` | Counts per pdg type are clamped below this during data loading. |
| `max_count` | derived from data | Categorical vocab size of each per-slot count head: the largest count in the dataset + 1, computed once at fresh resolve (`max_out_particles` for checkpoints without it). |
| `count_max` | derived from data | Each species' largest count in the training data: the counts above it are neither trained nor sampled. |
| `sample_tail` | `1e-3` | At sampling, each species' least likely counts that together hold at most this probability are never drawn; `log_prob` scores without this cut. It acts per species: with a large outgoing vocabulary, a species present in fewer than 1 of 1000 such events is never generated; set `0.0` there. |
| `ptypes` | `meta.particles` (sorted) | Outgoing pdg-id vocabulary (`torch.tensor`). One Decoder slot per entry. |
| `ptypes_in` | `meta.particles_in` (sorted) | Incoming pdg-id vocabulary; used for the input embedding. |
| `bs` | `2**12` | The loader's batch size; must equal `dl_conf.bs` (a fresh config raises otherwise). |
| `lr`, `weight_decay`, `warmup_steps` | `1e-3`, `0.0`, `0` | Used only by the *default* `AdamWScheduleFree` (when there is no `opt_conf`). |
| `post_emb_norm` | `True` | Forwarded to `ContinuousTransformerWrapper`. |
| `use_abs_pos_emb` | `True` | Forwarded to `ContinuousTransformerWrapper`. Note the `use_` prefix. |
| `model_args` | `{}` | Forwarded to `x-transformers` `Decoder` (same flag set as the FM encoder). |
| `opt_conf` | `None` | Read only when the top-level `opt_conf` is absent (back-compat); same schema. Either one replaces the flat `lr` / `weight_decay` / `warmup_steps` keys above. |
| `fwd_compile` | `False` | `GenerateOut` `torch.compile(dynamic=True)`s the count network at load. Dynamic because the batches change their size and, for `ar`, the KV-cache decode changes the cache length every slot: a static graph recompiled per step (68 vs 115 ms per 8192 events). Not `reduce-overhead`: CUDA-graph capture rejects the reused KV cache. Counts identical under a fixed seed. |

### `opt_conf` — optimizer (both models)

Resolved by `build_optimizer`. Two shapes are accepted:

```python
# (a) Class / callable
"opt_conf": { "opt": schedulefree.AdamWScheduleFree, "lr": 1e-3, "weight_decay": 1e-2 }

# (b) Registry string
"opt_conf": {
    "opt": "muon",               # or "schedulefree"
    "lr": 1e-2, "momentum": 0.95, "nesterov": True, "ns_steps": 5,
    "weight_decay": 1e-2, "weight_decouple": True,
    "adamw_lr": 3e-3, "adamw_betas": (0.9, 0.999), "adamw_wd": 1e-2, "adamw_eps": 1e-8,
    "scheduler": {
        "cls": "warmup_cosine", "total_steps": N, "warmup_frac": 0.05,
        "eta_min": 1e-6, "interval": "step",
    },
}
# or "scheduler": {"cls": "warmup_constant", "warmup_steps": 2000, "cooldown_start": b, "cooldown_steps": b // 4}
# or "scheduler": {"cls": "warmup_linear", "warmup_steps": 2000}
```

`"muon"` builds `BatchedMuon` (2D+ params get Muon; 1D params and the count heads `proj_out_w` / `proj_out_b` get AdamW;
the flow's learned loss weights `lv`,
`lv_flow` and its `step_gain` get AdamW without weight decay, which would pull them toward 0),
`"schedulefree"` builds `AdamWScheduleFree`. `"warmup_cosine"` builds a
`SequentialLR(LinearLR → CosineAnnealingLR)`; under a Trainer `configure_optimizers`
sets its `total_steps` to `trainer.estimated_stepping_batches`. `"warmup_constant"`
(warmup-stable-decay) warms up linearly over `warmup_steps` (default 2000), holds the peak LR, and from
`cooldown_start` (default never) decays it as `1 - sqrt` to zero over `cooldown_steps` (arXiv:2405.18392); a cooldown
branch resumes (`run.resume_ckpt`) a run without one and takes its cooldown from its own config. `"warmup_linear"`
warms up the same way, then decays linearly to zero at the run's last step (decay-to-zero, arXiv:2502.15938;
`total_steps` as for `"warmup_cosine"`); only the last checkpoint is annealed. Pass a class
directly to bypass the registry.

### `odeint_conf` — inference-time ODE solve

Used by `LEGOLtng.forward` / `LEGOLtng.solve`:

| Key | Default | Effect |
|---|---|---|
| `method` | `"midpoint"` | `"euler"`, `"midpoint"`, `"rk4"` are hand-unrolled and manifold-aware (only `mask == 1` slots move; euler and midpoint's first stage get the flow map's `d`); any other `flow_matching.solver.ODESolver` method runs in the ambient space. |
| `step_size` | `0.04` | ODE step: `round(1/step_size)` equal steps. |
| `time_grid` | `None` | Explicit grid (list or tensor), used as given. |
| `amp` | `additional.precision` | Autocast dtype of the solve (`"bf16"`, `"32"`, ...). |
| `len_buckets` | `"auto"` | Solve events grouped by length at their bucket's padded length. `"auto"`: the buckets of `dl_conf.len_buckets: auto`, neighbours run as one group wherever a solve of their own would cost more than their padding (`solvers.cheapest_groups`); a list: taken as given (`max_seq_l` is always one); `null`: one solve at full length. |
| `len_mode`, `len_pack` | `None`, `64` | `"pack"`: the events of at most `len_pack` tokens are solved several to a row of `len_pack` slots, with attention only within an event (`legofmt/cfm/packing.py`, as `dl_conf.len_mode: pack`), in pieces of at most `solvers.GEN_SLOTS` slots (`split_size` rows if fewer); the longer events by `len_buckets` (no packing with `null`). The same events up to rounding; P4, 2^16 events a `GenerateOut` call, H100, compiled and bf16: +9 / +18 / +20 % events per second at 1 / 4 / 8 Euler steps, peak memory 48.6 -> 36.1 GiB. Not with `edep_ae`, `geom_encoder`, `compile_dynamic: false` or `compile_buckets`. |
| `compile_buckets` | `None` | Pad chunk row counts to these sizes, so a field compiled per shape (`compile_dynamic: false`) sees few of them. |
| `sym_rand` | `False` | With `canon_sym`: random in-face symmetry at generation even without `sym_aug`. |
| `split_size` | `None` | Chunk the batch dim when solving to bound memory. |
| `return_timesteps` | `False` | Return the state at every time-grid point (initial state included). |
| `return_base` | `False` | Skip the solve and return the sampled base directly. |
| `fwd_compile` | `False` | Compile the field once on the first forward, and with `dir_zoom` / `energy_zoom` the step that undoes them. |
| `compile_dynamic` | `True` | With `fwd_compile`: one symbolic-shape graph. `false`: one graph per (length bucket, row count) with `mode="reduce-overhead"`, which recompiles for every new row count (~10 s each; bound them with `compile_buckets`, which also gives the dynamic graph CUDA graphs). The dynamic graph patches x-transformers' shape-specialising `einx.where` (`compat.dynamic_shape_attention`), hands the field contiguous inputs and tiles 1-row chunks (dynamo would recompile on either). Slab chain: 2 graphs for the W/Si pair instead of 28, ~1 min of compile instead of ~5. |
| `filter_pdgid` | `None` | Tensor of PDG-ids to retain: other outgoing slots are NaN-ed and their pdgid set to 0 (pads are kept). Set by `GenerateOut(couple_in_out_pdgids=True)`. |
| `energy_balance` | `False` | `GenerateOut` only. Keep the generated E_dep and close the kinetic balance `E_in = E_dep + sum E_out + 1.022 (n_e+ out - n_e+ in)` per event: e+-/gamma in rescale every outgoing energy (an absorbed one deposits the budget), a hadron survivor (the leading particle is the incoming species with > 90% of E_in, or only gammas / e+- come out beside it) takes the remainder, nuclear interactions are left alone. Only for data whose own balance closes (0.1 MeV-cutoff plates; a 10 MeV cutoff loses ~7% below it). Set per model via lego_eval's `odeint` override. |
| `exit_consistency` | `False` | `GenerateOut` only. Mirror the momentum component of an outgoing particle that points into the face its exit position is on. Position and direction are separate channels, so the flow can emit one leaving +z while moving -z (Geant4 never does); a slab chain hands it to the next slab moving away from it, which the count model answers with spurious species. |

`LEGOLtng.log_likelihood(ds_t, log_p0, step_size, method)` runs
`ODESolver.compute_likelihood` (reverse-time) to score samples; step size and method are its arguments, not
`odeint_conf`, and it raises under `edep_ae` or `edep_whiten`. `solve` and `log_likelihood` work in the model frame:
a `canon_sym` / `dir_zoom` / `energy_zoom` caller must transform the batch first, as `forward` does.

### `additional`

Mostly a logging bag (`epochs`, `notes`, `comet_exp_key`, `git_rev`, …). Read back at load: `precision` (the
default `odeint_conf.amp`) and `x_transformers_version` (the qk-norm scale above).

---

## Package layout

| Path | Purpose |
|---|---|
| `legofmt/cfm/cfm_trafo_x.py`, `legofmt/cfm/event_cond.py` | `CFMTrafo_x`: vector field. Per-(mask, type, pdgid) conditional linear embedding, `x-transformers` Encoder conditioned on sinusoidal `t` (and `d`) embeddings, mirrored output projection; the per-event form of that condition for the adaptive norms. Superseded options (`time_cond: false`, per-token times, `dim_in_out`, `grad_ckpt`) are in `legofmt/legacy/cfm_trafo_x.py`. |
| `legofmt/cfm/project_model.py`, `legofmt/cfm/solvers.py`, `legofmt/cfm/path_sampler.py` | `ProjectModel` keeps state/velocity on the manifold; `Solvers` mixin (`solve`, hand-unrolled euler / midpoint / rk4 steps, `log_likelihood`, `forward`); `ProductPathSampler` (the CondOT geodesic per factor, closed form). Any other solver `method` runs through flow_matching's `ODESolver` (`legofmt/legacy/solvers.py`). `legofmt/cfm/state.py`: `State(x, z)`, the tokens and the optional `edep_ae` latent as one value the solver steps and the flow-map loss compute with, and `LatentManifold`. |
| `legofmt/cfm/edep_ae.py`, `legofmt/cfm/geom_encoder.py` | `EdepLayerAE`, the per-layer E_dep autoencoder (`model_conf.edep_ae`); `GeomEncoder`, the layered-stack summary tokens (`model_args.geom_encoder`). |
| `legofmt/cfm/cond_pool.py` | `CondPool`, the set encoder that pools the cond scalars into one token (`model_args.cond_pool`). |
| `legofmt/main/modules.py` | `LEGOLtng`: construction, the token maps the mixins share (`convert_pdgids`, `_canon_dirs`, `_zoom_dirs`), Lightning hooks; `flow_checkpoint`, the module's weights as the flow's `.pt`. Behaviour lives in the mixins `TrainStep` / `BaseDist` / `Solvers`. |
| `legofmt/main/train_step.py` | The loss as functions (`sd3_time`, `time_shift`, `loss_cells`, `kendall_total`) and `TrainStep`, the step that computes it (flow frame, path, flow-map term). Superseded: inverse-mask events (`mask_conf.p_forward < 1`), `t_dist: sm_norm`, reflow (`legofmt/legacy/train_step.py`). |
| `legofmt/main/generate.py` | `GenerateOut`: chain `MultModel` + `LEGOLtng` for end-to-end sampling; counts -> slots (`fit_counts`, `slot_species`) -> the flow's tokens. Superseded: `energy_balance`, `exit_consistency`, `GenerateIn` (`legofmt/legacy/generate.py`). |
| `legofmt/base/` | The flow's base distribution: its three distributions (`base_dists.py`), the sampler `GenerateBase` (`gen_base.py`), the per-event base head and its likelihood fit (`nn.py`, `nn_fit.py`), the `BaseDist` mixin (`interface.py`), the E_dep token's unit (`edep_whiten.py`) and OT coupling (`ot_coupling.py`). Superseded options (`iso` / `iso_pos`, other `scale_dist`, the moment head) are in `legofmt/legacy/`. |
| `legofmt/cfm/flow_map.py` | Flow-map self-distillation loss. Superseded: the reflow teacher and the one-step `LEGOLtngDirect` / `GenerateOutDirect` models (`legofmt/legacy/reflow.py`). |
| `legofmt/config.py`, `legofmt/optimizers.py` | Config resolution (`Resolved*Config`, manifold building, version stamps) and the optimizer registry (`BatchedMuon`, `"schedulefree"`, `"warmup_cosine"`, `"warmup_constant"`, `"warmup_linear"`). Superseded: schedule-free AdamW and its train/eval switch (`legofmt/legacy/optimizers.py`). |
| `legofmt/multiplicity/model.py` | `MultModel`: autoregressive Decoder over PDG-id slots producing per-type particle counts, with the pass-through head on the trunk; `MultLoader`, its dataset. Superseded: `InvModel`, the residual and `in_embd` pass-through heads (`legofmt/legacy/mult_model.py`). |
| `legofmt/multiplicity/count_flow.py` | `CountFlow`: the counts as a flow on noisy log-counts with a joint distribution of all species per step, on `MultModel`'s incoming token, pass-through head, validation, data and optimizer; `mult_model`, the choice of `mm_conf.kind`. |
| `legofmt/data/write/` | Raw particles → a dataset file (`scripts/gen_data.py`). `cut.py`: `GetLEGOData`, energy cutoff, compaction and NaN padding. `norm.py`: `DataPrep`, energy normalisation, `CubeTrace` ray projection, `manifold.projx`, the per-event scalar tokens, `norm_e`, and the E_dep token's scales (log scale, margin token). `pack.py`: `pack` / `concat`, padded tensors → `PackedData`. Superseded: the linear E_dep scale and hand-set margins (`legofmt/legacy/norm.py`), `energy_kin: false`, `proj_ray: false`. |
| `legofmt/data/load/` | A dataset file → batches (training). `packed.py`: `PackedData`, the dataset without padding, read a batch of indices at a time as a `DataStruct`; `load_dataset`, which reads it from its file; `without`, the view without pass-through or absorbed events. `loader.py`: the length-bucket batch sampler, `event_lengths` and `make_loader`. Superseded: padded tensors and raw dicts as dataset inputs (`legofmt/legacy/dataset.py`, `PaddedData`), `make_loader`'s per-item path. |
| `legofmt/data/struct.py` | The token layout: `DataStruct(f, m, am)`, the `_F` / `_M` views, and the process-global `set_layout`. |
| `legofmt/geometry/*` | `ProductManifold`, `GeomTrafos` (direction sampling, cartesian↔spherical, `to_cuboid`), `CubeTrace`, `EnergyProjections`, `CubeSymmetry`, `CuboidSymmetry`. |
| `legofmt/main/val_metrics.py` | `ShowerValMetrics`: MMD and per-feature W1 on particle kinematics and event summaries (vendored from `lego-eval`). |
| `legofmt/compat.py` | Loading older checkpoints: parameter renames, qk-norm scale, fp32 attention, legacy manifold strings; the dynamic-shape attention patch. |
| `legofmt/viz/*` | Corner plots and cube plots (not used at train time). |
| `scripts/` | `train.py`, `preflight.py`, `submit_slrm.sh`, `gen_data.py` (Geant4 via `pyg4lego`), `train_edep_ae.py`, `ckpt_to_pt.py` (a Lightning checkpoint → the flow's `.pt`), `shuffle_packed.py` (a packed file → its events in random order). |
