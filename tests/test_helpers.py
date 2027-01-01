"""Shared test builders (pytest puts tests/ on sys.path, so modules ``from test_helpers import ...``)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import torch

from legofmt.cfm.flow import Flow
from legofmt.data.load.packed import load_dataset
from legofmt.data.struct import DataStruct, _F
from legofmt.data.write.norm import DataPrep
from legofmt.data.write.pack import pack
from legofmt.legacy.norm import norm_out_energy_log
from legofmt.main.modules import LEGOLtng
from legofmt.multiplicity.count_flow import build_mult_model
from legofmt.multiplicity.training import MultModelLtng

MANIFOLD = [{"name": "euclidean", "dim": 1},
            {"name": "sphere", "dim": 3}, {"name": "sphere", "dim": 3}]
# a W/Si stack for model_args.geom_encoder: [thickness mm, density g/cm3, Z, A] per layer
GEOM = {"layers": [[1.4, 19.3, 74.0, 183.84], [0.3, 2.33, 14.0, 28.0855]], "repeat": 3, "tokens": 2, "dim": 16,
        "depth": 1, "heads": 2}


def _prep_config(**kw) -> dict:
    """Returns a ``DataPrep`` config; ``kw`` overrides.

    10 MeV cutoff, no ray projection, ``Density`` as the only conditioning scalar, kinetic energy.
    """
    return {"cutoff_mev": 10.0, "manifold": MANIFOLD, "proj_ray": False, "cond_scalars": ["Density"],
            "energy_kin": True, **kw}


def _fresh_config(data_dir, model_args: dict | None = None, **model_conf) -> dict:
    """Returns the config of a new tiny flow on the dataset ``data_dir``.

    The ``model_conf`` keywords are set on its ``model_conf``; ``model_args`` is merged into ``model_conf.model_args``.
    """
    return {"dl_conf": {"lds_args": {"data": str(data_dir), "cutoff_mev": 10.0}, "bs": 2, "num_workers": 0},
            "val_conf": {"val_frac": 0.5, "seed": 0},
            "base_conf": {"kappa": 8.0, "base_dist": "poles", "scale_dist": "uniform"},
            "model_conf": {"manifold": MANIFOLD, "max_energy": 300.0,
                           "model_args": {"h_dim": 16, "nlayers": 1, "nhead": 2, "in_dim": 7, "ff_mult": 1,
                                          "dropout": 0.0, **(model_args or {})},
                           **model_conf},
            "opt_conf": {"opt": "schedulefree", "lr": 1e-3}}


def _tiny_config(model_args: dict | None = None, **model_conf) -> dict:
    """Returns the checkpoint dict of a tiny flow: 2 layers, ``h_dim`` 16, pdgids [22, 211, 2212].

    The ``model_conf`` keywords are set on its ``model_conf``; ``model_args`` is merged into ``model_conf.model_args``.
    """
    pdgids = torch.tensor([22, 211, 2212], dtype=torch.int64)
    cfg = {
        "state_dict": {},
        "config": {
            "dl_conf": {
                "lds_args": {"cutoff_mev": 10.0},
                "bs": 2,
                "num_workers": 0,
            },
            "val_conf": {"val_frac": 0.01, "seed": 0},
            "base_conf": {
                "base_range": 3.4,
                "kappa": torch.tensor(8.0),
                "bs_frac": 0.0,
                "base_dist": "poles",
                "scale_dist": "sm_norm",
                "tanh_theta": True,
            },
            "model_conf": {
                "manifold": MANIFOLD,
                "max_energy": 300.0,
                "pdgids": pdgids,
                # no base head: it needs the Z / A / Size conditioning scalars, which ``_head_config`` adds
                "base_pretrain_batches": 0,
                "model_args": {
                    "h_dim": 16,
                    "nlayers": 2,
                    "nhead": 2,
                    "in_dim": 7,
                    "max_seq_l": 5,
                    "ntypes": 4,
                    "nvtypes": 2,
                    "npdgids": pdgids.numel() + 1,
                    "ff_mult": 1,
                    "dropout": 0.0,
                    "use_adaptive_rmsnorm": True,
                    "use_adaptive_layerscale": True,
                    "ff_swish": True,
                    "ff_glu": True,
                },
            },
            "opt_conf": {"opt": "schedulefree", "lr": 1e-3},
        },
    }
    cfg["config"]["model_conf"].update(model_conf)
    cfg["config"]["model_conf"]["model_args"].update(model_args or {})
    return cfg


def _step_cond_config(**model_conf) -> dict:
    """Returns the config of a flow-map field (``step_cond``) with the flow-map term: factor 1, steps 1 to 1/8."""
    return _tiny_config({"step_cond": True}, **{"psd_fac": 1.0, "psd_short_n_steps": 8, **model_conf})


def _fit(model, train: bool = True):
    """Returns the model as Lightning hands it to a step: after ``on_fit_start``, in train or eval mode."""
    model.on_fit_start()
    return model.train(train)


def _twins(cfg: dict, train: bool) -> tuple:
    """Returns a plain tiny flow and one built from ``cfg``, both with the same weights."""
    plain, other = LEGOLtng(_tiny_config()), LEGOLtng(cfg)
    other.model.load_state_dict(plain.model.state_dict())
    return _fit(plain, train), _fit(other, train)


def _fake_batch(B: int = 2, L: int = 5, edep_generated: bool = False) -> DataStruct:
    """Returns a synthetic batch in the padded layout.

    Its tokens are ``Density``, E_dep, the incoming particle (a photon) and ``L - 3`` outgoing particles (pions).
    ``edep_generated`` marks the E_dep token as generated (``m = 1``), as in production.
    """
    f = torch.zeros(B, L, 8)
    f[:, 0, 0] = 1.0
    f[:, 1, 0] = 0.1
    _F(f).non_p[..., 1:-1] = 1.0
    f[:, 2, 0] = 0.8
    f[:, 2, 1:4] = torch.tensor([0.0, 0.0, 1.0])
    f[:, 2, 4:7] = torch.tensor([0.0, 0.0, -1.0])
    f[:, 2, 7] = 22.0
    g = torch.Generator().manual_seed(0)
    f[:, 3:, 0] = torch.rand(B, L - 3, generator=g)
    f[:, 3:, 1:4] = torch.nn.functional.normalize(
        torch.randn(B, L - 3, 3, generator=g), dim=-1,
    )
    f[:, 3:, 4:7] = torch.nn.functional.normalize(
        torch.randn(B, L - 3, 3, generator=g), dim=-1,
    )
    f[:, 3:, 7] = 211.0
    m = torch.zeros(B, L, dtype=torch.long)
    m[:, 3:] = 1
    m[:, 1] = int(edep_generated)
    am = torch.ones(B, L, dtype=torch.bool)
    return DataStruct(f, m, am)


def _vf_kwargs(m, ds: DataStruct) -> dict:
    """Returns the keyword inputs of ``m.model`` besides ``x`` and ``t``, for the batch ``ds``."""
    return dict(mask=ds.m.full, attn_mask=ds.am.full, types=m.types_embd[:, :ds.f.full.shape[1]],
                pdgids=m.convert_pdgids(ds.f.pdgids))


def _flow_config() -> dict:
    cfg = _tiny_config()["config"]
    cfg["model_conf"].pop("base_pretrain_batches")
    cfg["model_conf"]["model_args"]["max_seq_l"] = 7
    return cfg


def _save_flow_ckpt(tmp_path: Path, cfg: dict | None = None, cls=Flow, **model_conf) -> Path:
    """Writes the checkpoint of an untrained flow with the config ``cfg`` (None: ``_flow_config``) and returns its path;
    ``model_conf`` keys are set. ``cls`` is the flow's class."""
    cfg = cfg or _flow_config()
    cfg["model_conf"].update(model_conf)
    m = cls({"state_dict": {}, "config": cfg})
    path = tmp_path / "flow.pt"
    torch.save({"state_dict": m.model.vf.state_dict(), "config": cfg}, path)
    return path


def _mult_config() -> dict:
    """Returns a multiplicity-model config as a checkpoint holds it.

    It carries ``ptypes``, ``ptypes_in`` and ``max_count``, which a fresh config takes from the dataset: loaded with
    a ``state_dict``, it needs no dataset.
    """
    return {
        "dl_conf": {"lds_args": {"cutoff_mev": 10.0}, "bs": 2, "num_workers": 0},
        "mm_conf": {
            "ptypes": torch.tensor([22, 211], dtype=torch.int64),
            "ptypes_in": torch.tensor([22, 211, 2212], dtype=torch.int64),
            "max_out_particles": 4,
            "max_count": 4,
            "h_dim": 16,
            "in_dim": 8,
            "n_layers": 1,
            "n_heads": 2,
            "dropout": 0.0,
            "use_abs_pos_emb": False,
            "post_emb_norm": False,
            "train_inverse": True,
            "model_args": {"use_adaptive_rmsnorm": True},
            "inv_model_args": {"use_adaptive_rmsnorm": True},
        },
        "opt_conf": {"opt": "schedulefree", "lr": 1e-3},
    }


def _pt_mult_config(**mm) -> dict:
    """Returns ``_mult_config`` without the inverse model.

    ``mm`` is merged into ``mm_conf``, e.g. ``passthrough_head=True``.
    """
    cfg = _mult_config()
    del cfg["mm_conf"]["inv_model_args"]
    cfg["mm_conf"].update(train_inverse=False, **mm)
    return cfg


def _pt_mult_model(**mm):
    """Returns a seeded ``MultModelLtng`` over ``ptypes`` [22, 211, 2112] and ``ptypes_in`` [22, 211, 2112, 2212]."""
    torch.manual_seed(0)
    return MultModelLtng({"state_dict": {}, "config": _pt_mult_config(
        ptypes=torch.tensor([22, 211, 2112], dtype=torch.int64),
        ptypes_in=torch.tensor([22, 211, 2112, 2212], dtype=torch.int64), **mm)})


def _save_mult_ckpt(tmp_path: Path, cfg: dict | None = None) -> Path:
    """Writes the checkpoint of an untrained multiplicity model with the config ``cfg`` (None: ``_mult_config``) and
    returns its path."""
    cfg = cfg or _mult_config()
    m = build_mult_model({"state_dict": {}, "config": cfg})
    path = tmp_path / "mult.pt"
    torch.save({"state_dict": m.state_dict(), "config": cfg}, path)
    return path


def _head_config(nout: bool, model_args: dict | None = None, **model_conf) -> dict:
    """Returns ``_tiny_config`` with a base head.

    The conditioning scalars are Density, Z, A and Size, the pdgids [11, 22, 2212], and the head gets one pretraining
    batch. ``nout`` sets ``base_conf.base_head_nout``; the other arguments are ``_tiny_config``'s.
    """
    pdgids = torch.tensor([11, 22, 2212], dtype=torch.int64)
    cfg = _tiny_config({"nlayers": 1, "max_seq_l": 8, "npdgids": pdgids.numel() + 1},
                       pdgids=pdgids, cond_scalars=("Density", "Z", "A", "Size"), base_pretrain_batches=1)
    cfg["config"]["base_conf"]["base_head_nout"] = nout
    cfg["config"]["model_conf"].update(model_conf)
    cfg["config"]["model_conf"]["model_args"].update(model_args or {})
    return cfg


def _head_batch(edep: torch.Tensor, n_out: torch.Tensor, pid_in: float = 2212.0) -> DataStruct:
    """Returns a batch with the tokens ``[Density, E_dep, Z, A, Size, incoming, outgoing, outgoing]``.

    ``edep`` (B,) is the E_dep token's value. ``n_out`` (B,) is 1 or 2: with 1 the second outgoing token is padding.
    """
    B = len(edep)
    f = torch.zeros(B, 8, 8)
    for token, val in ((0, 3.0), (2, 18.0), (3, 39.95), (4, 100.0)):
        f[:, token, 0] = val
    _F(f).non_p[..., 1:-1] = 1.0
    f[:, 1, 0] = edep
    f[:, 5, 0] = 1.0
    f[:, 5, 1:4] = torch.tensor([1.0, 0.0, 0.0])
    f[:, 5, 4:7] = torch.tensor([-1.0, 0.0, 0.0])
    f[:, 5, 7] = pid_in
    g = torch.Generator().manual_seed(0)
    f[:, 6:, 0] = torch.rand(B, 2, generator=g)
    f[:, 6:, 1:4] = torch.nn.functional.normalize(torch.randn(B, 2, 3, generator=g), dim=-1)
    f[:, 6:, 4:7] = torch.nn.functional.normalize(torch.randn(B, 2, 3, generator=g), dim=-1)
    f[:, 6:, 7] = 11.0
    second = n_out == 2
    f[:, 7, 7] = torch.where(second, torch.tensor(11.0), torch.tensor(0.0))
    m = torch.zeros(B, 8, dtype=torch.long)
    m[:, 1] = 1
    m[:, 6:] = 1
    am = torch.ones(B, 8, dtype=torch.bool)
    am[:, 7] = second
    return DataStruct(f, m, am)


def _gun_cond(pdgid: int, e_mev: float = 150.0, batch: int = 4) -> torch.Tensor:
    """Returns ``GenerateOut``'s ``[B, 8]`` input: density 1, ``e_mev`` along +z, entry on the -z face, ``pdgid``."""
    cond = torch.zeros(batch, 8)
    cond[:, 0] = 1.0
    cond[:, 3] = e_mev
    cond[:, 6] = -1.0
    cond[:, 7] = pdgid
    return cond


def _fill_edep(value: float):
    """Returns a stand-in for the flow's ``forward`` that writes ``value`` into every event's E_dep token."""
    def forward(batch, *_, rng=None):
        f, m, am = batch
        f = f.clone()
        _F(f).edep.fill_(value)
        return f, m, am
    return forward


def _base_rc(**base_conf):
    """Returns the resolved-config attributes that ``build_base_head`` and ``legacy.base_nn.moment_loss`` read.

    The pdgids are [11, 22], the conditioning scalars Density, Z, A and Size.
    """
    return SimpleNamespace(pdgids_template=torch.tensor([11, 22]), cond_scalars=("Density", "Z", "A", "Size"),
                           base_pretrain_batches=1, base_conf={"base_head": None, **base_conf},
                           base_head_lik=base_conf.get("base_head_lik", False))


GEN_BASE = SimpleNamespace(scale_dist="sm_norm", sm_scale=0.5, kappa=8.0, tanh_theta=True, e_dep_max=1.0)
_PREPPED_E_OUT = [[50, 50, 50, 50], [50, 1, 50, 1], [1, 1, 1, 1],
                  [50, 1, 1, 1], [50, 50, 50, 1], [1, 50, 1, 50]]


def prepped_padded(cond=("Density",), layers=False, n=6, k=4) -> tuple:
    """Returns a padded dataset as ``load_dataset`` cuts and normalises it from raw tokens.

    ``(f, m, am)`` or ``(f, m, am, edep_layers)``: events with 4/2/0/1/3/2 outgoing particles (event 0 at full
    length, event 2 with none).
    """
    g = torch.Generator().manual_seed(0)
    e_out = torch.tensor(_PREPPED_E_OUT, dtype=torch.float32)[:n, :k]
    def tokens(e, shape):
        d = torch.nn.functional.normalize(torch.randn(*shape, 3, generator=g), dim=-1)
        return torch.cat((e[..., None], e[..., None] * d, torch.randn(*shape, 3, generator=g) * 50.0), -1)
    inc = torch.cat((tokens(torch.full((n, 1), 200.0), (n, 1)), torch.full((n, 1, 1), 2212.0)), -1)
    out = torch.cat((tokens(e_out, (n, k)), torch.full((n, k, 1), 22.0)), -1)
    per_event = {"E_dep": torch.rand(n, generator=g) * 100.0}
    for i, name in enumerate(cond):
        per_event[name] = torch.full((n,), 3.0 + i)
    if layers:
        per_event["E_dep_layers"] = torch.rand(n, 3, generator=g) * 30.0
    d = load_dataset(data={"per_particle": {"Incoming": inc, "Outgoing": out}, "per_event": per_event},
                     prep=DataPrep(_prep_config(cond_scalars=list(cond))), cutoff_mev=10.0).data
    n_prefix = len(cond) + 1
    assert (d.am.full[:, n_prefix + 1:].sum(1) == 0).any(), "no zero-outgoing event survived prep"
    return (d.f.full, d.m.full, d.am.full) + ((d.edep_layers,) if layers else ())


PACKED_COND = ("Density", "Z", "A", "Size")


def packed_prep(**kw) -> DataPrep:
    """Returns the ``DataPrep`` the packed-dataset tests load the files of ``write_two_dirs`` with."""
    return DataPrep(_prep_config(cond_scalars=list(PACKED_COND), max_energy=300.0, **kw))


def as_older_file(t: tuple, cutoff: float = 10.0) -> tuple:
    """Returns padded tensors as an older dataset file stores them: the outgoing energy on the legacy log scale.

    The padding takes the scale too, as the legacy ``prep`` gave it.
    """
    f = t[0].clone()
    s = _F(f)
    s.out_energy.copy_(norm_out_energy_log(s.out_energy, s.in_p[..., 0], cutoff))
    return (f, *t[1:])


def write_two_dirs(tmp_path: Path, cond=PACKED_COND, layers=True) -> tuple[Path, Path, Path]:
    """Writes the same ``prepped_padded`` events to three dataset directories and returns their paths.

    ``pad/`` holds only ``data_prepped.pt``, ``pk/`` only ``data_packed.pt`` and ``both/`` both files; each has a
    ``meta.json``. They are older files (``as_older_file``), so the padded and the packed file hold the same tensors.
    """
    t = as_older_file(prepped_padded(cond, layers))
    packed = pack(*t[:3], n_prefix=len(cond) + 1, edep_layers=t[3] if layers else None, out_energy_mev=False)
    meta = {"ntokens": t[0].shape[1], "particles": [22.0, 2212.0], "particles_in": [2212.0],
            "cutoff_mev": 10.0, "cond_scalars": list(cond), "energy_kin": True, "max_energy": 300.0}
    pad, pk, both = dirs = tuple(tmp_path / n for n in ("pad", "pk", "both"))
    for d in dirs:
        d.mkdir()
        fmt = {} if d == pad else {"format": "packed", "n_events": len(packed)}   # as scripts/gen_data.py writes it
        (d / "meta.json").write_text(json.dumps({**meta, **fmt}))
        if d != pk:
            torch.save(t, d / "data_prepped.pt")
        if d != pad:
            torch.save(packed.to_dict(), d / "data_packed.pt")
    return dirs


def _wake_time_gains(vf) -> None:
    """Gives the adaptive norms' zero-initialised ``to_gamma`` weights random values: at init no time changes them."""
    for name, p in vf.named_parameters():
        if "to_gamma.weight" in name:
            torch.nn.init.normal_(p, std=0.1, generator=torch.Generator().manual_seed(2))
