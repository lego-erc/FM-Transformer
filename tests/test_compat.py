"""The paths that keep old checkpoints and configs loading (``legofmt/compat.py`` and the config migrations).

They run only when an old checkpoint or config is loaded, which no other test does. ``test_xt_compat.py`` covers the
qk-norm scale; this file covers the rest.
"""

from __future__ import annotations

import warnings

import pytest
import torch

from legofmt.cfm.cfm_trafo_x import CFMTrafo_x
from legofmt.config import (
    build_manifold, resolve_legoltng_config, resolve_mult_config,
)
from test_helpers import _tiny_config


# ---- config keys -----------------------------------------------------------------------------------------------------

def test_ntokens_is_renamed_to_max_seq_l() -> None:
    """Old checkpoints name ``max_seq_l`` ``ntokens``."""
    c = _tiny_config()
    ma = c["config"]["model_conf"]["model_args"]
    ma["ntokens"] = ma.pop("max_seq_l")
    rc = resolve_legoltng_config(c)
    assert rc.model_args["max_seq_l"] == 5
    assert "ntokens" not in rc.model_args


def test_project_in_checkpoint_sets_dim_in_out() -> None:
    """A checkpoint with ``vf.project_in`` weights gets ``dim_in_out = h_dim``: only then does the field build them."""
    c = _tiny_config()
    c["state_dict"] = {"vf.project_in.weight": torch.zeros(16, 7)}
    rc = resolve_legoltng_config(c)
    assert rc.model_args["dim_in_out"] == rc.model_args["h_dim"]


def test_no_project_in_leaves_dim_in_out_unset() -> None:
    rc = resolve_legoltng_config(_tiny_config())
    assert "dim_in_out" not in rc.model_args


# ---- manifold spec ---------------------------------------------------------------------------------------------------

def test_string_manifold_spec_still_builds_and_warns() -> None:
    with pytest.warns(DeprecationWarning, match="String manifold specs"):
        man = build_manifold("ProductManifold([Euclidean(), Sphere(), Sphere()], (1, 3, 3))")
    ref = build_manifold([
        {"name": "euclidean", "dim": 1},
        {"name": "sphere", "dim": 3},
        {"name": "sphere", "dim": 3},
    ])
    assert man.ambient_dims == ref.ambient_dims
    assert [type(m).__name__ for m in man.manifolds] == [type(m).__name__ for m in ref.manifolds]


# ---- CFMTrafo_x parameter names --------------------------------------------------------------------------------------

_RENAMES = {
    "l_mask_": "cond_w_mask", "b_mask_": "cond_bi_mask", "bo_mask_": "cond_bo_mask",
    "l_types_": "cond_w_types", "b_types_": "cond_bi_types", "bo_types_": "cond_bo_types",
    "l_pdgids_": "cond_w_pdgids", "b_pdgids_": "cond_bi_pdgids", "bo_pdgids_": "cond_bo_pdgids",
    "energy_lrange": "energy.log_range", "energy_margin": "energy.margin",
}


def _trafo() -> CFMTrafo_x:
    return CFMTrafo_x(h_dim=16, nlayers=1, nhead=2, in_dim=7, max_seq_l=5,
                      ntypes=4, nvtypes=2, npdgids=4, ff_mult=1, energy_feats={"n_freq": 4})


def test_legacy_param_names_are_remapped_on_load() -> None:
    """Old checkpoints name the parameters ``l_mask_`` / ``b_mask_`` / ... instead of ``cond_w_mask`` / ..."""
    ref = _trafo()
    ref.energy.log_range.fill_(3.0)
    sd = ref.state_dict()
    inv = {new: old for old, new in _RENAMES.items()}
    legacy = {inv.get(k, k): v for k, v in sd.items()}
    assert _RENAMES.keys() <= legacy.keys(), "fixture did not produce the legacy keys"

    fresh = _trafo()
    with pytest.warns(DeprecationWarning, match="Remapping legacy CFMTrafo_x"):
        fresh.load_state_dict(legacy)
    for k, v in sd.items():
        assert torch.equal(fresh.state_dict()[k], v), k


def test_current_param_names_load_without_warning() -> None:
    ref, fresh = _trafo(), _trafo()
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        fresh.load_state_dict(ref.state_dict())


# ---- multiplicity heads ----------------------------------------------------------------------------------------------

def _mult_ckpt(state_dict: dict) -> dict:
    return {
        "state_dict": state_dict,
        "config": {
            "mm_conf": {
                "model_args": {"h_dim": 8},
                "h_dim": 8,
                "ptypes": torch.tensor([11, 22]),
                "ptypes_in": torch.tensor([11]),
                "max_out_particles": 3,
                "max_count": 3,
                "cond_scalars": ("Density",),
            },
            "dl_conf": {},
        },
    }


def test_per_position_mult_heads_are_fused() -> None:
    """Old checkpoints hold one ``proj_out_.{i}`` / ``embd_in_.{i}`` module per position; they load as fused tensors."""
    n_pos, h, n_cls = 2, 8, 3
    ws = [torch.randn(n_cls, h) for _ in range(n_pos)]
    bs = [torch.randn(n_cls) for _ in range(n_pos)]
    embd = [torch.randn(4, h) for _ in range(n_pos - 1)]
    sd = {"keep.me": torch.zeros(1)}
    for i, (w, b) in enumerate(zip(ws, bs)):
        sd[f"proj_out_.{i}.weight"], sd[f"proj_out_.{i}.bias"] = w, b
    for i, e in enumerate(embd):
        sd[f"embd_in_.{i}.weight"] = e

    rc = resolve_mult_config(_mult_ckpt(sd))
    out = rc.state_dict

    assert not any(k.startswith(("proj_out_.", "embd_in_.")) for k in out
                   if k not in ("embd_in_.weight",))
    assert out["keep.me"].shape == (1,)
    assert torch.equal(out["proj_out_w"], torch.stack([w.t().contiguous() for w in ws]))
    assert torch.equal(out["proj_out_b"], torch.stack(bs))
    assert torch.equal(out["embd_in_.weight"], torch.cat(embd, dim=0))


def test_fused_mult_heads_pass_through_untouched() -> None:
    sd = {"proj_out_w": torch.randn(2, 8, 3), "proj_out_b": torch.randn(2, 3)}
    out = resolve_mult_config(_mult_ckpt(dict(sd))).state_dict
    for k, v in sd.items():
        assert torch.equal(out[k], v), k
