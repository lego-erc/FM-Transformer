"""``model_args.energy_feats``: the field sees each outgoing token's energy in MeV, as ln(E / cutoff) and its sinusoids.

```
ln(E/cut) = (1 - e) ln(cap / cut),   cap = E_in + margin(pid_in, pid_out)       e: the token's energy channel
```

The field otherwise reads its tokens through a linear map, so a line (511 keV: one E, at an E_in-dependent e) needs
differences of its inputs to ~1e-3 (field probe 26.11; with the branch the 511 keV share at 1-10 GeV rises 1.2 -> 3.7 %
from 4 to 32 Euler steps, without it 1.0 -> 1.4 %). The branch's map starts at zero: a fresh branch leaves the field
as it was, and a trained field can take the branch on (``run.resume_from``).
"""

from __future__ import annotations

import math

import torch

from legofmt.config import resolve_legoltng_config
from legofmt.data.write.norm import DataPrep, LnOutEnergy
from legofmt.main.modules import LEGOLtng

from test_helpers import _fake_batch, _tiny_config, _vf_kwargs

ENERGY = {"energy_feats": {"n_freq": 4, "f_max": 64.0}}
TABLE = {211: {22: 5.0, 2212: 40.0}, 22: {211: 0.0}}   # MeV: pi+ -> gamma 5, pi+ -> p 40


def _model(energy: bool = True, **conf) -> LEGOLtng:
    torch.manual_seed(0)
    return LEGOLtng(_tiny_config(ENERGY if energy else None, **conf))


def test_config_gives_the_branch_the_prefix_length() -> None:
    rc = resolve_legoltng_config(_tiny_config(ENERGY))
    assert rc.model_args["energy_feats"] == {"n_freq": 4, "f_max": 64.0, "n_prefix": rc.n_prefix}


def test_a_fresh_branch_leaves_the_field_unchanged() -> None:
    plain, energy = _model(energy=False), _model()
    energy.model.vf.load_state_dict(plain.model.vf.state_dict(), strict=False)
    ds = _fake_batch(B=3, L=5, edep_generated=True)
    kw = _vf_kwargs(plain, ds)
    x, t = ds.f.model_in, torch.full((3, 1), 0.4)
    torch.testing.assert_close(energy.model.vf(x, t=t, **kw), plain.model.vf(x, t=t, **kw), rtol=0, atol=0)


def test_the_model_sets_the_energy_scale() -> None:
    m = _model(out_margin=True, out_excess_mev=TABLE)
    vf, cut = m.model.vf, 10.0
    assert math.isclose(float(vf.energy_lrange), math.log(300.0 / cut), rel_tol=1e-6)
    i, j, k = (int(m.convert_pdgids(torch.tensor([p]))) for p in (211, 22, 2212))
    assert math.isclose(float(vf.energy_margin[i, j]), 5.0 / cut, rel_tol=1e-6)
    assert math.isclose(float(vf.energy_margin[i, k]), 40.0 / cut, rel_tol=1e-6)
    assert float(vf.energy_margin[i, i]) == 0.0 and float(vf.energy_margin[0].abs().sum()) == 0.0   # one species; padding


def test_the_value_is_the_energy() -> None:
    """Tokens on the model scale (DataPrep), the branch's ln(E / cutoff) against their MeV: ``LnOutEnergy`` on the
    field's energy scale, and as the field reads it (a map that passes z = ln(E / cutoff) / lrange on)."""
    m = _model(out_margin=True, out_excess_mev=TABLE)
    dp = DataPrep(m.rc.config)
    e_in = 120.0
    e_out = torch.tensor([11.0, 25.0, 100.0, 150.0])   # above the 10 MeV cutoff; the last proton above E_in: its margin
    pid_out = torch.tensor([22.0, 2212.0, 22.0, 2212.0])
    x = torch.zeros(1, 3 + 4, 7)
    x[0, 2, 0] = dp.pen.to_scalar_e(torch.tensor(e_in))
    x[0, 3:, 0] = dp.norm_out_energy(e_out.double(), torch.tensor(e_in).double(), torch.tensor(211.0), pid_out).float()
    pdg = m.convert_pdgids(torch.cat((torch.tensor([0.0, 0.0, 211.0]), pid_out)))[None, :, None]
    vf, pid = m.model.vf, pdg[0, :, 0]
    scale = LnOutEnergy(x[0, 2, 0], vf.energy_lrange, vf.energy_margin[pid[2], pid[3:]])
    torch.testing.assert_close(scale.inv(x[0, 3:, 0]), torch.log(e_out / 10.0), rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(scale.fwd(torch.log(e_out / 10.0)), x[0, 3:, 0], rtol=1e-4, atol=1e-4)
    with torch.no_grad():
        vf.energy.weight[0, 0] = 1.0
    z = vf._energy_embed(x, pdg, torch.zeros(1, 7, dtype=torch.bool))[0, 3:, 0]
    torch.testing.assert_close(z * vf.energy_lrange, torch.log(e_out / 10.0), rtol=1e-4, atol=1e-4)


def test_only_outgoing_tokens_get_the_branch() -> None:
    """With a non-zero map, the prefix and incoming tokens keep their embedding; the outgoing tokens change."""
    m = _model()
    vf = m.model.vf
    torch.nn.init.normal_(vf.energy.weight)
    ds = _fake_batch(B=2, L=5, edep_generated=True)
    emb = vf._energy_embed(ds.f.model_in, m.convert_pdgids(ds.f.pdgids), ds.m.full == 1)
    n = m.rc.n_prefix
    assert emb[:, :n + 1].abs().sum() == 0 and (emb[:, n + 1:].abs().sum(-1) > 0).all()


def test_the_embedding_is_computed_in_float64() -> None:
    """The input embedding runs in float64 whatever the matmul precision (27.11: TF32 noise, ~1e-3 of the input, is the
    size of the field's resolution floor). Inputs that cancel (+-1e4 on two channels with equal weights) lose their
    small part in a float32 sum; the embedding must keep it."""
    m = _model()
    vf = m.model.vf
    with torch.no_grad():
        for w in (vf.cond_w_mask, vf.cond_w_types, vf.cond_w_pdgids):
            w[:, 0, :, 1] = w[:, 0, :, 0]
    ds = _fake_batch(B=2, L=5, edep_generated=True)
    x = ds.f.model_in.clone()
    x[..., 0], x[..., 1] = 1e4, -1e4 + 0.5
    oh = vf._one_hot(ds.m.full, m.types_embd[:, :5], m.convert_pdgids(ds.f.pdgids))
    w = torch.cat((vf.cond_w_mask[:, 0], vf.cond_w_types[:, 0], vf.cond_w_pdgids[:, 0])).double()
    b = torch.cat((vf.cond_bi_mask, vf.cond_bi_types, vf.cond_bi_pdgids)).double()
    xo = (oh.double().unsqueeze(-1) * x.double().unsqueeze(-2)).flatten(-2)
    ref = (xo @ w.transpose(1, 2).flatten(0, 1) + oh.double() @ b) / 3
    out = vf._embed(x, oh)
    assert out.dtype == x.dtype
    assert (out.double() - ref).abs().max() < 1e-5
