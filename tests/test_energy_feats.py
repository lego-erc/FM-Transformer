"""``model_args.energy_feats``: the field sees each outgoing token's energy in MeV, as ln(E / cutoff) and its sinusoids.

```
ln(E/cut) = (1 - e) ln(cap / cut),   cap = E_in + margin(pid_in, pid_out)       e: the token's energy channel
```

The field otherwise reads its tokens through a linear map, so a line (511 keV: one E, at an E_in-dependent e) needs
differences of its inputs to ~1e-3. The branch's map starts at zero: a fresh branch leaves the field as it was, and a
trained field can take the branch on (``run.resume_from``).
"""

from __future__ import annotations

import math

import pytest
import torch

from legofmt.cfm.energy_embed import ln_out_energy
from legofmt.config import resolve_legoltng_config
from legofmt.data.write.norm import DataPrep
from legofmt.main.modules import LEGOLtng
from test_helpers import _fake_batch, _tiny_config, _vf_kwargs

ENERGY = {"energy_feats": {"n_freq": 4, "f_max": 64.0}}
TABLE = {211: {22: 5.0, 2212: 40.0}, 22: {211: 0.0}}   # MeV: pi+ -> gamma 5, pi+ -> p 40


def _model(energy: bool = True, **conf) -> LEGOLtng:
    torch.manual_seed(0)
    return LEGOLtng(_tiny_config(ENERGY if energy else None, **conf))


def test_a_config_that_stores_the_prefix_length_still_loads() -> None:
    """Older checkpoints hold it with the option; the field reads it off the token layout."""
    rc = resolve_legoltng_config(_tiny_config({"energy_feats": {"n_freq": 4, "f_max": 64.0, "n_prefix": 2}}))
    assert rc.model_args["energy_feats"] == ENERGY["energy_feats"]


def test_a_fresh_branch_leaves_the_field_unchanged() -> None:
    plain, energy = _model(energy=False), _model()
    energy.model.vf.load_state_dict(plain.model.vf.state_dict(), strict=False)
    ds = _fake_batch(B=3, L=5, edep_generated=True)
    kw = _vf_kwargs(plain, ds)
    x, t = ds.f.model_in, torch.full((3, 1), 0.4)
    torch.testing.assert_close(energy.model.vf(x, t=t, **kw), plain.model.vf(x, t=t, **kw), rtol=0, atol=0)


@pytest.mark.parametrize("option", ["energy_feats", "cond_pool"])
def test_the_legacy_forward_refuses_an_option_it_would_leave_out(option) -> None:
    m  = LEGOLtng(_tiny_config({option: ENERGY["energy_feats"] if option == "energy_feats" else True}))
    ds = _fake_batch(B=3, L=5, edep_generated=True)
    x, t_per_token = ds.f.model_in, torch.full((3, 5), 0.4)
    with pytest.raises(NotImplementedError, match=option):
        m.model.vf(x, t=t_per_token, **_vf_kwargs(m, ds))


def test_the_model_sets_the_energy_scale() -> None:
    m = _model(out_margin=True, out_excess_mev=TABLE)
    energy, cut = m.model.vf.energy, 10.0
    assert math.isclose(float(energy.log_range), math.log(300.0 / cut), rel_tol=1e-6)
    i, j, k = (int(m.convert_pdgids(torch.tensor([p]))) for p in (211, 22, 2212))
    assert math.isclose(float(energy.margin[i, j]), 5.0 / cut, rel_tol=1e-6)
    assert math.isclose(float(energy.margin[i, k]), 40.0 / cut, rel_tol=1e-6)
    assert float(energy.margin[i, i]) == 0.0 and float(energy.margin[0].abs().sum()) == 0.0   # one species; padding


def test_the_value_is_the_energy() -> None:
    """Tokens on the model scale (DataPrep), the branch's ln(E / cutoff) against their MeV: ``ln_out_energy`` on
    the field's energy scale, and as the field reads it (a map that passes z = ln(E / cutoff) / log_range on)."""
    m = _model(out_margin=True, out_excess_mev=TABLE)
    dp = DataPrep(m.rc.config)
    e_in = 120.0
    e_out = torch.tensor([11.0, 25.0, 100.0, 150.0])   # above the 10 MeV cutoff; the last proton above E_in: its margin
    pid_out = torch.tensor([22.0, 2212.0, 22.0, 2212.0])
    x = torch.zeros(1, 3 + 4, 7)
    x[0, 2, 0] = dp.pen.to_scalar_e(torch.tensor(e_in))
    x[0, 3:, 0] = dp.norm_out_energy(e_out.double(), torch.tensor(e_in).double(), torch.tensor(211.0), pid_out).float()
    pdg = m.convert_pdgids(torch.cat((torch.tensor([0.0, 0.0, 211.0]), pid_out)))[None, :, None]
    energy, pid = m.model.vf.energy, pdg[0, :, 0]
    ln_e = ln_out_energy(x[0, 3:, 0], x[0, 2, 0], energy.log_range, energy.margin[pid[2], pid[3:]])
    torch.testing.assert_close(ln_e, torch.log(e_out / 10.0), rtol=1e-4, atol=1e-4)
    with torch.no_grad():
        energy.weight[0, 0] = 1.0
    z = energy(x, pdg, torch.zeros(1, 7, dtype=torch.bool))[0, 3:, 0]
    torch.testing.assert_close(z * energy.log_range, torch.log(e_out / 10.0), rtol=1e-4, atol=1e-4)


def test_only_outgoing_tokens_get_the_branch() -> None:
    """With a non-zero map, the prefix and incoming tokens keep their embedding; the outgoing tokens change."""
    m = _model()
    energy = m.model.vf.energy
    torch.nn.init.normal_(energy.weight)
    ds = _fake_batch(B=2, L=5, edep_generated=True)
    emb = energy(ds.f.model_in, m.convert_pdgids(ds.f.pdgids), ds.m.full == 1)
    n = m.rc.n_prefix
    assert emb[:, :n + 1].abs().sum() == 0 and (emb[:, n + 1:].abs().sum(-1) > 0).all()
