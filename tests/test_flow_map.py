"""The flow map (``step_cond``, ``psd_*``): the field's step embedding, the rungs and their teachers, the rung
curriculum, and the joint step (``cfm/flow_map.py``, ``main/train_step.py``)."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from legofmt.cfm.flow_map import flow_map_loss, map_loss, map_targets
from legofmt.cfm.loss import loss_cells
from legofmt.cfm.ode import rk4
from legofmt.cfm.path_sampler import Paths
from legofmt.cfm.state import State, StateManifold, no_latent, update_generated
from legofmt.data.struct import DataStruct
from legofmt.main.modules import LEGOLtng
from test_helpers import _fake_batch, _fit, _step_cond_config, _tiny_config, _vf_kwargs


def _paths(model, ds: DataStruct) -> Paths:
    """Returns the paths from a sample of the base to the data, for a flow without a latent."""
    x0 = model.gen_base_wrapper(ds)
    return Paths(ds, State(x0, no_latent(x0)), State(ds.f.model_in, no_latent(x0)), model._field(ds))


def _vf_call(model, ds, **kw):
    return model.model(model.gen_base_wrapper(ds), **_vf_kwargs(model, ds), **kw)


def _open_gate(model, v: float = 1.0):
    """Sets ``step_gain`` to ``v``; at its initial 0, ``d`` has no effect on the field."""
    with torch.no_grad():
        model.model.vf.step_gain.fill_(v)
    return model


# ---- the field's step embedding --------------------------------------------------------------------------------------

def test_step_cond_gain_is_zero_init_and_1d() -> None:
    """At initialisation the field must give the instantaneous velocity for every ``d``: otherwise an untrained flow
    map is arbitrarily wrong at ``d > 0``. ``step_gain`` is 1-D so that ``muon_factory`` routes it to AdamW:
    Newton-Schulz would discard the magnitude of a gain."""
    model = _fit(LEGOLtng(_step_cond_config()), train=False)
    ds = _fake_batch()
    assert model.model.vf.step_gain.ndim == 1
    assert float(model.model.vf.step_gain.detach().abs().sum()) == 0.0
    torch.manual_seed(0); ref = _vf_call(model, ds, t=torch.tensor(0.3))
    for dv in (0.0, 0.125, 0.5, 1.0):
        torch.manual_seed(0)
        out = _vf_call(model, ds, t=torch.tensor(0.3), d=torch.tensor(dv))
        assert torch.equal(ref, out), f"d={dv} deviates from the velocity slice at init"


def test_step_cond_zero_is_the_velocity_slice() -> None:
    """With a non-zero ``step_gain``, ``d = 0`` must still reproduce the field without ``d`` exactly: that makes a
    checkpoint trained without the flow map a valid warm start."""
    model = _fit(_open_gate(LEGOLtng(_step_cond_config())), train=False)
    ds = _fake_batch()
    torch.manual_seed(0); out_none = _vf_call(model, ds, t=torch.tensor(0.3))
    torch.manual_seed(0); out_zero = _vf_call(model, ds, t=torch.tensor(0.3), d=torch.tensor(0.0))
    torch.manual_seed(0); out_half = _vf_call(model, ds, t=torch.tensor(0.3), d=torch.tensor(0.5))
    assert torch.equal(out_none, out_zero), "d=0 differs from d=None"
    assert not torch.allclose(out_none, out_half), "gate open but d=0.5 changes nothing"


def test_step_cond_distinguishes_t_from_d() -> None:
    """The embeddings of ``t`` and ``d`` must differ in form: built on one frequency bank with the same sin/cos
    interleave, their sum is symmetric under swapping ``t`` and ``d``, and the field cannot tell (t=0.2, d=0.8) from
    (t=0.8, d=0.2)."""
    model = _fit(_open_gate(LEGOLtng(_step_cond_config())), train=False)
    ds = _fake_batch()
    a = _vf_call(model, ds, t=torch.tensor(0.2), d=torch.tensor(0.8))
    b = _vf_call(model, ds, t=torch.tensor(0.8), d=torch.tensor(0.2))
    assert not torch.allclose(a, b), "(t, d) is degenerate under swapping"


def test_step_emb_is_smooth_in_d() -> None:
    """Nearby ``d`` must have similar embeddings, or the field cannot interpolate between the dyadic steps the loss
    trains and every ``d`` is an unrelated task (an 8-octave frequency bank has cosine similarity 0.35 here). The
    embedding must also vanish as ``d -> 0``: the average velocity over a vanishing interval is the instantaneous
    one."""
    vf = _open_gate(LEGOLtng(_step_cond_config())).model.vf
    t = torch.zeros(1, 1)
    emb = lambda d: (vf._time_emb(t, torch.tensor([[float(d)]])) - vf._time_emb(t, None)).flatten().detach()
    cs = torch.nn.functional.cosine_similarity
    for d0 in (0.125, 0.25, 0.5, 1.0):
        sim = cs(emb(d0), emb(d0 + 0.01), dim=0)
        assert sim > 0.9, f"emb_d not smooth at d={d0}: cos={sim:.3f}"
    # still separable across octaves, otherwise d carries no information
    assert cs(emb(0.5), emb(0.25), dim=0) < 0.9, "octaves not distinguishable"
    # and it decays towards d = 0, the instantaneous velocity
    assert emb(2 ** -7).norm() < 0.4 * emb(0.5).norm()
    assert emb(0.0).norm() == 0.0


def test_step_cond_loads_legacy_state_dict() -> None:
    """A checkpoint without ``step_gain`` gets it at 0, where the field ignores ``d``: the checkpoint keeps its velocity
    field instead of gaining a broken flow map."""
    sd    = LEGOLtng(_tiny_config()).model.vf.state_dict()
    model = LEGOLtng({**_step_cond_config(), "state_dict": sd})
    assert "step_gain" not in sd
    assert model.model.vf.step_gain.tolist() == [0.0]
    assert "freqs_d" not in model.model.vf.state_dict(), "freqs_d must not be persistent"


def test_step_cond_euler_step_budgets_differ() -> None:
    model = _fit(LEGOLtng(_step_cond_config()), train=False)
    ds = _fake_batch(B=4)
    base = model.gen_base_wrapper(ds)
    one = model.solve(ds, x_init=base, method="euler", step_size=1.0)
    four = model.solve(ds, x_init=base, method="euler", step_size=0.25)
    assert one.shape == four.shape == base.shape
    assert torch.isfinite(one).all() and torch.isfinite(four).all()
    assert not torch.allclose(one, four), "step budget had no effect"


# ---- the rungs, their teachers and the loss --------------------------------------------------------------------------

# every event on the smallest rung, its teacher the two half steps of the instantaneous velocity: the field calls of a
# step are then the velocity forward, two teacher calls on the flow-map events and the prediction
_HALF_STEP_ANCHOR = dict(psd_long_n_steps=8, psd_method="euler")


def _anchor_targets(**model_conf):
    """Returns a tiny flow-map model whose every event takes the shortest step (d = 1/8 only), the field on its batch
    and its ``map_targets``: ``(model, field, (s_start, t_start, d, target))``."""
    model = _fit(LEGOLtng(_step_cond_config(psd_long_n_steps=8, **model_conf)))
    paths = _paths(model, _fake_batch(B=32))
    return model, paths.field, map_targets(model, paths)


def _steps_asked(model, calls: int = 40) -> tuple[set, set]:
    """Returns the step sizes ``d`` that ``calls`` flow-map losses ask of the field: predictions', teacher's."""
    paths = _paths(model, _fake_batch(B=64))
    predicted, teacher = set(), set()

    def spy(_module, _args, inputs):
        vals = {round(float(v), 8) for v in inputs["d"]}
        (predicted if torch.is_grad_enabled() else teacher).update(vals)

    hook = model.model.register_forward_pre_hook(spy, with_kwargs=True)
    for _ in range(calls):
        flow_map_loss(model, paths)
    hook.remove()
    return predicted, teacher


def test_flow_map_is_anchored_at_zero() -> None:
    """The predictions cover ``d`` in {1, ..., 1/short}, but the teacher asks for ``d / 2``, which for
    the shortest step is one octave below them and supervised by nothing. The shortest step's teacher must therefore
    use ``d = 0``, the instantaneous velocity: otherwise every step stands on an arbitrary function."""
    short = 8
    model = _fit(LEGOLtng(_step_cond_config(psd_short_n_steps=short)))
    supervised, teacher = _steps_asked(model)

    assert 0.0 in teacher, "the map is not anchored: d=0 is never the teacher"
    unsupervised = {d for d in teacher if d > 0} - supervised
    assert not unsupervised, f"teacher queries unsupervised d: {sorted(unsupervised)}"
    assert min(d for d in supervised) == 1 / short


def test_anchor_euler_in_two_steps_is_the_half_step_teacher() -> None:
    """``psd_method: euler`` in 2 steps is the anchor from before the key existed: two half steps of the
    instantaneous velocity."""
    model, field, (s_start, t_start, d, tgt) = _anchor_targets(psd_method="euler")
    assert torch.all(d == 2.0 ** -3)
    man, zero = StateManifold(model.model.manifold), torch.zeros_like(d)
    with torch.no_grad():
        s_mid = update_generated(s_start, man.expmap(s_start, d / 2 * field(s_start, t_start, d=zero)), field.gen)
        s_end = update_generated(s_mid, man.expmap(s_mid, d / 2 * field(s_mid, t_start + d / 2, d=zero)), field.gen)
    torch.testing.assert_close(tgt.x, (man.logmap(s_start, s_end) / d).x)


def test_anchor_rk4_is_the_samplers_rk4() -> None:
    """The anchor takes its events' steps together, each from its own ``t_start``; that is the sampler's rk4
    (``ode.rk4``) from one ``t_start`` for every event of the batch. The default anchor is rk4 in 2 steps."""
    model, field, (s_start, t_start, d, tgt) = _anchor_targets()
    assert (model.rc.psd_method, model.rc.psd_steps) == ("rk4", 2)
    man, h = StateManifold(model.model.manifold), 2.0 ** -3
    for t in t_start.unique():
        r = (t_start.squeeze(-1) == t).nonzero().squeeze(-1)
        f = field.subset(r)
        with torch.no_grad():
            s_mid = update_generated(s_start.at(r), rk4(f, man, s_start.at(r), t, t + h / 2), f.gen)
            s_end = update_generated(s_mid, rk4(f, man, s_mid, t + h / 2, t + h), f.gen)
        torch.testing.assert_close(tgt.x[r], man.logmap(s_start.at(r), s_end).x / h)


def test_psd_long_n_steps_drops_the_long_rungs() -> None:
    """With ``psd_long_n_steps`` 4 and ``psd_short_n_steps`` 8 the map learns d = 1/4 and 1/8 only; the 1/4 rung's
    teacher asks for 1/8, the anchor for 0."""
    model = _fit(LEGOLtng(_step_cond_config(psd_long_n_steps=4)))
    predicted, teacher = _steps_asked(model)
    assert predicted == {0.25, 0.125}, predicted
    assert teacher == {0.125, 0.0}, teacher
    for long in (0, 3, 16):
        with pytest.raises(ValueError, match="psd_long_n_steps"):
            LEGOLtng(_step_cond_config(psd_long_n_steps=long))
    with pytest.raises(ValueError, match="psd_method"):
        LEGOLtng(_step_cond_config(psd_method="dopri5"))


def test_cell_weights_weight_the_loss_cells_as_the_velocity_loss() -> None:
    """``psd_cell_weights``: ``L_fm`` is the loss cells' means weighted by exp(-lv), the velocity loss's
    weights, as a weighted mean; off, it is the plain mean over the channels."""
    model = _fit(LEGOLtng(_step_cond_config(psd_cell_weights=True, learned_loss_weights=True,
                                            edep_cell=True)))
    with torch.no_grad():
        model.lv.copy_(torch.tensor([-3.7, -1.8, -2.4, -0.2]))   # as converged velocity weights
    ds = _fake_batch(B=16)
    shape = ds.f.full.shape[:2] + (7,)
    pred, tgt = State(torch.randn(shape), torch.zeros(16, 0)), State(torch.randn(shape), torch.zeros(16, 0))
    gen = (ds.m.full == 1).unsqueeze(-1) & ds.am.full.unsqueeze(-1)
    cells = loss_cells(State((pred.x - tgt.x) ** 2, pred.z), ds, edep_cell=True)
    w = torch.exp(-model.lv.detach())
    torch.testing.assert_close(map_loss(model, pred, tgt, ds), (w * cells).sum() / w.sum())
    plain = _fit(LEGOLtng(_step_cond_config()))
    torch.testing.assert_close(map_loss(plain, pred, tgt, ds),
                               ((pred.x - tgt.x) ** 2 * gen).sum() / (gen.sum() * 7))


def test_psd_every_gates_the_term() -> None:
    """With ``psd_every`` 2, an odd ``global_step`` skips the flow-map term and its three field calls."""
    model = _fit(LEGOLtng(_step_cond_config(psd_every=2, **_HALF_STEP_ANCHOR)))
    seen = []
    orig = model.model.vf.forward
    model.model.vf.forward = lambda *a, _o=orig, **k: (seen.append(1), _o(*a, **k))[1]

    torch.manual_seed(0); model._step(_fake_batch(), 0)
    on = len(seen)                      # global_step 0: the velocity loss, two teacher half steps, the prediction
    seen.clear()
    with patch.object(LEGOLtng, "global_step", 1):
        torch.manual_seed(0); model._step(_fake_batch(), 0)
    off = len(seen)                     # global_step 1: the velocity loss only
    assert on == 4 and off == 1, f"expected 4 forwards on, 1 off; got {on}, {off}"


@pytest.mark.parametrize("every", [1, 2, 3, 4, 10])
def test_the_flow_map_is_logged_at_every_write(every) -> None:
    """Every 50 steps Lightning writes the last values it was given: the flow map's too, from up to ``psd_every`` - 1
    steps before."""
    model = _fit(LEGOLtng(_step_cond_config(psd_every=every)))
    model._trainer = SimpleNamespace(log_every_n_steps=50, should_stop=False)
    logged = {}
    with patch.object(model, "log_dict", lambda logs, **_: logged.update(logs)):
        for step in range(50 - every, 50):
            with patch.object(LEGOLtng, "global_step", step):
                model._step(_fake_batch(), 0)
    assert {"loss/energy", "loss/psd"} <= set(logged)


def test_flow_map_under_learned_loss_weights() -> None:
    """Unweighted, the flow-map loss is ~1/2000 of the velocity loss, so it is normalised by a log-variance of its
    own (``lv_flow``) rather than by a hand-set factor."""
    model = LEGOLtng(_step_cond_config(learned_loss_weights=True))
    assert hasattr(model, "lv_flow") and model.lv_flow.ndim == 1
    ids = {id(p) for gr in model.opt.param_groups for p in gr["params"]}
    assert id(model.lv_flow) in ids, "lv_flow never reached the optimizer"
    _fit(model)._step(_fake_batch(), 0).backward()
    assert model.lv_flow.grad is not None and float(model.lv_flow.grad.abs()) > 0

    # exp(lv_flow) must track E[L_fm]: drive it with a constant flow-map loss
    const = 0.05
    with patch("legofmt.main.train_step.flow_map_loss", lambda *a, **k: torch.tensor(const)):
        opt = torch.optim.Adam([model.lv_flow], lr=0.1)
        for _ in range(400):
            opt.zero_grad()
            model._step(_fake_batch(), 0).backward()
            opt.step()
    got = float(model.lv_flow.detach().exp())
    assert abs(got - const) / const < 0.2, f"exp(lv_flow)={got:.4f}, expected ~{const}"


def test_max_loss_weight_flow_is_its_own_floor() -> None:
    """A learned loss weight settles at ``lv = log(L)``, and the flow-map loss runs three decades below the velocity
    cells, so ``max_loss_weight_flow`` gives ``lv_flow`` a floor of its own."""
    m = LEGOLtng(_tiny_config({"step_cond": True}, learned_loss_weights=True, psd_fac=1.0,
                              max_loss_weight_flow=-10.0))
    assert m.rc.max_loss_weight == -6.0 and m.rc.max_loss_weight_flow == -10.0
    _fit(m)
    with torch.no_grad():
        m.lv_flow.fill_(-20.0)
    m._step(_fake_batch(), 0).backward()  # global_step 0: the flow-map term fires
    assert float(m.lv_flow) == -10.0 and float(m.lv_flow.grad) != 0.0
    plain = LEGOLtng(_tiny_config(learned_loss_weights=True))
    assert plain.rc.max_loss_weight_flow == plain.rc.max_loss_weight, "default must follow max_loss_weight"


# ---- the config ------------------------------------------------------------------------------------------------------

def test_psd_requires_step_cond() -> None:
    with pytest.raises(ValueError, match="step_cond"):
        LEGOLtng(_tiny_config(psd_fac=1.0))


def test_trained_checkpoint_without_step_cond_loads() -> None:
    """``step_cond`` is a requirement of training only: early checkpoints carry a non-zero ``psd_fac`` without it and
    must still load for inference."""
    cfg = _tiny_config(psd_fac=1.0)
    cfg["state_dict"] = LEGOLtng(_tiny_config()).model.vf.state_dict()
    LEGOLtng(cfg)


def test_old_one_step_euler_keys_load_as_psd() -> None:
    """Older configs name the keys ``one_step_euler_*`` and count the rungs (``sections``): they load with the same
    meaning."""
    rc = LEGOLtng(_tiny_config({"step_cond": True}, one_step_euler_fac=0.5, one_step_euler_sections=4,
                               one_step_euler_frac=0.25)).rc
    assert (rc.psd_fac, rc.psd_long_n_steps, rc.psd_short_n_steps, rc.psd_frac) == (0.5, 1, 8, 0.25)


# ---- the rung curriculum (psd_unlock) --------------------------------------------------------------------------------

def _at_fraction(f: float, total: int = 100):
    """Puts the training clock at ``f`` of a run of ``total`` optimizer steps (``global_step``, the trainer's count)."""
    return patch.multiple(LEGOLtng, global_step=round(f * total),
                          trainer=SimpleNamespace(estimated_stepping_batches=total))


def test_psd_unlock_resolves() -> None:
    """The key must reach the run config: an unknown ``model_conf`` key is dropped without a word, which would train a
    curriculum run on every rung from step 0."""
    assert LEGOLtng(_step_cond_config()).rc.psd_unlock == 0.0
    assert LEGOLtng(_step_cond_config(psd_unlock=0.5)).rc.psd_unlock == 0.5
    for u in (-0.1, 1.5):
        with pytest.raises(ValueError, match="psd_unlock"):
            LEGOLtng(_step_cond_config(psd_unlock=u))


@pytest.mark.parametrize("f, steps", [(0.0, {0.125}), (0.2, {0.25, 0.125}), (0.5, {1.0, 0.5, 0.25, 0.125})])
def test_curriculum_unlocks_the_rungs_from_the_smallest_step_up(f, steps) -> None:
    """With u = 0.5 and the steps d = 1 to 1/8, 1 + floor(3 min(1, f / 0.5)) rungs are drawn, the shortest first: at
    f = 0 only d = 1/8, whose teacher stays the instantaneous velocity (d = 0); every rung from f = u on."""
    model = _fit(LEGOLtng(_step_cond_config(psd_unlock=0.5)))
    with _at_fraction(f):
        predicted, teacher = _steps_asked(model)
    assert predicted == steps
    assert 0.0 in teacher and teacher - {0.0} <= predicted


def test_validation_draws_every_rung() -> None:
    """Validation scores every rung at any point of training, so its flow-map loss compares across runs."""
    model = _fit(LEGOLtng(_step_cond_config(psd_unlock=0.5)), train=False)
    with _at_fraction(0.0):
        predicted, _ = _steps_asked(model)
    assert predicted == {1.0, 0.5, 0.25, 0.125}


def test_unlocked_curriculum_draws_as_without_one() -> None:
    """Once every rung is unlocked the loss equals the run without a curriculum, draw for draw (same seed)."""
    plain = _fit(LEGOLtng(_step_cond_config()))
    cur = _fit(LEGOLtng(_step_cond_config(psd_unlock=0.5)))
    cur.load_state_dict(plain.state_dict())
    paths, losses = _paths(plain, _fake_batch(B=64)), []
    for model, f in ((plain, 0.0), (cur, 0.75), (cur, 0.0)):
        torch.manual_seed(0)
        with _at_fraction(f):
            losses.append(flow_map_loss(model, paths._replace(field=model._field(paths.ds_t))))
    assert torch.equal(losses[0], losses[1])
    assert not torch.equal(losses[0], losses[2])   # the flag acts


def test_curriculum_logs_the_top_rung() -> None:
    """A curriculum run logs ``flow_map/top_rung``, the largest step's rung it draws (the proof the flag is active);
    a run without one logs nothing new."""
    for u, expected in ((0.5, 3.0), (0.0, None)):
        model = _fit(LEGOLtng(_step_cond_config(psd_unlock=u)))
        seen = {}
        with _at_fraction(0.0), patch.object(model, "_log_step", seen.update):
            model._step(_fake_batch(), 0)
        top = seen.get("flow_map/top_rung")
        assert (top is None) if expected is None else (float(top) == expected), f"u={u}: logged {top}"


# ---- the flow map in the velocity loss's forward (psd_frac) ----------------------------------------------------------

def _forward_log(model) -> list[tuple[bool, int, set]]:
    """Records every field call as (with gradient, events, the events told a step d > 0); returns the live list."""
    calls = []

    def spy(_module, args, inputs):
        stepped = set((inputs["d"].squeeze(-1) > 0).nonzero().flatten().tolist())
        calls.append((torch.is_grad_enabled(), len(args[0]), stepped))

    model.model.register_forward_pre_hook(spy, with_kwargs=True)
    return calls


def test_psd_frac_resolves_and_is_checked() -> None:
    assert LEGOLtng(_step_cond_config(psd_frac=0.25)).rc.psd_frac == 0.25
    for bad in ({"psd_frac": 1.0}, {"psd_frac": -0.1},
                {"psd_frac": 0.25, "psd_every": 2}):
        with pytest.raises(ValueError, match="psd_frac"):
            LEGOLtng(_step_cond_config(**bad))


def test_joint_step_is_one_forward_after_the_teacher_on_a_quarter() -> None:
    """With ``psd_frac`` 0.25 a training step calls the field three times: the teacher's two half steps on
    a quarter of the events, without gradient, then one forward on every event, in which that quarter is told its
    step d > 0 and the rest d = 0 (every event on the smallest rung, anchored by two half steps)."""
    model = _fit(LEGOLtng(_step_cond_config(psd_frac=0.25, **_HALF_STEP_ANCHOR)))
    calls = _forward_log(model)
    model._step(_fake_batch(B=16), 0)
    assert [(grad, n) for grad, n, _ in calls] == [(False, 4), (False, 4), (True, 16)]
    assert len(calls[-1][2]) == 4


def test_psd_fac_zero_is_off_whatever_psd_frac_says() -> None:
    """With ``psd_fac`` 0 every event trains the velocity, in the only field call."""
    model = _fit(LEGOLtng(_step_cond_config(psd_fac=0.0, psd_frac=0.25)))
    calls = _forward_log(model)
    model._step(_fake_batch(B=16), 0)
    assert calls == [(True, 16, set())]


def test_joint_step_splits_the_events_between_the_two_losses() -> None:
    """The events told a step are exactly the ones left out of the velocity cells, and they are drawn at random (not
    the first rows of a length-sorted batch)."""
    model = _fit(LEGOLtng(_step_cond_config(psd_frac=0.25)))
    calls, velocity_rows, orig = _forward_log(model), [], model.reduce_loss

    def reduce(sq, ds):
        velocity_rows.append(set(((ds.m.full == 1) & (ds.am.full == 1)).any(1).nonzero().flatten().tolist()))
        return orig(sq, ds)

    picked = set()
    with patch.object(model, "reduce_loss", reduce):
        for seed in range(4):
            torch.manual_seed(seed)
            model._step(_fake_batch(B=16), 0)
            stepped = calls[-1][2]
            assert len(stepped) == 4 and stepped.isdisjoint(velocity_rows[-1])
            assert stepped | velocity_rows[-1] == set(range(16))
            picked.add(frozenset(stepped))
    assert len(picked) > 1


def test_joint_step_leaves_validation_as_it_was() -> None:
    """Validation keeps both losses on every event (the velocity forward, the teacher, the prediction), so its
    losses compare with runs without the option."""
    model = _fit(LEGOLtng(_step_cond_config(psd_frac=0.25, **_HALF_STEP_ANCHOR)), train=False)
    calls = _forward_log(model)
    with torch.no_grad():
        model._step(_fake_batch(B=16), 0)
    assert [n for _, n, _ in calls] == [16, 16, 16, 16]
    assert calls[0][2] == set() and len(calls[-1][2]) == 16
