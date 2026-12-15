"""`BlackBoxBackend` (#7): one feature builder for training and the twin, no leakage, NaN and off-policy safety,
checkpoints, speed. The #5 contract test runs it too (tests/test_greybox_backend.py)."""

import math
import time

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from fridge_twin.blackbox.backend import BlackBoxBackend, load_checkpoint, save_checkpoint  # noqa: E402
from fridge_twin.blackbox.config import TwinConfig  # noqa: E402
from fridge_twin.blackbox.data import (EXO_FEATURES, PREDICTED, Scaler, episode_arrays,  # noqa: E402
                                       simulate_valves)
from fridge_twin.blackbox.models import build_model  # noqa: E402
from fridge_twin.env import EnvConfig, Episode, FillEnv, ReplayPolicy, StepInput  # noqa: E402
from fridge_twin.env.config import SEPARATOR_SETPOINTS_SLM  # noqa: E402

from .blackbox_helpers import bb_episode  # noqa: E402
from .test_env import act  # noqa: E402


def _run(backend, ep, steps=None, policy=None):
    env = FillEnv(backend, config=EnvConfig())
    env.reset(options={"episode": ep, "setpoint_k": 1.8})
    pol = policy or ReplayPolicy(ep)
    out = []
    for _ in range(steps or len(ep) - 1):
        _, _, term, trunc, info = env.step(pol(env.t + 1))
        out.append(dict(env.obs))
        if term or trunc:
            break
    return out


def test_exo_row_matches_episode_arrays():
    ep = bb_episode(n=80, fill_at=20, fill_len=18)
    expected = episode_arrays(ep, simulate_valves(ep, EnvConfig())).exo
    b = BlackBoxBackend()
    rows = []
    b.on_exo = rows.append
    _run(b, ep)
    got = np.array(rows)
    keep = [i for i, f in enumerate(EXO_FEATURES) if f != "magnet_lhe_l_bookkept"]   # bookkeeping differs by design
    assert got.shape == (79, 18)
    assert np.allclose(got[:, keep], expected[1:, keep], equal_nan=True)


def test_rollout_ignores_recorded_minutes_after_the_first():
    ep = bb_episode(n=60, fill_at=20)
    noisy = ep.frame.copy()
    rng = np.random.default_rng(1)
    for c in PREDICTED:
        noisy.iloc[1:, noisy.columns.get_loc(c)] = rng.normal(500, 300, len(noisy) - 1)
    a = _run(BlackBoxBackend(), ep, 30, ReplayPolicy(ep))
    b = _run(BlackBoxBackend(), Episode(ep.episode_id, noisy), 30, ReplayPolicy(ep))
    for x, y in zip(a, b):
        assert all(x[c] == y[c] for c in PREDICTED)


def test_nan_context_minute_keeps_outputs_finite():
    f = bb_episode(n=40).frame.copy()
    f.iloc[10:15, f.columns.get_loc("ctx__magnet_return_torr")] = np.nan
    f.iloc[12, f.columns.get_loc("obs__ivc_torr")] = np.nan
    for o in _run(BlackBoxBackend(), Episode("E901", f)):
        assert all(math.isfinite(o[c]) for c in PREDICTED)


@pytest.mark.parametrize("family", ["gru", "transformer"])
def test_off_policy_actions_stay_finite_and_clipped(family):
    ep = bb_episode(n=130)
    sep40 = SEPARATOR_SETPOINTS_SLM.index(40.0)
    outs = _run(BlackBoxBackend(family=family), ep, 120, lambda step: act(rv=3.0, bv=3.0, sep=sep40, gv=0.0))
    for o in outs:
        assert all(math.isfinite(o[c]) for c in PREDICTED)
        assert 0.0 <= o["obs__nose_lhe_pct"] <= 100.0 and o["obs__fridge_100_torr"] <= 125.234


def test_checkpoint_round_trip_and_family_mismatch(tmp_path):
    cfg = TwinConfig.for_family("gru", hidden=8)
    torch.manual_seed(3)
    model = build_model(cfg)
    ep = bb_episode(n=40)
    scaler = Scaler.fit([ep.frame], list(PREDICTED))
    scaler = Scaler({**scaler.mean, **{f: 0.0 for f in EXO_FEATURES}}, {**scaler.std, **{f: 1.0 for f in EXO_FEATURES}})
    save_checkpoint(tmp_path / "m.pt", model, cfg, scaler, np.zeros(18), {"fold": 0})
    m2, cfg2, sc2, med2, meta = load_checkpoint(tmp_path / "m.pt")
    assert cfg2 == cfg and sc2 == scaler and meta == {"fold": 0}
    a = _run(BlackBoxBackend(tmp_path / "m.pt"), ep, 10)
    b = _run(BlackBoxBackend(tmp_path / "m.pt"), ep, 10)
    assert a == b
    with pytest.raises(ValueError, match="family"):
        BlackBoxBackend(tmp_path / "m.pt", family="transformer")


@pytest.mark.parametrize("family", ["gru", "transformer"])
def test_one_step_is_fast_enough_for_rl(family):
    ep = bb_episode(n=120)
    b = BlackBoxBackend(family=family)
    b.reset(ep)
    times = []
    for s in range(1, 100):
        inp = StepInput(step=s, valves_end={"rv": 1.0, "bv": 0.0, "gvb": 0.237},
                        valves_mean={"rv": 1.0, "bv": 0.0, "gvb": 0.237}, separator_slm=20.0, gv_mode="manual",
                        gv_setpoint_torr=None, context=ep.context_at(s))
        t0 = time.perf_counter()
        b.step(inp)
        times.append(time.perf_counter() - t0)
    assert np.median(times[5:]) < 5e-3


def test_a_runaway_model_is_clipped_to_the_gauges_and_ten_sigma():
    b = BlackBoxBackend()
    with torch.no_grad():
        b.model.dz_head.bias.fill_(5.0)            # every channel climbs 5 sigma a minute
    ep = bb_episode(n=60)
    for o in _run(b, ep, 40):
        assert o["obs__fridge_1000_torr"] <= 1000.0 and o["obs__nose_lhe_pct"] <= 100.0
    assert float(b.z.abs().max()) <= 10.0 + 1e-6
