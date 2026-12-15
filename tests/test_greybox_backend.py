"""The twin backend contract (#5 interface, added in #37), parametrised over every backend, and the grey-box
backend's own rules: reset, placeholder channels, saturation, speed."""

import math
import time

import numpy as np
import pytest

from fridge_twin.env import OBS_CHANNELS, FillEnv, ReplayBackend, ReplayPolicy, StepInput
from fridge_twin.greybox import column
from fridge_twin.greybox.backend import (PHYSICS_CHANNELS, PLACEHOLDER_CHANNELS, REPLAYED_CHANNELS,
                                         GreyBoxBackend)
from fridge_twin.greybox.params import GreyBoxParams, save_params

from .test_env import BASE, act, episode, frame

BACKENDS = {"replay": ReplayBackend, "greybox": GreyBoxBackend}
try:                                   # the black-box twin (#7) needs the optional torch extra
    from fridge_twin.blackbox.backend import BlackBoxBackend
    BACKENDS["blackbox"] = BlackBoxBackend
except ImportError:
    pass


def synthetic_episodes():
    """The synthetic episodes of tests/test_env.py, plus one with a fill the physics can drive."""
    fill = frame(n=90)
    fill["ctx__magnet_return_torr"] = 780.0
    fill["obs__fridge_1000_torr"] = fill["obs__fridge_100_torr"] = 2.5
    fill["obs__nose_lhe_pct"] = 30.0
    return {"base": episode(), "empty_nose": episode(frame(obs__nose_lhe_pct=0.0, obs__ann_plate_top_ohm=1100.0)),
            "full_nose": episode(frame(obs__nose_lhe_pct=100.0, obs__heat_ex_bottom_ohm=1450.0)),
            "fill": episode(fill)}


# --------------------------------------------------------------------------- contract (every backend)


@pytest.mark.parametrize("name", list(BACKENDS))
@pytest.mark.parametrize("ep_name", list(synthetic_episodes()))
def test_backend_contract_inside_fill_env(name, ep_name):
    ep = synthetic_episodes()[ep_name]
    backend = BACKENDS[name]()
    first = backend.reset(ep)
    assert set(OBS_CHANNELS) <= set(first) and all(isinstance(first[c], float) for c in OBS_CHANNELS)

    env = FillEnv(BACKENDS[name]())
    obs, _ = env.reset(options={"episode": ep, "setpoint_k": 1.8})
    assert obs["obs"].shape == (len(OBS_CHANNELS),)
    rng = np.random.default_rng(0)
    done = False
    while not done:
        a = act(rv=rng.uniform(0, 3), bv=rng.uniform(0, 3) * (rng.random() < 0.2), sep=int(rng.integers(0, 8)),
                gv=rng.uniform(0, 0.28))
        obs, reward, term, trunc, info = env.step(a)
        assert set(OBS_CHANNELS) <= set(env.obs)
        assert math.isfinite(info["lhe_drawn"]) and info["lhe_drawn"] >= 0.0
        assert math.isfinite(reward)
        done = term or trunc


@pytest.mark.parametrize("name", list(BACKENDS))
def test_backend_step_returns_every_channel_and_a_finite_draw(name):
    ep = synthetic_episodes()["fill"]
    b = BACKENDS[name]()
    b.reset(ep)
    for step in range(1, 30):
        out = b.step(StepInput(step=step, valves_end={"rv": 2.0, "bv": 0.0, "gvb": 0.238},
                               valves_mean={"rv": 2.0, "bv": 0.0, "gvb": 0.238}, separator_slm=20.0,
                               gv_mode="manual", gv_setpoint_torr=None, context=ep.context_at(step)))
        assert set(OBS_CHANNELS) <= set(out.obs)
        assert math.isfinite(out.lhe_drawn) and out.lhe_drawn >= 0.0


# --------------------------------------------------------------------------- grey-box rules


def test_channel_lists_cover_the_observations_once():
    lists = (PHYSICS_CHANNELS, PLACEHOLDER_CHANNELS, REPLAYED_CHANNELS)
    assert sorted(c for l in lists for c in l) == sorted(OBS_CHANNELS)


def test_placeholder_and_replayed_channels_return_the_recorded_minute():
    f = frame(n=10)
    f["obs__ivc_torr"] = np.arange(10.0)
    f["obs__magnet_return_slm"] = 1000.0 + np.arange(10.0)
    ep = episode(f)
    env = FillEnv(GreyBoxBackend())
    env.reset(options={"episode": ep, "setpoint_k": 1.8})
    for t in range(1, 5):
        env.step(act())
        assert env.obs["obs__ivc_torr"] == t and env.obs["obs__magnet_return_slm"] == 1000.0 + t


def test_valve_channels_are_the_commanded_minute_means():
    env = FillEnv(GreyBoxBackend())
    env.reset(options={"episode": episode(), "setpoint_k": 1.8})
    _, _, _, _, info = env.step(act(rv=3.0))
    assert env.obs["act__rv_pos_turns"] == pytest.approx(info["valves_mean"]["rv"])


def test_reset_column_from_the_nose_level_or_the_highest_wet_resistor():
    b = GreyBoxBackend()
    b.reset(episode(frame(obs__nose_lhe_pct=50.0)))
    assert b.v_col_l == pytest.approx(1.2, rel=1e-6)
    b.reset(episode(frame(obs__nose_lhe_pct=100.0, obs__ann_plate_top_ohm=1100.0, obs__heat_ex_bottom_ohm=1100.0)))
    assert b.v_col_l == pytest.approx(2.4, rel=1e-6)          # full, no resistor wet: the probe top
    b.reset(episode(frame(obs__nose_lhe_pct=100.0, obs__heat_ex_bottom_ohm=1450.0)))
    assert b.v_col_l == pytest.approx(column.MARK_VOLUME_L["heat_ex_bottom"], rel=1e-6)
    b.reset(episode(frame(obs__nose_lhe_pct=100.0, obs__heat_ex_bottom_ohm=1450.0, obs__heat_ex_top_ohm=1450.0)))
    assert b.v_col_l == pytest.approx(column.MARK_VOLUME_L["heat_ex_top"], rel=1e-6)
    b.reset(episode(frame(obs__nose_lhe_pct=100.0, obs__ann_plate_top_ohm=1240.0, obs__heat_ex_bottom_ohm=1190.0,
                          obs__heat_ex_top_ohm=1402.0)))
    assert b.v_col_l == pytest.approx(2.4, rel=1e-6)          # a lone wet Heat-Ex Top (E012's first minute) is no liquid
    assert b.state.m_sep == pytest.approx(GreyBoxParams().sep_max_kg)


def test_reset_returns_the_recorded_first_minute():
    ep = episode()
    assert GreyBoxBackend().reset(ep) == ep.obs_at(0)


def test_fridge_100_saturates_at_its_limit():
    f = frame(obs__fridge_1000_torr=600.0, obs__fridge_100_torr=125.234)
    env = FillEnv(GreyBoxBackend())
    env.reset(options={"episode": episode(f), "setpoint_k": 4.0})
    env.step(act(gv=0.0))
    assert env.obs["obs__fridge_1000_torr"] > 125.234
    assert env.obs["obs__fridge_100_torr"] == pytest.approx(125.234)


def test_backend_loads_a_params_file_when_present(tmp_path):
    path = tmp_path / "params.json"
    save_params(GreyBoxParams(q0_w=0.7), path)
    assert GreyBoxBackend(params_path=path).params.q0_w == 0.7
    assert GreyBoxBackend(params_path=tmp_path / "none.json").params == GreyBoxParams()


def test_operator_replay_of_the_synthetic_fill_raises_the_nose():
    ep = synthetic_episodes()["fill"]
    f = ep.frame
    f["act__rv_cmd_turns"] = np.where((np.arange(len(f)) >= 5) & (np.arange(len(f)) < 15), 2.0, 0.0)
    f["act__bv_cmd_turns"] = 0.0
    f["act__gvb_pos_turns"] = 0.238
    f["act__sep_setpoint_slm"] = 20.0
    env = FillEnv(GreyBoxBackend())
    env.reset(options={"episode": ep, "setpoint_k": 1.8})
    pol = ReplayPolicy(ep)
    noses = []
    for _ in range(20):
        env.step(pol(env.t + 1))
        noses.append(env.obs["obs__nose_lhe_pct"])
    assert noses[14] > noses[3] + 5.0


def test_one_step_is_fast_enough_for_rl():
    """Issue #37: one 1-min step < 2 ms (12 sub-steps of 5 s)."""
    ep = synthetic_episodes()["fill"]
    b = GreyBoxBackend()
    b.reset(ep)
    inp = [StepInput(step=s, valves_end={"rv": 1.0 + (s % 2), "bv": 0.0, "gvb": 0.238},
                     valves_mean={"rv": 1.5, "bv": 0.0, "gvb": 0.238}, separator_slm=20.0, gv_mode="manual",
                     gv_setpoint_torr=None, context=ep.context_at(s)) for s in range(1, len(ep))]
    for i in inp[:5]:
        b.step(i)                                              # warm-up
    times = []
    for i in inp:
        t0 = time.perf_counter()
        b.step(i)
        times.append(time.perf_counter() - t0)
    ms = 1000 * float(np.median(times))
    print(f"\ngrey-box step: median {ms:.3f} ms, max {1000 * max(times):.3f} ms over {len(times)} steps")
    assert ms < 2.0
