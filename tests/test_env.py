"""The fill-twin environment (#5) on synthetic episodes: valves, interlocks, fills and fail states, bookkeeping."""

import math

import numpy as np
import pandas as pd
import pytest

from fridge_twin.env import (Disturbance, DisturbanceSchedule, EnvConfig, Episode, FillEnv, OBS_CHANNELS,
                             ReplayBackend, ReplayPolicy, StepOutput)
from fridge_twin.env.config import FailConfig, InterlockConfig, SEPARATOR_SETPOINTS_SLM
from fridge_twin.env.episodes import CTX_FEATURES, NON_CAUSAL
from fridge_twin.env.events import FillMonitor, apply_interlocks
from fridge_twin.env.pid import GVBypassPID
from fridge_twin.env.config import PIDConfig
from fridge_twin.env.valves import move

CENTRAL = "America/Chicago"
SEP20 = SEPARATOR_SETPOINTS_SLM.index(20.0)
SEP0 = SEPARATOR_SETPOINTS_SLM.index(0.0)

BASE = {c: 0.0 for c in OBS_CHANNELS}
BASE.update({"obs__nose_lhe_pct": 50.0, "obs__ann_plate_top_ohm": 1450.0, "obs__heat_ex_bottom_ohm": 1150.0,
             "obs__heat_ex_top_ohm": 1100.0, "obs__fridge_1000_torr": 30.0, "obs__fridge_100_torr": 30.0})


def frame(n=120, top_cup="NH3", **cols) -> pd.DataFrame:
    idx = pd.date_range(pd.Timestamp("2024-06-17 00:00").tz_localize(CENTRAL), periods=n, freq="1min", name="t")
    f = pd.DataFrame({c: np.full(n, v) for c, v in BASE.items()}, index=idx)
    f["ctx__magnet_lhe_l"] = 60.0
    f["ctx__magnet_return_torr"] = 10.0
    f["ctx__magret_pct"] = 0.0
    f["ctx__pump_state"] = "backing"
    f["ctx__gate_valve_open"] = False
    f["ctx__magnet_fill"] = False
    f["ctx__top_cup"] = top_cup
    for k, v in cols.items():
        f[k] = v
    return f


def episode(f=None, top_cup="NH3") -> Episode:
    return Episode("T001", frame() if f is None else f, top_cup=top_cup)


class Scripted:
    """A twin stand-in: observations come from `script(step, valves_end, separator_slm) -> dict` over BASE."""
    name = "scripted"

    def __init__(self, script=lambda step, v, sep: {}, draw=0.0, first=None):
        self.script, self.draw, self.first = script, draw, first or {}
        self.inputs = []

    def reset(self, episode):
        return {**BASE, **self.first}

    def step(self, inp):
        self.inputs.append(inp)
        o = {**BASE, **self.script(inp.step, inp.valves_end, inp.separator_slm)}
        o["act__rv_pos_turns"], o["act__bv_pos_turns"] = inp.valves_mean["rv"], inp.valves_mean["bv"]
        return StepOutput(obs=o, lhe_drawn=self.draw)


def act(rv=0.0, bv=0.0, sep=SEP20, gv_mode=1, gv=0.0):
    return {"run_valve": np.array([rv], np.float32), "bypass_valve": np.array([bv], np.float32), "separator": sep,
            "gv_mode": gv_mode, "gv_value": np.array([gv], np.float32)}


def make_env(backend, ep=None, **cfg):
    env = FillEnv(backend, config=EnvConfig(**cfg))
    obs, info = env.reset(options={"episode": ep or episode(), "setpoint_k": 1.8})
    return env, obs, info


# --------------------------------------------------------------------------- valves

def test_valve_reaches_any_target_within_a_minute_at_the_measured_speed():
    m = move(0.0, 3.0, 0.08, 60.0)
    assert m.end == pytest.approx(3.0)
    assert m.mean == pytest.approx(3.0 - 3.0 * 37.5 / 120.0)       # ramp 37.5 s, then held


def test_valve_speed_limits_a_short_step_and_clips_to_range():
    m = move(0.0, 3.0, 0.08, 10.0)
    assert m.end == pytest.approx(0.8) and m.mean == pytest.approx(0.4)
    assert move(1.0, 5.0, 0.08, 60.0).end == pytest.approx(3.0)
    assert move(0.1, -1.0, 0.08, 60.0, lo=0.0, hi=0.239).end == pytest.approx(0.0)


def test_env_moves_valves_at_configured_speed():
    be = Scripted()
    env, _, _ = make_env(be, rv_speed=0.01)                         # 0.6 turns per minute
    env.step(act(rv=3.0))
    assert be.inputs[-1].valves_end["rv"] == pytest.approx(0.6)
    env.step(act(rv=3.0))
    assert be.inputs[-1].valves_end["rv"] == pytest.approx(1.2)


# --------------------------------------------------------------------------- interlocks

def test_heatex_top_interlock_caps_the_bypass_only_when_enabled():
    wet = {"obs__heat_ex_top_ohm": 1420.0}
    on, off = InterlockConfig(heatex_top_enabled=True), InterlockConfig(heatex_top_enabled=False)
    assert apply_interlocks(3.0, 3.0, wet, 0, on) == (3.0, 0.5, ["heatex_top"])
    assert apply_interlocks(3.0, 3.0, wet, 0, off) == (3.0, 3.0, [])
    assert apply_interlocks(3.0, 3.0, {"obs__heat_ex_top_ohm": 1100.0}, 0, on) == (3.0, 3.0, [])


def test_fill_timer_closes_both_valves_only_when_enabled():
    on = InterlockConfig(heatex_top_enabled=False, fill_timer_enabled=True, fill_timer_limit_min=10)
    off = InterlockConfig(heatex_top_enabled=False, fill_timer_enabled=False)
    assert apply_interlocks(3.0, 2.0, BASE, 10, on) == (0.0, 0.0, ["fill_timer"])
    assert apply_interlocks(3.0, 2.0, BASE, 9, on) == (3.0, 2.0, [])
    assert apply_interlocks(3.0, 2.0, BASE, 60, off) == (3.0, 2.0, [])


def test_env_interlock_trip_is_reported_and_not_a_fail_state():
    # cold fill: Heat-Ex Top goes wet at step 3, the agent keeps asking for 3 turns of bypass
    be = Scripted(lambda s, v, sep: {"obs__nose_lhe_pct": 0.0 if s < 2 else 100.0,
                                     "obs__heat_ex_top_ohm": 1420.0 if s >= 3 else 1100.0},
                  first={"obs__nose_lhe_pct": 0.0, "obs__ann_plate_top_ohm": 1100.0})
    env, _, _ = make_env(be)
    for _ in range(3):
        env.step(act(bv=3.0))
    _, _, term, _, info = env.step(act(bv=3.0))
    assert info["interlock_tripped"] == ["heatex_top"] and "heatex_top" in info["fault_labels"]["interlocks"]
    assert be.inputs[-1].valves_end["bv"] == pytest.approx(0.5)
    assert not term and "overfill" not in info["fault_labels"]["fail_states"]


# --------------------------------------------------------------------------- overfill

def _cold_fill_then_hold_open(minutes_open_after_wet, heatex_on=False):
    be = Scripted(lambda s, v, sep: {"obs__nose_lhe_pct": 0.0 if s < 3 else 100.0,
                                     "obs__heat_ex_top_ohm": 1420.0 if s >= 5 else 1100.0},
                  first={"obs__nose_lhe_pct": 0.0, "obs__ann_plate_top_ohm": 1100.0})
    env, _, _ = make_env(be, interlocks=InterlockConfig(heatex_top_enabled=heatex_on))
    infos, terms = [], []
    for _ in range(4 + minutes_open_after_wet):
        _, _, term, _, info = env.step(act(rv=3.0))
        infos.append(info)
        terms.append(term)
        if term:
            break
    return infos, terms


def test_cold_fill_reaching_heatex_top_is_not_an_overfill():
    infos, terms = _cold_fill_then_hold_open(15)                # wet at step 5, open 15 min counting that minute
    assert infos[0]["events"].fill_type == "cold_fill"
    assert not any(terms)


def test_cold_fill_left_open_past_the_limit_is_an_overfill():
    infos, terms = _cold_fill_then_hold_open(16)
    assert terms[-1] and "overfill" in infos[-1]["fault_labels"]["fail_states"]


def test_top_up_reaching_heatex_top_is_an_overfill_and_ends_the_episode():
    be = Scripted(lambda s, v, sep: {"obs__nose_lhe_pct": 100.0, "obs__heat_ex_top_ohm": 1420.0 if s >= 4 else 1100.0})
    env, _, _ = make_env(be)
    for s in range(1, 4):
        _, _, term, _, info = env.step(act(rv=3.0))
        assert not term and info["events"].fill_type == "top_up"
    _, r, term, trunc, info = env.step(act(rv=3.0))
    assert term and not trunc and "overfill" in info["fault_labels"]["fail_states"]
    assert info["reward_parts"]["fail"] <= -EnvConfig().reward.overfill


def test_top_up_overfill_seen_within_the_settle_window_after_closing():
    be = Scripted(lambda s, v, sep: {"obs__heat_ex_top_ohm": 1420.0 if s >= 5 else 1100.0})
    env, _, _ = make_env(be)
    env.step(act(rv=3.0))
    env.step(act(rv=3.0))
    env.step(act(rv=0.0))
    env.step(act(rv=0.0))
    _, _, term, _, info = env.step(act(rv=0.0))
    assert term and "overfill" in info["fault_labels"]["fail_states"]


def test_fill_turns_cold_when_the_nose_drops_dry_just_after_opening():
    m = FillMonitor(FailConfig())
    o = {**BASE, "obs__nose_lhe_pct": 8.0}
    m.reset(o)
    ev = m.update(3.0, 0.0, 20.0, o, "NH3", o)
    assert ev.fill_type == "top_up"
    ev = m.update(3.0, 0.0, 20.0, {**o, "obs__nose_lhe_pct": 2.0}, "NH3", o)
    assert ev.fill_type == "cold_fill"


# --------------------------------------------------------------------------- nose dry, boil-off cooling

def test_entering_nose_dry_is_penalised_but_being_in_boiloff_cooling_is_not():
    be = Scripted(lambda s, v, sep: {"obs__nose_lhe_pct": 0.0 if s >= 2 else 20.0})
    env, _, _ = make_env(be)
    r = EnvConfig().reward
    _, _, _, _, i1 = env.step(act())
    assert i1["reward_parts"]["fail"] == 0.0
    _, _, _, _, i2 = env.step(act())                             # nose goes dry, no boil-off cooling
    assert i2["events"].nose_dry_entered
    assert i2["reward_parts"]["fail"] == pytest.approx(-(r.nose_dry_entry + r.nose_dry_per_step))
    _, _, _, _, i3 = env.step(act())                             # still dry, doing nothing
    assert i3["reward_parts"]["fail"] == pytest.approx(-r.nose_dry_per_step)
    _, _, term, _, i4 = env.step(act(rv=1.5, sep=SEP0))           # boil-off cooling: separator 0, valve wide
    assert i4["events"].boiloff_cooling and not i4["events"].fill_open
    assert "boiloff_cooling" in i4["fault_labels"]["fail_states"]
    assert i4["reward_parts"]["fail"] == 0.0 and i4["reward_parts"]["temp"] == 0.0 and not term


# --------------------------------------------------------------------------- fill stall

def test_fill_stall_flagged_once_when_ann_plate_top_never_goes_wet():
    be = Scripted(lambda s, v, sep: {"obs__ann_plate_top_ohm": 1100.0}, first={"obs__ann_plate_top_ohm": 1100.0})
    env, _, _ = make_env(be, ep=episode(frame(n=80)))
    stalls = []
    for _ in range(60):
        _, _, term, _, info = env.step(act(rv=1.0))
        stalls.append(info["events"].fill_stall)
        assert not term
    assert sum(stalls) == 1 and stalls.index(True) == FailConfig().stall_min - 1


def test_no_fill_stall_when_liquid_arrives():
    be = Scripted(lambda s, v, sep: {"obs__ann_plate_top_ohm": 1450.0 if s >= 20 else 1100.0})
    env, _, _ = make_env(be, ep=episode(frame(n=80)))
    assert not any(env.step(act(rv=1.0))[4]["events"].fill_stall for _ in range(60))


# --------------------------------------------------------------------------- target warm

def _warm_run(top_cup, start_warm=False, nose_when_warm=0.0):
    warm = {"obs__nose_lhe_pct": nose_when_warm, "obs__ann_plate_top_ohm": 1019.0}
    be = Scripted(lambda s, v, sep: warm if (s >= 3 or start_warm) else {}, first=warm if start_warm else {})
    env, _, _ = make_env(be, ep=episode(frame(top_cup=top_cup), top_cup=top_cup))
    return [env.step(act())[2] for _ in range(4)]


def test_target_warm_ends_the_episode_with_nh3_loaded():
    assert _warm_run("NH3")[:3] == [False, False, True]


def test_target_warm_needs_nh3_a_dry_nose_and_a_cold_start():
    assert not any(_warm_run("empty"))                          # calibration insert, nothing to warm
    assert not any(_warm_run("NH3", nose_when_warm=30.0))        # an anneal: Ann-Plate Top warm, liquid in the nose
    assert not any(_warm_run("NH3", start_warm=True))            # the episode starts warm (e.g. after an insert change)


# --------------------------------------------------------------------------- bookkeeping, context, labels

def test_magnet_bookkeeping_is_recorded_minus_agent_draw_plus_operator_draw():
    f = frame(n=10)
    f["ctx__magnet_lhe_l"] = np.linspace(60.0, 55.5, 10)
    f["lbl__fill_id"] = [None, None, "F1", "F1", "F1", None, None, None, None, None]
    f["lbl__fill_lhe_drawn_l"] = [np.nan, np.nan, 3.0, 3.0, 3.0] + [np.nan] * 5
    env, _, _ = make_env(Scripted(draw=0.5), ep=episode(f))
    for t in range(1, 7):
        obs, _, _, _, info = env.step(act())
    agent, operator = 0.5 * 6, 3.0
    assert info["agent_cum_draw_l"] == pytest.approx(agent) and info["operator_cum_draw_l"] == pytest.approx(operator)
    assert info["magnet_level_bookkept"] == pytest.approx(f["ctx__magnet_lhe_l"].iat[6] - (agent - operator))
    assert obs["ctx"][CTX_FEATURES.index("magnet_lhe_l_bookkept")] == pytest.approx(info["magnet_level_bookkept"])


def test_operator_draw_unknown_fills_count_zero_and_are_listed():
    f = frame(n=6)
    f["lbl__fill_id"] = [None, "F9", "F9", None, None, None]
    f["lbl__fill_lhe_drawn_l"] = np.nan
    draw, unknown = episode(f).operator_draw_per_minute()
    assert unknown == ["F9"] and draw.sum() == 0.0


def test_fault_labels_list_fail_states_disturbances_and_trips():
    f = frame(n=10)
    f["ctx__magnet_fill"] = [False, False, True, True, False, False, False, False, False, False]
    env, _, _ = make_env(Scripted(), ep=episode(f))
    labels = [env.step(act())[4]["fault_labels"] for _ in range(4)]
    assert [l["disturbances"] for l in labels] == [[], ["magnet_fill"], ["magnet_fill"], []]
    assert all(set(l) == {"fail_states", "disturbances", "interlocks"} for l in labels)


def test_disturbance_injection_is_phase_two():
    with pytest.raises(NotImplementedError):
        DisturbanceSchedule().inject(Disturbance("quench", 1, 2))
    with pytest.raises(ValueError):
        Disturbance("meteor", 0, 1)


def test_non_causal_setpoint_columns_are_never_observed():
    f = frame(n=5, ctx__temp_setpoint_k=9.9, ctx__temp_setpoint_conf="high", act__gvb_p_setpoint_torr=999.0)
    env, obs, _ = make_env(Scripted(), ep=episode(f))
    assert not set(NON_CAUSAL) & set(OBS_CHANNELS)
    assert 999.0 not in obs["obs"] and 9.9 not in obs["ctx"]
    assert env.observation_space.contains({k: np.nan_to_num(v) for k, v in obs.items()})


def test_reset_setpoint_defaults_to_the_episode_inferred_one():
    f = frame(n=5, ctx__temp_setpoint_k=[1.9, 1.9, 2.1, 5.0, 1.9], ctx__temp_setpoint_conf=["high"] * 3 + ["low", "medium"])
    env = FillEnv(Scripted())
    obs, _ = env.reset(options={"episode": episode(f)})
    assert obs["setpoint_k"][0] == pytest.approx(1.9)


# --------------------------------------------------------------------------- GV-bypass PID

def test_pid_opens_the_valve_when_pressure_is_above_its_set_point_and_clamps():
    pid = GVBypassPID(PIDConfig(kp_turns_per_torr=0.01, ki_turns_per_torr_min=0.01), 0.0, 0.239)
    pid.reset(0.1)
    u = [pid.update(40.0, 30.0, 1.0) for _ in range(3)]
    assert u[0] > 0.1 and u[1] > u[0]
    assert [pid.update(40.0, 30.0, 1.0) for _ in range(50)][-1] == pytest.approx(0.239)
    assert [pid.update(10.0, 30.0, 1.0) for _ in range(80)][-1] == pytest.approx(0.0)
    assert pid.update(math.nan, 30.0, 1.0) == pytest.approx(0.0)


def test_env_pid_mode_moves_the_gv_bypass_within_its_limits():
    be = Scripted(lambda s, v, sep: {"obs__fridge_100_torr": 40.0, "obs__fridge_1000_torr": 40.0})
    env, _, _ = make_env(be, pid=PIDConfig(kp_turns_per_torr=0.0, ki_turns_per_torr_min=0.05))
    for _ in range(10):
        env.step(act(gv_mode=0, gv=20.0))
    assert be.inputs[-1].gv_mode == "pid" and be.inputs[-1].gv_setpoint_torr == pytest.approx(20.0)
    assert be.inputs[-1].valves_end["gvb"] == pytest.approx(EnvConfig().gvb_max_turns)


# --------------------------------------------------------------------------- replay

def test_replay_reproduces_the_recording_exactly_and_truncates_at_the_end():
    f = frame(n=30)
    rng = np.random.default_rng(0)
    for c in OBS_CHANNELS[3:]:
        f[c] = rng.normal(1000, 5, len(f))
    f["act__rv_cmd_turns"] = f["act__bv_cmd_turns"] = 0.0
    f.loc[f.index[5], "obs__ivc_torr"] = np.nan                  # a gap stays a gap
    ep = episode(f)
    env = FillEnv(ReplayBackend())
    obs, _ = env.reset(options={"episode": ep, "setpoint_k": 1.8})
    pol, got, trunc = ReplayPolicy(ep), [obs["obs"]], False
    while not trunc:
        obs, _, term, trunc, _ = env.step(pol(env.t + 1))
        assert not term
        got.append(obs["obs"])
    np.testing.assert_array_equal(np.vstack(got), f[list(OBS_CHANNELS)].to_numpy(np.float32))
    with pytest.raises(RuntimeError):
        env.step(pol(1))


def test_config_from_constants_reads_the_issue_4_contract(tmp_path):
    from fridge_twin.actuators.constants import Constant, write_constants
    rows = [Constant("rv_speed_open", 0.0798, "turns/s", 93, 0.0, "m", "measured"),
            Constant("bv_speed_open", 0.0799, "turns/s", 26, 0.0, "m", "measured"),
            Constant("gvb_speed_max", 0.0798, "turns/s", 93, float("nan"), "m", "assumed"),
            Constant("gvb_min_turns", 0.0, "turns", 27, float("nan"), "m", "measured"),
            Constant("gvb_max_turns", 0.239, "turns", 27, float("nan"), "m", "measured"),
            Constant("interlock_heatex_top_default", "on", "", 6, float("nan"), "m", "default"),
            Constant("interlock_fill_timer_default", "off", "", 58, float("nan"), "m", "default"),
            Constant("interlock_fill_timer_limit_min", None, "min", 0, float("nan"), "m", "not_enough_data"),
            Constant("interlock_trip_position_turns", 0.5, "turns", 0, float("nan"), "m", "procedure_fallback")]
    write_constants(rows, tmp_path / "constants.csv")
    cfg = EnvConfig.from_constants(tmp_path / "constants.csv")
    assert cfg.rv_speed == pytest.approx(0.0798) and cfg.gvb_max_turns == pytest.approx(0.239)
    assert cfg.interlocks.heatex_top_enabled and not cfg.interlocks.fill_timer_enabled
    assert cfg.interlocks.fill_timer_limit_min == 10.0


def test_cli_writes_trace_and_summary(tmp_path):
    from fridge_twin.env.__main__ import main
    f = frame(n=20)
    f["act__rv_cmd_turns"] = f["act__bv_cmd_turns"] = 0.0
    f["lbl__episode_id"], f["lbl__split"] = "E900", "train"
    f.to_parquet(tmp_path / "train.parquet")
    for policy in ("replay", "random"):
        assert main(["--episode", "E900", "--policy", policy, "--dataset", str(tmp_path), "--out", str(tmp_path / "out"),
                     "--constants", str(tmp_path / "none.csv")]) == 0
        trace = pd.read_parquet(tmp_path / "out" / f"E900_{policy}.parquet")
        assert len(trace) >= 2 and {"reward", "lhe_drawn_l", "fail_states", *OBS_CHANNELS} <= set(trace)
        assert (tmp_path / "out" / f"E900_{policy}.md").read_text().startswith("# E900")
