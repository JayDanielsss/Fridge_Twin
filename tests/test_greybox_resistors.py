"""Level resistors as thermometers, the baffle node and the nose probe (#38)."""

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fridge_twin.env import FillEnv, StepInput
from fridge_twin.greybox import baffle, column
from fridge_twin.greybox.backend import PHYSICS_CHANNELS, PLACEHOLDER_CHANNELS, GreyBoxBackend
from fridge_twin.greybox.resistors import (DEFAULT_MODEL, SENSORS, Thermometers, advance, dry_node_temperature,
                                           load_model, save_model)

from .test_env import act, episode, frame

REPO = Path(__file__).resolve().parents[1]
DATASET = REPO / "outputs" / "dataset"
M = DEFAULT_MODEL
NAMES = [s.name for s in SENSORS]
SLM = 0.1785e-3 / 60.0          # kg/s per slm


# --------------------------------------------------------------------------- curves


def test_six_sensors_on_the_column_marks():
    assert NAMES == ["ann_plate_top", "heat_ex_bottom", "heat_ex_top", "separator_bottom", "separator_top",
                     "baffle_top"]
    for s in SENSORS:
        assert s.mark_l == column.MARK_VOLUME_L[s.name]
        assert s.channel == f"obs__{s.name}_ohm"


def test_wet_curves_reproduce_adr_0006():
    """Heat-Ex Bottom wet ~1445 ohm at 1.3 K and ~1265 ohm at 4 K (ADR-0006); the wet reading falls as the bath
    warms, for every sensor."""
    hx = M.curves["heat_ex_bottom"]
    assert hx.r_ohm(1.3) == pytest.approx(1445.0, abs=20.0)
    assert hx.r_ohm(4.0) == pytest.approx(1265.0, abs=25.0)
    ts = np.linspace(1.0, 300.0, 400)
    for name in NAMES:
        r = [M.curves[name].r_ohm(t) for t in ts]
        assert all(b < a for a, b in zip(r, r[1:])), name


def test_anchored_at_1000_ohm_at_room_temperature_except_separator_bottom():
    for name in NAMES:
        r300 = M.curves[name].r_ohm(300.0)
        if name == "separator_bottom":
            assert 55.0 < r300 < 75.0                  # its own scale (ADR-0003 amendment: reads 64-70 ohm)
        else:
            assert r300 == pytest.approx(1000.0, abs=1e-6)


def test_curve_inverts():
    for name in NAMES:
        c = M.curves[name]
        for t in (1.2, 2.5, 4.1, 30.0, 200.0):
            assert c.t_k(c.r_ohm(t)) == pytest.approx(t, rel=1e-9)
        assert math.isnan(c.t_k(math.nan)) and math.isnan(c.t_k(0.0))


# --------------------------------------------------------------------------- thermometers


def _dry_target(name, t_bath=1.4, exh=10 * SLM, sep=20 * SLM, t_baf=200.0, t_wall=30.0):
    """A dry sensor's node; the wall node (#39) at `t_wall`, the exhaust leaving a wet column at the bath."""
    return dry_node_temperature(next(s for s in SENSORS if s.name == name), M, t_bath, exh, sep, t_baf, t_wall)


def test_submerged_sensor_reads_the_curve_at_bath_temperature():
    th = Thermometers(t_local={n: 50.0 for n in NAMES}, t_baf=200.0)
    v = column.MARK_VOLUME_L["heat_ex_bottom"] + 0.3                 # above Ann-Plate Top and Heat-Ex Bottom
    th, ohm = advance(th, [v] * 12, t_bath=1.6, exhaust_kg_s=10 * SLM, sep_kg_s=20 * SLM, dt=5.0, model=M)
    for name in ("ann_plate_top", "heat_ex_bottom"):
        assert th.t_local[name] == 1.6
        assert ohm[f"obs__{name}_ohm"] == pytest.approx(M.curves[name].r_ohm(1.6), rel=1e-12)
    assert th.t_local["heat_ex_top"] != 1.6                          # still dry


def test_a_sensor_uncovered_by_a_falling_column_relaxes_with_its_lag():
    name = "heat_ex_bottom"
    tau = M.curves[name].tau_s
    assert tau > 0
    th = Thermometers(t_local={n: 1.4 for n in NAMES}, t_baf=200.0)
    v_wet = column.MARK_VOLUME_L[name] + 0.1
    th, _ = advance(th, [v_wet] * 12, 1.4, 10 * SLM, 20 * SLM, 5.0, M, t_wall=30.0)
    assert th.t_local[name] == 1.4
    target = _dry_target(name)
    assert target > 1.4
    v_dry = column.MARK_VOLUME_L[name] - 0.1
    temps = []
    for _ in range(5):
        th, ohm = advance(th, [v_dry] * 12, 1.4, 10 * SLM, 20 * SLM, 5.0, M, t_wall=30.0)
        temps.append(th.t_local[name])
    expected = target + (1.4 - target) * math.exp(-60.0 / tau)
    assert temps[0] == pytest.approx(expected, rel=1e-9)
    assert all(1.4 < a < b < target for a, b in zip(temps, temps[1:]))     # warms monotonically toward the node
    assert ohm[f"obs__{name}_ohm"] < M.curves[name].r_ohm(1.4)              # and reads lower than wet


def test_more_nose_exhaust_cools_a_dry_sensor():
    for name in ("ann_plate_top", "heat_ex_top", "separator_top"):
        assert _dry_target(name, exh=100 * SLM) < _dry_target(name, exh=5 * SLM)


def test_dry_wall_sensor_mixes_the_wall_node_with_the_exhaust():
    """#39 replaced #38's placeholder (bath + offset): the wall node T_wall mixed with the nose exhaust."""
    assert _dry_target("heat_ex_bottom", exh=0.0, t_wall=30.0) == pytest.approx(30.0)      # no exhaust: the wall
    assert 1.4 < _dry_target("heat_ex_bottom", t_wall=30.0) < 30.0
    assert _dry_target("heat_ex_bottom", exh=1e6 * SLM, t_wall=30.0) == pytest.approx(1.4, abs=0.01)
    assert _dry_target("heat_ex_bottom", t_wall=1.4) == pytest.approx(1.4)                  # a wall in the bath


def test_baffle_top_follows_the_baffle_node():
    th = Thermometers(t_local={n: 50.0 for n in NAMES}, t_baf=120.0)
    th, ohm = advance(th, [1.0] * 12, 1.4, 10 * SLM, 20 * SLM, 5.0, M)
    assert th.t_local["baffle_top"] == th.t_baf
    lo, hi = sorted((M.curves["baffle_top"].r_ohm(120.0), M.curves["baffle_top"].r_ohm(th.t_baf)))
    assert lo <= ohm["obs__baffle_top_ohm"] <= hi                    # the minute mean of the moving node


# --------------------------------------------------------------------------- separator node (Top and Bottom)


def test_separator_sensors_share_one_node_with_their_own_curves():
    th = Thermometers(t_local={n: 50.0 for n in NAMES}, t_baf=200.0, t_sep=40.0)
    th, ohm = advance(th, [1.0] * 12, 1.4, 30 * SLM, 20 * SLM, 5.0, M)
    assert th.t_local["separator_top"] == th.t_local["separator_bottom"] == th.t_sep
    for name in ("separator_top", "separator_bottom"):
        lo, hi = sorted((M.curves[name].r_ohm(40.0), M.curves[name].r_ohm(th.t_sep)))
        assert lo <= ohm[f"obs__{name}_ohm"] <= hi                     # each through its own curve
    target = _dry_target("separator_top", exh=30 * SLM, sep=20 * SLM)
    assert target == _dry_target("separator_bottom", exh=30 * SLM, sep=20 * SLM)
    assert th.t_sep == pytest.approx(target + (40.0 - target) * math.exp(-60.0 / M.separator.tau_s), rel=1e-9)


def test_overfilled_liquid_reads_the_bath_at_a_covered_separator_sensor():
    """Jay: the fridge was sometimes overfilled past the separator, so the separator sensors keep a wet path."""
    th = Thermometers(t_local={n: 50.0 for n in NAMES}, t_baf=200.0, t_sep=50.0)
    between = 0.5 * (column.MARK_VOLUME_L["separator_bottom"] + column.MARK_VOLUME_L["separator_top"])
    th, ohm = advance(th, [between] * 12, 1.6, 10 * SLM, 20 * SLM, 5.0, M)
    assert th.t_local["separator_bottom"] == 1.6 and th.t_local["separator_top"] == th.t_sep > 1.6
    assert ohm["obs__separator_bottom_ohm"] == pytest.approx(M.curves["separator_bottom"].r_ohm(1.6), rel=1e-12)
    above = column.MARK_VOLUME_L["separator_top"] + 0.1
    th, _ = advance(th, [above] * 12, 1.6, 10 * SLM, 20 * SLM, 5.0, M)
    assert th.t_local["separator_top"] == th.t_local["separator_bottom"] == th.t_sep == 1.6
    th, _ = advance(th, [between - 2.0] * 12, 1.6, 10 * SLM, 20 * SLM, 5.0, M)      # uncovered: both relax together
    assert 1.6 < th.t_local["separator_top"] == th.t_local["separator_bottom"]


def test_the_separator_gas_and_the_exhaust_cool_the_separator_node_as_fitted():
    n = M.separator
    assert n.w_exhaust > 0.0 and n.w_sep >= 0.0
    assert _dry_target("separator_top", exh=100 * SLM) < _dry_target("separator_top", exh=5 * SLM)
    assert _dry_target("separator_top", sep=40 * SLM) <= _dry_target("separator_top", sep=10 * SLM)


# --------------------------------------------------------------------------- baffle node


def test_raising_the_separator_set_point_lowers_the_baffle_temperature():
    node = M.baffle
    temps = {}
    for slm in (10.0, 20.0, 40.0):
        t = 250.0
        for _ in range(600):                                           # 50 min of 5 s sub-steps
            t = baffle.step(t, sep_kg_s=slm * SLM, exhaust_kg_s=10 * SLM, t_exhaust_k=1.4, dt=5.0, node=node)
        temps[slm] = t
    assert temps[40.0] < temps[20.0] < temps[10.0] < node.t_top_k


def test_baffle_with_no_gas_warms_to_the_flange():
    node = M.baffle
    assert baffle.equilibrium(0.0, 0.0, 1.4, node) == pytest.approx(node.t_top_k)
    t = baffle.step(100.0, 0.0, 0.0, 1.4, 1e9, node)
    assert t == pytest.approx(node.t_top_k)


def test_baffle_prior_conduction_is_the_papers_tenth_of_a_watt_at_30_k():
    prior = baffle.BaffleNode()
    assert prior.g_w_per_k * (prior.t_top_k - 30.0) == pytest.approx(0.1)


def test_raising_the_separator_set_point_raises_baffle_top_in_the_backend():
    f = frame(n=60)
    f["ctx__magnet_return_torr"] = 780.0
    f["obs__fridge_1000_torr"] = f["obs__fridge_100_torr"] = 2.5
    f["obs__nose_lhe_pct"] = 100.0
    f["obs__baffle_top_ohm"] = 1007.0
    ep = episode(f)
    end = {}
    for slm in (10.0, 40.0):
        b = GreyBoxBackend()
        b.reset(ep)
        for step in range(1, 40):
            out = b.step(StepInput(step=step, valves_end={"rv": 0.0, "bv": 0.0, "gvb": 0.238},
                                   valves_mean={"rv": 0.0, "bv": 0.0, "gvb": 0.238}, separator_slm=slm,
                                   gv_mode="manual", gv_setpoint_torr=None, context=ep.context_at(step)))
        end[slm] = (out.obs["obs__baffle_top_ohm"], out.extras["t_baf_k"])
    assert end[40.0][0] > end[10.0][0] and end[40.0][1] < end[10.0][1]


# --------------------------------------------------------------------------- backend


def test_resistors_are_physics_channels_now():
    for s in SENSORS:
        assert s.channel in PHYSICS_CHANNELS and s.channel not in PLACEHOLDER_CHANNELS


def test_reset_sets_dry_sensors_from_their_readings_and_wet_ones_to_the_bath():
    f = frame(obs__nose_lhe_pct=100.0, obs__heat_ex_bottom_ohm=1440.0, obs__heat_ex_top_ohm=1150.0,
              obs__separator_top_ohm=1050.0, obs__separator_bottom_ohm=66.0, obs__baffle_top_ohm=1007.0,
              obs__fridge_1000_torr=1.0, obs__fridge_100_torr=1.0)
    b = GreyBoxBackend(resistors=M)
    b.reset(episode(f))
    th, t_bath = b.thermometers, b.state.t_bath
    assert th.t_local["heat_ex_bottom"] == t_bath and th.t_local["ann_plate_top"] == t_bath
    assert th.t_local["heat_ex_top"] == pytest.approx(M.curves["heat_ex_top"].t_k(1150.0))
    assert th.t_local["separator_top"] == pytest.approx(M.curves["separator_top"].t_k(1050.0))
    assert th.t_local["separator_bottom"] == th.t_sep == th.t_local["separator_top"]      # one node, from Top
    assert th.t_baf == pytest.approx(M.curves["baffle_top"].t_k(1007.0))


def test_reset_with_missing_or_zero_readings_is_finite():
    b = GreyBoxBackend()
    b.reset(episode())                                     # BASE: separator and baffle ohm are 0.0
    assert all(math.isfinite(v) and v > 0 for v in b.thermometers.t_local.values())
    assert math.isfinite(b.thermometers.t_baf)


def test_nose_probe_is_clipped_and_flagged_saturated():
    f = frame(n=30, obs__nose_lhe_pct=100.0, obs__heat_ex_bottom_ohm=1450.0)
    f["ctx__magnet_return_torr"] = 780.0
    f["obs__fridge_1000_torr"] = f["obs__fridge_100_torr"] = 2.5
    b = GreyBoxBackend()
    ep = episode(f)
    b.reset(ep)
    out = b.step(StepInput(step=1, valves_end={"rv": 0.0, "bv": 0.0, "gvb": 0.238},
                           valves_mean={"rv": 0.0, "bv": 0.0, "gvb": 0.238}, separator_slm=10.0, gv_mode="manual",
                           gv_setpoint_torr=None, context=ep.context_at(1)))
    assert out.obs["obs__nose_lhe_pct"] == 100.0
    assert out.extras["sat_nose_lhe_pct_high"] == 1.0 and out.extras["sat_nose_lhe_pct_low"] == 0.0


def test_model_csv_round_trip_and_fallback(tmp_path):
    path = tmp_path / "resistor_curves.csv"
    save_model(M, path)
    m2 = load_model(path)
    for name in NAMES:
        assert m2.curves[name] == M.curves[name]
    assert m2.baffle == M.baffle
    assert m2.separator == M.separator
    assert load_model(tmp_path / "none.csv") == DEFAULT_MODEL
    assert GreyBoxBackend(resistors_path=path).resistors == m2


def test_greybox_env_runs_with_modelled_resistors():
    env = FillEnv(GreyBoxBackend())
    env.reset(options={"episode": episode(), "setpoint_k": 1.8})
    for _ in range(10):
        env.step(act(rv=2.0))
        for s in SENSORS:
            assert math.isfinite(env.obs[s.channel]) and env.obs[s.channel] > 0


# --------------------------------------------------------------------------- real data (train only)


@pytest.mark.skipif(not (DATASET / "train.parquet").exists(), reason="outputs/dataset not built")
def test_fit_on_train_matches_the_built_in_curves(tmp_path):
    from fridge_twin.greybox.__main__ import main
    assert main(["resistors", "--dataset", str(DATASET), "--out", str(tmp_path)]) == 0
    table = pd.read_csv(tmp_path / "resistor_curves.csv")
    assert set(table["sensor"]) == set(NAMES)
    assert {"a", "b", "wet_minutes", "wet_rms_ohm", "dry_rms_ohm", "g_w_per_k", "tau_s"} <= set(table)
    fitted = load_model(tmp_path / "resistor_curves.csv")
    for name in NAMES:
        for t in (1.3, 2.0, 4.0, 20.0):
            assert fitted.curves[name].r_ohm(t) == pytest.approx(M.curves[name].r_ohm(t), rel=2e-3), (name, t)
    hx = table.set_index("sensor").loc["heat_ex_bottom"]
    assert hx.wet_minutes > 1000 and hx.wet_rms_ohm < 25.0
    n, f = M.separator, fitted.separator
    assert f.g_w_per_k == pytest.approx(n.g_w_per_k, rel=2e-3) and f.tau_s == n.tau_s
    assert f.w_sep == pytest.approx(n.w_sep, abs=2e-3) and f.w_exhaust == n.w_exhaust
    sep = table.set_index("sensor").loc[["separator_top", "separator_bottom"]]
    assert (sep.dry_rms_ohm < [36.0, 1.0]).all()           # no worse than the two separate nodes (33.3, 0.90)
