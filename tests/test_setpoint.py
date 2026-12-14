import numpy as np
import pandas as pd
import pytest

from fridge_twin.dataset.setpoint import SetpointParams, infer

RNG = np.random.default_rng(0)


def _idx(n, start="2024-06-16 00:00"):
    return pd.date_range(pd.Timestamp(start, tz="America/Chicago"), periods=n, freq="1min")


def _pid(n, level, noise):
    gvb = 0.017 + 0.002 * np.sin(np.arange(n) / 3.0)
    p = level + noise * RNG.standard_normal(n)
    return p, gvb


def _run(p, gvb, suspended=None):
    idx = _idx(len(p))
    p = pd.Series(p, idx)
    p100 = p.clip(upper=125.23)
    sus = pd.Series(False, idx) if suspended is None else pd.Series(suspended, idx)
    return infer(p, p100, pd.Series(gvb, idx), sus)


def test_pid_steps():
    p1, g1 = _pid(360, 600, 20)
    p2, g2 = _pid(180, 30, 0.5)
    per, seg = _run(np.r_[p1, p2], np.r_[g1, g2])
    pid = seg[seg["mode"] == "pid"]
    assert list(pid.p_setpoint_torr) == [600, 30]
    assert list(pid.confidence) == ["high", "high"]
    assert per.ctx__temp_setpoint_k.iloc[100] == pytest.approx(3.980, abs=0.01)
    assert per.ctx__temp_setpoint_k.iloc[-30] == pytest.approx(2.09, abs=0.01)
    assert (per.act__gvb_mode.iloc[10:350] == "pid").all()


def test_frozen_gvb_is_manual():
    n = 120
    per, seg = _run(1.6 + 0.005 * RNG.standard_normal(n), np.full(n, 0.058))
    assert (per.act__gvb_mode == "manual").all()
    assert (per.ctx__temp_setpoint_conf == "low").all()
    assert per.ctx__temp_setpoint_k.iloc[60] == pytest.approx(1.350, abs=0.005)
    assert per.act__gvb_p_setpoint_torr.isna().all()


def test_fill_minutes_are_carried_and_suspended():
    p, g = _pid(360, 600, 20)
    sus = np.zeros(360, bool)
    sus[200:220] = True
    p[200:220] = 1200
    per, _ = _run(p, g, sus)
    w = per.iloc[200:220]
    assert w.ctx__temp_setpoint_suspended.all()
    assert (w.ctx__temp_setpoint_conf == "carried").all()
    assert w.ctx__temp_setpoint_k.round(3).nunique() == 1
    assert w.ctx__temp_setpoint_k.iloc[0] == pytest.approx(per.ctx__temp_setpoint_k.iloc[150])


def test_load_starting_in_gap():
    p, g = _pid(300, 600, 20)
    p[:40], g[:40] = np.nan, np.nan
    per, _ = _run(p, g)
    head = per.iloc[:40]
    assert (head.act__gvb_mode == "unknown").all()
    assert head.ctx__temp_setpoint_k.notna().all() and (head.ctx__temp_setpoint_conf == "carried").all()


def test_no_nan_setpoint_when_any_segment_exists():
    p1, g1 = _pid(200, 600, 20)
    p2 = np.full(100, np.nan)
    per, _ = _run(np.r_[p1, p2], np.r_[g1, p2])
    assert per.ctx__temp_setpoint_k.notna().all()


def test_fridge_t_uses_100_torr_gauge_below_100():
    p, g = _pid(120, 30, 0.2)
    per, _ = _run(p, g)
    assert per.der__fridge_t_k.iloc[50] == pytest.approx(2.09, abs=0.02)


def test_short_flip_is_absorbed():
    p, g = _pid(300, 600, 20)
    g[150:153] = g[149]   # 3-min frozen blip inside PID
    per, _ = _run(p, g)
    assert (per.act__gvb_mode.iloc[20:280] == "pid").all()


def test_plateaus_split_by_a_gap_merge():
    p1, g1 = _pid(180, 600, 20)
    gap = np.full(20, np.nan)
    p2, g2 = _pid(180, 600, 20)
    _, seg = _run(np.r_[p1, gap, p2], np.r_[g1, gap, g2])
    assert len(seg) == 1 and seg.n_minutes.iloc[0] == 360


def test_high_pressure_set_point_rounds_to_10_torr():
    p, g = _pid(240, 597, 1)
    _, seg = _run(p, g)
    assert seg.p_setpoint_torr.iloc[0] == 600


def test_pressure_and_temperature_setpoints_agree_when_carried():
    """PID 600 Torr -> manual 1.6 Torr -> ramp back under PID: the carried columns must not contradict."""
    from fridge_twin.dataset.vapour import its90_t
    p1, g1 = _pid(200, 600, 5)
    p2, g2 = np.full(120, 1.6), np.full(120, 0.058)
    p3 = np.linspace(1.6, 600, 25)
    g3 = 0.017 + 0.002 * np.sin(np.arange(25) / 3.0)
    p4, g4 = _pid(200, 600, 5)
    per, _ = _run(np.r_[p1, p2, p3, p4], np.r_[g1, g2, g3, g4])
    both = per.act__gvb_p_setpoint_torr.notna()
    assert both.any()
    k_from_p = its90_t(per.act__gvb_p_setpoint_torr[both].to_numpy())
    assert np.allclose(k_from_p, per.ctx__temp_setpoint_k[both].to_numpy(), atol=1e-6)


def test_regime_edges_do_not_downgrade_a_quiet_hold():
    p1, g1 = _pid(200, 600, 5)
    p2, g2 = np.full(100, 1.6), np.full(100, 0.058)
    _, seg = _run(np.r_[p1, p2], np.r_[g1, g2])
    pid = seg[seg["mode"] == "pid"]
    assert len(pid) == 1 and pid.confidence.iloc[0] == "high"


def test_a_ramp_is_not_a_set_point():
    n = 200
    per, seg = _run(np.linspace(12, 755, n), np.full(n, 0.0))
    assert (seg.confidence == "transition").all() and len(seg) >= 1
    assert (per.ctx__temp_setpoint_conf != "low").all()


def test_slow_drift_on_a_pumped_plateau_is_still_a_plateau():
    n = 720   # 0.39 -> 0.34 Torr over 12 h, GV bypass frozen (L06 Jun 5-6)
    per, seg = _run(np.linspace(0.39, 0.34, n), np.full(n, 0.058))
    assert (seg.confidence == "low").all()
    assert (per.ctx__temp_setpoint_conf == "low").mean() > 0.9


def test_hold_that_ends_in_a_pump_down_is_still_a_hold():
    """Jul 3 2024: PID at 600 Torr (ECL #6080) until operators pumped the fridge down at ~06:24."""
    p1, g1 = _pid(50, 600, 20)
    p2 = np.r_[np.linspace(600, 11, 5), np.linspace(11, 30, 12)]
    g2 = 0.017 + 0.002 * np.sin(np.arange(17) / 3.0)
    per, seg = _run(np.r_[p1, p2], np.r_[g1, g2])
    pid = seg[seg["mode"] == "pid"]
    assert len(pid) == 1 and pid.confidence.iloc[0] != "transition"
    assert pid.p_setpoint_torr.iloc[0] in (590, 600)
    assert per.act__gvb_p_setpoint_torr.iloc[5:45].isin([590, 600]).all()


def test_dry_nose_marks_setpoint_confidence_dry():
    from fridge_twin.dataset.setpoint import mark_dry
    idx = _idx(4)
    conf = pd.Series(["low", "high", "carried", "none"], idx)
    nose = pd.Series([0.5, 0.9, -3.0, 0.0], idx)
    assert list(mark_dry(conf, nose)) == ["dry", "dry", "dry", "none"]
    assert list(mark_dry(conf, pd.Series([50, np.nan, 2.0, 0], idx))) == ["low", "high", "carried", "none"]


def test_nose_fault_minutes_are_dry():
    from fridge_twin.dataset.setpoint import mark_dry
    idx = _idx(2)
    conf = pd.Series(["high", "high"], idx)
    out = mark_dry(conf, pd.Series([100.0, 100.0], idx), fault=pd.Series([True, False], idx))
    assert list(out) == ["dry", "high"]


def test_rounding_steps_come_from_the_params():
    from fridge_twin.dataset.setpoint import round_setpoint
    p = SetpointParams()
    assert [round_setpoint(x, p) for x in (604.0, 37.74, 2.04)] == [600.0, 37.5, 2.0]
    coarse = SetpointParams(round_steps=((50.0, 5.0), (0.0, 0.1)))
    assert [round_setpoint(x, coarse) for x in (604.0, 37.74)] == [605.0, 37.7]
    assert "round_steps" in p.as_dict()


def test_shift_floor_comes_from_the_params():
    from fridge_twin.dataset.setpoint import _tol
    p = SetpointParams()
    assert _tol(100.0, p) == pytest.approx(max(p.shift_rel * 100, p.shift_abs_torr))
    assert _tol(1.0, p) == pytest.approx(max(p.shift_rel * 1.0, p.shift_abs_low_torr))
    assert _tol(1.0, SetpointParams(shift_abs_low_torr=0.2)) == pytest.approx(0.2)


def test_setpoint_at_t_depends_on_pressure_after_t():
    """Why the set-point columns are NON_CAUSAL: changing only the future moves the value at an earlier minute."""
    from fridge_twin.dataset.setpoint import NON_CAUSAL
    p, g = _pid(300, 600, 2)
    later = p.copy()
    later[100:] += 20.0   # same first 100 minutes; the rest of the plateau sits 20 Torr higher (same segment)
    a, _ = _run(p, g)
    b, _ = _run(later, g)
    assert a.act__gvb_p_setpoint_torr.iloc[50] == 600
    assert b.act__gvb_p_setpoint_torr.iloc[50] == 620
    assert a.ctx__temp_setpoint_k.iloc[50] != pytest.approx(b.ctx__temp_setpoint_k.iloc[50])
    assert {"ctx__temp_setpoint_k", "ctx__temp_setpoint_conf", "act__gvb_p_setpoint_torr"} <= set(NON_CAUSAL)


def test_non_causal_columns_are_flagged_in_columns_table():
    from fridge_twin.dataset.build import columns_table
    from fridge_twin.dataset.setpoint import NON_CAUSAL
    t = columns_table().set_index("name")
    assert set(t.index[t.non_causal]) == set(NON_CAUSAL)
    assert t.loc[list(NON_CAUSAL), "description"].str.contains("NOT causal").all()
