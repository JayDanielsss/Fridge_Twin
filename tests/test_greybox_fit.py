"""The stage-1 fit (#41): windows, crossings, loss pieces, parameter vector, the no-test-split guard, reproducibility."""

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fridge_twin.env import OBS_CHANNELS
from fridge_twin.env.config import EnvConfig
from fridge_twin.greybox import column, fit, fit_params as fp, windows as W
from fridge_twin.greybox.params import GreyBoxParams, load_params
from fridge_twin.greybox.resistors import DEFAULT_MODEL

from .test_env import frame

MIN = pd.Timedelta("1min")


def train_frame(n=300, **cols) -> pd.DataFrame:
    f = frame(n=n, **cols)
    f["lbl__split"] = "train"
    f["lbl__episode_id"] = "E001"
    f["lbl__excluded_reason"] = None
    f["lbl__fill_id"] = None
    f["lbl__fill_lhe_drawn_l"] = np.nan
    f["act__rv_cmd_turns"] = 0.0
    f["act__bv_cmd_turns"] = 0.0
    f["act__sep_setpoint_slm"] = 10.0
    f["obs__return_manifold_psi"] = 0.1
    f["phys__cernox7_k"] = 30.0
    f["phys__cernox8_k"] = 28.0
    return f


# --------------------------------------------------------------------------- windows


def test_windows_never_cross_a_gap_an_excluded_minute_or_a_pump_off_minute():
    f = train_frame(600)
    f = f.drop(f.index[200:203])                               # a gap: three missing minutes
    f.loc[f.index[300], "lbl__excluded_reason"] = "quench"
    f.loc[f.index[400:405], "ctx__pump_state"] = "off"
    f.loc[f.index[500], "obs__fridge_1000_torr"] = np.nan      # an unreadable minute
    bad = np.zeros(len(f), bool)
    bad[[300, 500]] = True
    bad[400:405] = True
    gap_row = 200                                               # first row after the gap: a step is not one minute
    ws = W.window_starts(W.unbroken_runs(f, W.valid_rows(f)))
    assert len(ws) > 4
    for a, n in ws:
        assert n <= W.N_STEPS
        assert not bad[a:a + n + 1].any()
        assert not (a < gap_row <= a + n)
        assert (np.diff(f.index[a:a + n + 1].asi8) == 60_000_000_000).all()


def test_windows_cover_a_run_with_stride_and_anchor_its_end():
    f = train_frame(400)
    ws = W.window_starts(W.unbroken_runs(f, W.valid_rows(f)), n_steps=120, stride=60)
    assert [a for a, _ in ws] == [0, 60, 120, 180, 240, 279]    # the last one ends on the run's last row (399)
    assert all(n == 120 for _, n in ws) and ws[-1][0] + ws[-1][1] == 399


def test_a_short_run_gives_one_short_window_and_a_tiny_one_none():
    f = train_frame(80)
    assert W.window_starts(W.unbroken_runs(f, W.valid_rows(f))) == [(0, 79)]
    f = train_frame(20)
    assert W.window_starts(W.unbroken_runs(f, W.valid_rows(f))) == []


# --------------------------------------------------------------------------- crossings


def test_recorded_crossings_are_debounced_and_timed_half_a_minute_before_the_new_state():
    n = 100
    f = train_frame(n)
    r = np.full(n, 1100.0)
    r[30:] = 1450.0                                            # Heat-Ex Bottom gets wet at row 30
    r[60:62] = 1100.0                                          # a 2-minute flicker
    r[80:] = 1100.0                                            # and goes dry at row 80
    f["obs__heat_ex_bottom_ohm"] = r
    ev = [e for e in W.recorded_events(W.recorded_wet(f)) if e[0] == W.CROSSING_SENSORS.index("heat_ex_bottom")]
    assert ev == [(0, 1, 29.5), (0, -1, 79.5)]


def test_twin_crossings_are_interpolated_between_minutes():
    mark = column.MARK_VOLUME_L["heat_ex_bottom"]
    v = np.array([mark - 1.0, mark - 0.5, mark + 0.5, mark + 0.5, mark - 0.5])
    ev = [e for e in W.twin_events(v) if e[0] == 0]
    assert ev == [(0, 1, pytest.approx(1.5)), (0, -1, pytest.approx(3.5))]
    v2 = v + np.array([0.0, 0.0, 0.25, 0.25, 0.0])             # a slightly higher level moves the crossing smoothly
    assert [e for e in W.twin_events(v2) if e[0] == 0][0][2] < 1.5


def test_matching_pairs_the_nearest_same_direction_crossing_and_caps_a_missing_one():
    rec = [(0, 1, 30.0), (0, -1, 80.0), (1, 1, 50.0)]
    twin = [(0, 1, 42.0), (0, 1, 95.0), (0, -1, 70.0)]         # sensor 1 never crosses in the twin
    rows = W.match_crossings(rec, twin)
    assert [r[4] for r in rows[:2]] == [12.0, -10.0]
    assert math.isnan(rows[2][3]) and rows[2][4] == W.CROSSING_CAP_MIN
    assert W.match_crossings([(0, 1, 5.0)], [(0, 1, 200.0)])[0][4] == W.CROSSING_CAP_MIN   # too far counts as missing


def test_the_window_targets_hold_fills_wholly_inside_and_the_dry_wall_mask():
    n = 200
    f = train_frame(n, obs__nose_lhe_pct=0.0)
    f.loc[f.index[50:60], "lbl__fill_id"] = "F001"
    f.loc[f.index[50:60], "lbl__fill_lhe_drawn_l"] = 3.0
    f.loc[f.index[150:160], "lbl__fill_id"] = "F002"           # lhe unknown: not a target
    w = W.make_window(f, "E001", 0, 120)
    assert w.fills == [(50, 59, 3.0)] and w.has_fill
    assert w.wall_mask.all() and np.allclose(w.cernox_k, 29.0)
    assert W.make_window(f, "E001", 55, 100).fills == []      # starts inside the fill: not wholly inside


# --------------------------------------------------------------------------- loss pieces


def window_and_trace(v_scale=1.0):
    """A window whose recording is dry throughout, and a perfect trace of it (optionally with a deeper twin column)."""
    f = train_frame(121, obs__nose_lhe_pct=50.0, obs__heat_ex_bottom_ohm=1100.0, obs__heat_ex_top_ohm=1100.0,
                    obs__ann_plate_top_ohm=1100.0)
    w = W.make_window(f, "E001", 0, 120)
    obs = np.tile([f[c].iat[0] for c in OBS_CHANNELS], (121, 1)).astype(float)
    tr = fit.Trace(obs=obs, v_l=np.full(121, 1.2 * v_scale), t_wall_k=np.full(121, 29.0), lhe=np.zeros(121))
    return w, tr


def test_a_perfect_trace_scores_zero_in_every_term_but_the_state_floor():
    w, tr = window_and_trace()
    t = fit.raw_terms(w, tr)
    assert set(t) == set(fit.TERMS)
    assert {k: len(v) for k, v in t.items()} == fit.term_lengths(w)
    for k in ("cross", "nose", "logp", "main", "manifold", "wall_t", "lhe"):
        assert np.allclose(t[k], 0.0, atol=1e-9), k
    assert t["state"].max() < 0.3                              # the soft hinge's floor, 1.2 L is far below every mark


def test_a_twin_wetter_than_the_recording_is_penalised_and_a_drier_one_is_not():
    w, tr = window_and_trace()
    flooded = fit.Trace(tr.obs, np.full(121, column.MARK_VOLUME_L["heat_ex_top"] + 1.0), tr.t_wall_k, tr.lhe)
    assert fit.raw_terms(w, flooded)["state"].sum() > 10 * fit.raw_terms(w, tr)["state"].sum()
    wet = train_frame(121, obs__heat_ex_bottom_ohm=1450.0)    # the recording says Heat-Ex Bottom is wet; the twin is dry
    w2 = W.make_window(wet, "E001", 0, 120)
    assert fit.raw_terms(w2, tr)["state"].sum() > 10 * fit.raw_terms(w, tr)["state"].sum()


def test_saturated_nose_readings_are_inequalities_and_stale_minutes_are_left_out():
    f = train_frame(121, obs__nose_lhe_pct=100.0)
    f["lbl__sat_nose_lhe_pct_high"] = True
    w = W.make_window(f, "E001", 0, 120)
    obs = np.tile([f[c].iat[0] for c in OBS_CHANNELS], (121, 1)).astype(float)
    mk = lambda pct: fit.Trace(np.where(np.arange(len(OBS_CHANNELS)) == fit.OBS["obs__nose_lhe_pct"], pct, obs),  # noqa: E731
                               np.full(121, 1.0), np.full(121, 30.0), np.zeros(121))
    assert np.allclose(fit.raw_terms(w, mk(100.0))["nose"], 0.0)          # at the limit: fine
    assert (fit.raw_terms(w, mk(60.0))["nose"] > 0).all()                 # short of it: wrong
    f["lbl__nose_level_stale"] = True
    assert len(fit.raw_terms(W.make_window(f, "E001", 0, 120), mk(60.0))["nose"]) == 0


def test_lhe_term_compares_the_fills_draw():
    f = train_frame(121, obs__nose_lhe_pct=50.0)
    f.loc[f.index[10:20], "lbl__fill_id"] = "F001"
    f.loc[f.index[10:20], "lbl__fill_lhe_drawn_l"] = 4.0
    w = W.make_window(f, "E001", 0, 120)
    w0, tr = window_and_trace()
    tr.lhe[10:20] = 0.5                                        # 5 L drawn against 4 L
    assert fit.raw_terms(w, tr)["lhe"] == pytest.approx([1.0 / 1.0])


# --------------------------------------------------------------------------- the parameter vector


def test_the_prior_vector_reproduces_the_default_parameters():
    p = GreyBoxParams()
    q = fp.u_to_params(fp.prior_u(p), p)
    for name in ("rv_cv_m2", "bv_cv_m2", "gvb_cond_lmin", "du_torr", "q0_w", "vapour_fraction", "recovery_cap_slm"):
        assert getattr(q, name) == pytest.approx(getattr(p, name), rel=1e-9), name


def test_every_point_in_the_bounds_is_a_valid_monotone_parameter_set():
    lo, hi = fp.bounds_u()
    rng = np.random.default_rng(0)
    for u in [lo, hi] + [rng.uniform(lo, hi) for _ in range(20)]:
        q = fp.u_to_params(u, GreyBoxParams())                  # __post_init__ raises on a non-monotone curve
        assert 0.01 <= q.vapour_fraction <= 0.15
        assert q.rv_cv_m2[0] == 0.0 and np.all(np.diff(q.rv_cv_m2) >= 0.0)


def test_the_fit_starts_inside_the_bounds_and_the_prior_residuals_vanish_at_the_prior():
    p = GreyBoxParams()
    lo, hi = fp.bounds_u()
    u0 = fp.start_u(p)
    assert (u0 >= lo).all() and (u0 <= hi).all()
    assert np.allclose(fp.prior_residuals(fp.prior_u(p), fp.prior_u(p)), 0.0)


# --------------------------------------------------------------------------- no test-split row is read


def write_dataset(d: Path, with_test=True) -> None:
    f = train_frame(150, obs__nose_lhe_pct=60.0)
    f["act__gvb_pos_turns"] = 0.2
    f["obs__fridge_1000_torr"] = f["obs__fridge_100_torr"] = 2.0
    f["obs__main_return_slm"] = 3.0
    f.to_parquet(d / "train.parquet")
    if with_test:
        (d / "test.parquet").write_bytes(b"this is not a parquet file: nothing may open it")


def test_the_guard_refuses_a_frame_with_a_test_row():
    f = train_frame(10)
    f.loc[f.index[3], "lbl__split"] = "test"
    with pytest.raises(ValueError, match="train rows only"):
        W.assert_train_only(f)
    with pytest.raises(ValueError):
        W.build_windows({"E001": f})
    with pytest.raises(ValueError):
        W.assert_train_only(f.drop(columns="lbl__split"))


def test_loading_and_fitting_never_open_the_test_parquet(tmp_path, monkeypatch):
    write_dataset(tmp_path)
    opened = []
    real = pd.read_parquet
    monkeypatch.setattr(pd, "read_parquet", lambda path, *a, **k: (opened.append(Path(path).name), real(path, *a, **k))[1])
    frames, digest = fit.load_train_frames(tmp_path)
    assert set(frames) == {"E001"} and len(digest) == 64
    fit.run_fit(tmp_path, tmp_path / "out", tmp_path / "none.csv", None, max_nfev=1, workers=1, verbose=0)
    assert opened and set(opened) == {"train.parquet"}         # test.parquet is garbage: opening it would have raised


# --------------------------------------------------------------------------- end to end, reproducible


def test_the_fit_writes_params_and_log_and_is_reproducible(tmp_path):
    write_dataset(tmp_path, with_test=False)
    outs = []
    for k in range(2):
        out = tmp_path / f"out{k}"
        r = fit.run_fit(tmp_path, out, tmp_path / "none.csv", None, seed=3, max_nfev=2, workers=1, verbose=0)
        outs.append(r)
    assert outs[0]["params"] == outs[1]["params"]
    p = load_params(tmp_path / "out0" / "params.json")
    assert p == outs[0]["params"]
    meta = __import__("json").loads((tmp_path / "out0" / "params.json").read_text())["meta"]
    assert meta["data_sha256"] and meta["date"] and meta["seed"] == 3
    log = pd.read_csv(tmp_path / "out0" / "fit_log.csv")
    assert {"prior__state", "fit__state", "prior__lhe", "fit__lhe", "window"} <= set(log.columns)
    assert len(log) == meta["windows"] >= 1


# --------------------------------------------------------------------------- loss balance (second pass)

def test_soft_matches_least_squares_soft_l1_rho():
    from fridge_twin.greybox.fit import soft
    r = np.array([-10.0, -1.0, 0.0, 0.5, 3.0, 40.0])
    f = 2.0
    rho = 2 * f ** 2 * (np.sqrt(1 + (r / f) ** 2) - 1)
    np.testing.assert_allclose(soft(r, f) ** 2, rho, rtol=1e-12)
    assert np.all(np.sign(soft(r, f)) == np.sign(r))


def test_term_norms_weigh_every_term_as_one_residual_per_window():
    from fridge_twin.greybox import fit as F
    class Fake:
        def __init__(self, n):
            self.n = n
    lengths = [{"state": 360, "cross": 2, "nose": 120, "logp": 120, "main": 120, "manifold": 0, "wall_t": 0, "lhe": 1},
               {"state": 360, "cross": 0, "nose": 100, "logp": 120, "main": 120, "manifold": 0, "wall_t": 10, "lhe": 0}]
    orig = F.term_lengths
    try:
        F.term_lengths = lambda w: lengths[w.n]
        norm = F.term_norms([Fake(0), Fake(1)])
    finally:
        F.term_lengths = orig
    assert norm["logp"] ** 2 * 240 == pytest.approx(2.0)      # n windows' worth, whatever the length
    assert norm["cross"] ** 2 * 2 == pytest.approx(2.0)
    assert norm["manifold"] == 0.0                             # a term with no residuals weighs nothing


def test_manifold_parameters_are_not_fitted():
    from fridge_twin.greybox import fit_params as fp
    names = {s.name for s in fp.SPECS}
    assert not names & {"manifold_volume_l", "recovery_cap_slm", "recovery_p_c_psi", "manifold_offset_psi"}
