import numpy as np
import pandas as pd

from DPCA.core import MINUTE, fit_model, prepare, reconstruct
from DPCA.score import KEY_CHANNELS, choose_twin_k, clip_saturated, crossing_errors, twin_metrics, wet

HX_BOT, HX_TOP, AP = "obs__heat_ex_bottom_ohm", "obs__heat_ex_top_ohm", "obs__ann_plate_top_ohm"


def _idx(n, start="2025-01-01 10:00"):
    return pd.date_range(start, periods=n, freq="min", tz="UTC", name="t")


def test_wet_thresholds():
    df = pd.DataFrame({HX_BOT: [1300.0, 1450.0, 1300.0], HX_TOP: [1399.0, 1401.0, 1500.0],
                       AP: [1079.0, 1081.0, 1200.0], "der__fridge_t_k": [1.3, 1.3, 4.0]})
    w = wet(df)
    assert list(w[HX_BOT]) == [False, True, True]  # threshold ~1415 at 1.3 K, ~1260 at 4 K
    assert list(w[HX_TOP]) == [False, True, True]
    assert list(w[AP]) == [False, True, True]


def test_crossing_error_and_missed():
    idx = _idx(60)
    t = pd.Series(False, index=idx)
    t[idx[5]:idx[14]] = True   # wet at 10:05, dry at 10:15
    t[idx[30]:] = True         # wet at 10:30
    r = pd.Series(False, index=idx)
    r[idx[7]:idx[16]] = True   # wet at 10:07, dry at 10:17
    e = crossing_errors(t, r)
    w = e[e.direction == "wet"]
    assert w.error_min.iloc[0] == 2 and np.isnan(w.error_min.iloc[1])
    d = e[e.direction == "dry"]
    assert list(d.error_min) == [2]


def test_crossing_across_gap_is_not_a_crossing():
    idx = _idx(10).delete(range(4, 6))
    s = pd.Series([False] * 4 + [True] * 4, index=idx)
    assert len(crossing_errors(s, s)) == 0


def test_clip_saturated_flags():
    rec = pd.DataFrame({"obs__nose_lhe_pct": [103.0, 50.0, -2.0], "obs__other": [1.0, 2.0, 3.0]})
    c, f = clip_saturated(rec)
    assert list(c.obs__nose_lhe_pct) == [100.0, 50.0, 0.0]
    assert list(c.obs__other) == [1.0, 2.0, 3.0]
    assert list(f.lbl__sat_nose_lhe_pct_high) == [True, False, False]
    assert list(f.lbl__sat_nose_lhe_pct_low) == [False, False, True]
    assert list(f.columns) == ["lbl__sat_nose_lhe_pct_high", "lbl__sat_nose_lhe_pct_low"]


def _twin_df(n=1200, noise=True, seed=0):
    rng = np.random.default_rng(seed)
    idx = _idx(n)
    a = np.tile(rng.normal(size=n // 2), 2)  # same signal in both loads
    cols = {}
    for i, c in enumerate(KEY_CHANNELS):
        cols[c] = 50.0 + 5 * (i + 1) * a + (0 if not noise else 0.0)
    cols[AP] = 1100 + 40 * np.sin(np.arange(n) / 30)
    df = pd.DataFrame(cols, index=idx)
    df["der__fridge_t_k"] = 1.5
    df["ctx__load"] = ["L06"] * (n // 2) + ["L07"] * (n // 2)
    return df


def test_twin_metrics_perfect_one_factor():
    df = _twin_df()
    cols = [*KEY_CHANNELS]
    seg = pd.Series(["A"] * 600 + ["B"] * 600, index=df.index)
    m = fit_model(df, cols, 0, 1, seg, pd.Series(True, index=df.index))
    t = twin_metrics(m, df, seg)
    assert list(t.index) == cols
    assert {"rmse", "rmse_persistence", "median_abs_error_min", "n_missed"} <= set(t.columns)
    assert (t.rmse < 1e-6).all() and (t.rmse_persistence > t.rmse).all()
    assert (t.n_missed == 0).all()


def test_twin_metrics_crossing_sensor():
    df = _twin_df()
    cols = [*KEY_CHANNELS, AP]
    seg = pd.Series(["A"] * 600 + ["B"] * 600, index=df.index)
    df[AP] = np.where(np.arange(len(df)) % 200 < 100, 1000.0, 1200.0)
    m = fit_model(df, cols, 0, len(cols), seg, pd.Series(True, index=df.index))
    t = twin_metrics(m, df, seg)
    assert t.loc[AP, "n_crossings"] > 0 and t.loc[AP, "n_missed"] == 0
    assert t.loc[AP, "median_abs_error_min"] == 0
    assert t.loc[KEY_CHANNELS[0], "n_crossings"] == 0 and np.isnan(t.loc[KEY_CHANNELS[0], "median_abs_error_min"])


def test_choose_twin_k_meets_criterion_at_one():
    df = _twin_df()
    seg = pd.Series(["A"] * 600 + ["B"] * 600, index=df.index)
    k, met, tab = choose_twin_k(df, [*KEY_CHANNELS], 0, seg, pd.Series(True, index=df.index), k_max=4)
    assert (k, met) == (1, True)
    assert list(tab.k) == [1]  # numerical rank of one-factor data is 1


def test_choose_twin_k_reports_unmet_criterion():
    rng = np.random.default_rng(5)
    n = 1200
    idx = _idx(n)
    cols = [*KEY_CHANNELS, "obs__noise4"]
    df = pd.DataFrame(rng.normal(size=(n, 4)) + 50, index=idx, columns=cols)
    df["ctx__load"] = ["L06"] * (n // 2) + ["L07"] * (n // 2)
    seg = pd.Series(["A"] * 600 + ["B"] * 600, index=idx)
    k, met, tab = choose_twin_k(df, cols, 0, seg, pd.Series(True, index=idx), k_max=2)
    assert (k, met) == (2, False)
    assert len(tab) == 2


def test_twin_metrics_same_rows_at_l0():
    df = _twin_df()
    cols = [*KEY_CHANNELS]
    df = df.drop(df.index[[100, 500]])  # the minutes after a gap have no t-1 row
    seg = pd.Series("A", index=df.index)
    m = fit_model(df, cols, 0, 1, seg, pd.Series(True, index=df.index))
    t = twin_metrics(m, df, seg)
    rec = clip_saturated(reconstruct(m, prepare(m, df, seg)))[0]
    prev_ok = (df.index - MINUTE).isin(df.index)
    assert not prev_ok.all()
    truth = df[cols]
    exp = np.sqrt(((rec[prev_ok] - truth[prev_ok]) ** 2).mean())
    assert np.allclose(t.rmse, exp)
    prev = df[cols].reindex(df.index - MINUTE).set_axis(df.index)[prev_ok]
    assert np.allclose(t.rmse_persistence, np.sqrt(((prev - truth[prev_ok]) ** 2).mean()))


def test_twin_metrics_scores_clipped_reconstruction():
    df = _twin_df()
    cols = [*KEY_CHANNELS]
    seg = pd.Series(["A"] * 600 + ["B"] * 600, index=df.index)
    a = (df["obs__fridge_100_torr"] - 50.0) / 10.0
    df["obs__nose_lhe_pct"] = (90.0 + 15.0 * a).clip(upper=100.0)  # truth saturated at 100
    m = fit_model(df, cols, 0, 1, seg, pd.Series(True, index=df.index))
    raw = reconstruct(m, prepare(m, df, seg))
    assert (raw["obs__nose_lhe_pct"] > 100.0).any()  # the unclipped reconstruction overshoots
    clipped = raw.assign(obs__nose_lhe_pct=raw["obs__nose_lhe_pct"].clip(upper=100.0, lower=0.0))
    expected = np.sqrt(((clipped["obs__nose_lhe_pct"] - df.loc[raw.index, "obs__nose_lhe_pct"]) ** 2).iloc[1:].mean())
    t = twin_metrics(m, df, seg)
    assert abs(t.loc["obs__nose_lhe_pct", "rmse"] - expected) < 1e-9


def test_gating_median_is_inf_when_over_half_the_crossings_are_missed():
    from DPCA.score import _crossing_stats
    miss = pd.DataFrame({"error_min": [0.0, np.nan, np.nan, 1.0, np.nan]})  # 3 of 5 missed
    s = _crossing_stats(miss)
    assert s["gating_median_min"] == np.inf and s["median_abs_error_min"] == 0.5
    assert _crossing_stats(miss.iloc[[0, 1, 3]])["gating_median_min"] == 1.0  # 1 of 3 missed: finite
