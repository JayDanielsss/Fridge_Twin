import numpy as np
import pandas as pd

from DPCA.core import (DPCAModel, Scaler, contributions, fit_model, lagged, prepare,
                       reconstruct, scores, spe, t2)


def _idx(n: int) -> pd.DatetimeIndex:
    return pd.date_range("2025-01-01", periods=n, freq="min", tz="UTC", name="t")


def _frame(n=400, seed=0):
    rng = np.random.default_rng(seed)
    idx = _idx(n)
    a = np.cumsum(rng.normal(size=n)) * 0.1
    df = pd.DataFrame({
        "x1": a + rng.normal(scale=0.05, size=n),
        "x2": 2 * a + rng.normal(scale=0.05, size=n),
        "x3": rng.normal(size=n),
    }, index=idx)
    return df, pd.Series("S", index=idx)


def test_lagged_never_crosses_gap_or_segment():
    idx = _idx(10)
    df = pd.DataFrame({"x": np.arange(10.0)}, index=idx)
    df.iloc[4, 0] = np.nan
    seg = pd.Series(["A"] * 7 + ["B"] * 3, index=idx)
    X = lagged(df, ["x"], 2, seg)
    assert list(X.index) == list(idx[[2, 3, 9]])
    assert list(X.columns) == ["x@0", "x@1", "x@2"]
    assert X.loc[idx[3]].tolist() == [3.0, 2.0, 1.0]


def test_lagged_requires_consecutive_minutes():
    idx = _idx(8).delete(4)  # a missing timestamp, no NaN row
    df = pd.DataFrame({"x": np.arange(7.0)}, index=idx)
    seg = pd.Series("A", index=idx)
    assert list(lagged(df, ["x"], 2, seg).index) == list(idx[[2, 3, 6]])


def test_lagged_is_lag_major():
    idx = _idx(4)
    df = pd.DataFrame({"a": [1.0, 2, 3, 4], "b": [10.0, 20, 30, 40]}, index=idx)
    X = lagged(df, ["a", "b"], 1, pd.Series("A", index=idx))
    assert list(X.columns) == ["a@0", "b@0", "a@1", "b@1"]
    assert X.iloc[0].tolist() == [2, 20, 1, 10]


def test_scaler_constant_channel_and_nonpositive_log():
    raw = pd.DataFrame({"a_torr": [1.0, 100.0, 10.0], "c": [5.0, 5.0, 5.0]})
    s = Scaler.fit(raw)
    assert s.logged == ["a_torr"] and s.std["c"] == 1.0
    z = s.transform(pd.DataFrame({"a_torr": [0.0, -3.0], "c": [5.0, 5.0]}))
    assert z["a_torr"].isna().all() and (z["c"] == 0).all()
    assert np.allclose(s.inverse(s.transform(raw)), raw)


def test_full_rank_model_reconstructs_exactly_and_spe_zero():
    df, seg = _frame()
    cols = ["x1", "x2", "x3"]
    p = len(cols) * 3
    m = fit_model(df, cols, 2, p, seg, pd.Series(True, index=df.index))
    X = prepare(m, df, seg)
    assert m.loadings.shape == (p, p) and m.eigvals.shape == (p,)
    assert np.allclose(spe(m, X), 0, atol=1e-18)
    assert np.allclose(reconstruct(m, X), df.loc[X.index, cols])
    assert list(reconstruct(m, X).columns) == cols
    assert scores(m, X).shape == (len(X), p)


def test_fit_uses_only_masked_windows():
    df, seg = _frame()
    mask = pd.Series(True, index=df.index)
    mask.iloc[200:] = False
    m = fit_model(df, ["x1", "x2"], 1, 2, seg, mask)
    assert np.allclose(m.scaler.mean, df.iloc[:200][["x1", "x2"]].mean())
    # scores' variance on the fit rows equals the stored eigenvalues
    Xf = prepare(m, df, seg).iloc[:199]
    assert np.allclose(scores(m, Xf).var(axis=0, ddof=1), m.eigvals)


def test_spe_flags_broken_correlation():
    rng = np.random.default_rng(1)
    n = 600
    idx = _idx(n)
    x1 = rng.normal(size=n)
    df = pd.DataFrame({"x1": x1, "x2": x1 + rng.normal(scale=0.05, size=n)}, index=idx)
    seg = pd.Series("S", index=idx)
    m = fit_model(df, ["x1", "x2"], 0, 1, seg, pd.Series(True, index=idx))
    lim = np.percentile(spe(m, prepare(m, df, seg)), 99)
    bad = pd.DataFrame({"x1": [1.0, -1.0], "x2": [-1.0, 1.0]}, index=idx[:2])
    s_bad = spe(m, prepare(m, bad, seg.iloc[:2]))
    assert (s_bad > 20 * lim).all()


def test_contributions_sum_to_statistics():
    df, seg = _frame()
    cols = ["x1", "x2", "x3"]
    m = fit_model(df, cols, 2, 4, seg, pd.Series(True, index=df.index))
    X = prepare(m, df, seg)
    t2_c, spe_c = contributions(m, X)
    assert list(t2_c.columns) == cols and list(spe_c.columns) == cols
    assert np.allclose(spe_c.sum(axis=1), spe(m, X))
    assert np.allclose(t2_c.sum(axis=1), t2(m, X))
    assert spe(m, X).gt(0).all() and isinstance(m, DPCAModel)


def test_nonpositive_log_minute_is_not_scorable():
    idx = _idx(60)
    rng = np.random.default_rng(2)
    df = pd.DataFrame({"p_torr": 10 ** rng.uniform(-1, 2, 60), "y": rng.normal(size=60)}, index=idx)
    seg = pd.Series("S", index=idx)
    m = fit_model(df, ["p_torr", "y"], 1, 2, seg, pd.Series(True, index=idx))
    df.iloc[30, 0] = 0.0
    X = prepare(m, df, seg)
    assert idx[30] not in X.index and idx[31] not in X.index and idx[32] in X.index


def test_fit_rows_are_centred_when_a_channel_is_partly_nan():
    rng = np.random.default_rng(3)
    n = 2000
    idx = _idx(n)
    step = np.where(np.arange(n) < n // 2, 0.0, 3.0)  # x1, x2 step up while x3 is offline
    df = pd.DataFrame({"x1": rng.normal(size=n) + step, "x2": rng.normal(size=n) + step,
                       "x3": rng.normal(size=n)}, index=idx)
    df.loc[idx[n // 2:], "x3"] = np.nan
    seg = pd.Series("S", index=idx)
    k = 2
    m = fit_model(df, ["x1", "x2", "x3"], 1, k, seg, pd.Series(True, index=idx))
    X = prepare(m, df, seg)
    assert np.allclose(scores(m, X).mean(axis=0), 0, atol=1e-10)
    assert (np.diff(m.eigvals) <= 1e-12).all()
    assert np.isclose(t2(m, X).mean(), k * (len(X) - 1) / len(X))
    assert np.allclose(reconstruct(fit_model(df, ["x1", "x2", "x3"], 1, 6, seg, pd.Series(True, index=idx)),
                                   X), df.loc[X.index, ["x1", "x2", "x3"]])


def test_mask_not_covering_df_index_warns_nothing():
    df, seg = _frame()
    mask = pd.Series(True, index=df.index[:300])
    fit_model(df, ["x1", "x2"], 1, 2, seg, mask)
