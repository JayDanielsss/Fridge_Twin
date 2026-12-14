import numpy as np
import pandas as pd
import pytest
from scipy import stats

from DPCA.core import fit_model, prepare, spe, t2
from DPCA.limits import Limits, alarms, lolo_limits
from DPCA.select import held_out


def _idx(n: int) -> pd.DatetimeIndex:
    return pd.date_range("2025-01-01", periods=n, freq="min", tz="UTC", name="t")


def _two_loads(n=300, seed=0):
    rng = np.random.default_rng(seed)
    idx = _idx(2 * n)
    a = np.cumsum(rng.normal(size=2 * n)) * 0.1
    df = pd.DataFrame({"x1": a + rng.normal(scale=0.1, size=2 * n),
                       "x2": 2 * a + rng.normal(scale=0.1, size=2 * n),
                       "x3": rng.normal(size=2 * n)}, index=idx)
    df["ctx__load"] = ["L06"] * n + ["L07"] * n
    return df, pd.Series("S", index=idx), pd.Series(True, index=idx)


def _lim(t2_=1.0, spe_=1.0):
    return Limits(t2_, spe_, 0.0, 0.0, 0.99)


def _run(over_t2, over_spe=None, index=None):
    n = len(over_t2)
    index = _idx(n) if index is None else index
    t = pd.Series(np.where(np.array(over_t2, bool), 2.0, 0.0), index=index)
    s = pd.Series(np.where(np.array(over_spe if over_spe is not None else [0] * n, bool), 2.0, 0.0), index=index)
    return alarms(t, s, _lim())


def test_alarm_needs_three_consecutive_minutes():
    a = _run([0, 1, 1, 0, 1, 1, 1, 1, 0])
    assert a.astype(int).tolist() == [0, 0, 0, 0, 0, 0, 1, 1, 0]


def test_alarm_counts_either_statistic_and_nan_is_not_over():
    a = _run([1, 0, 1, 0], [0, 1, 0, 1] )
    assert a.tolist() == [False, False, True, True]
    idx = _idx(4)
    t = pd.Series([2.0, np.nan, 2.0, 2.0], index=idx)
    assert not alarms(t, pd.Series(0.0, index=idx), _lim()).any()


def test_alarm_run_broken_by_time_gap():
    idx = _idx(6).delete([2, 3, 4])  # minutes 0, 1, 5
    a = _run([1, 1, 1], index=idx)
    assert not a.any()
    idx = _idx(7).delete([2, 3])  # minutes 0, 1, 4, 5, 6: run restarts at 4
    assert _run([1] * 5, index=idx).tolist() == [False, False, False, False, True]


def test_lolo_limit_is_99th_percentile_of_held_out():
    df, seg, mask = _two_loads()
    cols, L, k = ["x1", "x2", "x3"], 1, 2
    t_all, s_all = [], []
    for fit, val in (("L06", "L07"), ("L07", "L06")):
        m = fit_model(df, cols, L, k, seg, mask & (df["ctx__load"] == fit))
        X = prepare(m, df[cols].where(mask & (df["ctx__load"] == val)), seg)
        t_all.append(t2(m, X).to_numpy())
        s_all.append(spe(m, X).to_numpy())
    lim = lolo_limits(df, cols, L, k, seg, mask)
    assert lim.t2 == pytest.approx(np.quantile(np.concatenate(t_all), 0.99))
    assert lim.spe == pytest.approx(np.quantile(np.concatenate(s_all), 0.99))
    assert lim.q == 0.99


def test_held_out_only_scores_the_load_inside_the_mask():
    df, seg, mask = _two_loads()
    mask = mask & (df.index != df.index[400])
    m = fit_model(df, ["x1", "x2"], 1, 1, seg, mask & (df["ctx__load"] == "L06"))
    X = held_out(m, df, seg, mask, "L07")
    assert (df.loc[X.index, "ctx__load"] == "L07").all()
    assert df.index[400] not in X.index and df.index[401] not in X.index


def test_textbook_limits():
    df, seg, mask = _two_loads()
    cols, L, k = ["x1", "x2", "x3"], 1, 2
    lim = lolo_limits(df, cols, L, k, seg, mask, q=0.95)
    m = fit_model(df, cols, L, k, seg, mask)
    n = len(prepare(m, df[cols], seg))
    assert lim.t2_textbook == pytest.approx(k * (n**2 - 1) / (n * (n - k)) * stats.f.ppf(0.95, k, n - k))
    th = [(m.eigvals[k:] ** i).sum() for i in (1, 2, 3)]
    h0 = 1 - 2 * th[0] * th[2] / (3 * th[1] ** 2)
    ca = stats.norm.ppf(0.95)
    expect = th[0] * (ca * np.sqrt(2 * th[1] * h0**2) / th[0] + 1 + th[1] * h0 * (h0 - 1) / th[0] ** 2) ** (1 / h0)
    assert lim.spe_textbook == pytest.approx(expect)


def test_textbook_spe_zero_for_full_rank():
    df, seg, mask = _two_loads()
    lim = lolo_limits(df, ["x1", "x2"], 0, 2, seg, mask)
    assert lim.spe_textbook == 0.0
