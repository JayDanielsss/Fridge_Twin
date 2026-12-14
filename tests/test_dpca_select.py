import numpy as np
import pandas as pd

from DPCA.select import choose_lag, parallel_analysis, validation_spe


def _idx(n: int) -> pd.DatetimeIndex:
    return pd.date_range("2025-01-01", periods=n, freq="min", tz="UTC", name="t")


def test_parallel_analysis_finds_two_factors():
    rng = np.random.default_rng(1)
    F = rng.normal(size=(5000, 2))
    Z = F @ rng.normal(size=(2, 6)) + 0.1 * rng.normal(size=(5000, 6))
    assert parallel_analysis(Z) == 2


def test_choose_lag_recovers_lag_two():
    rng = np.random.default_rng(2)
    n = 3000
    idx = _idx(n)
    x1 = rng.normal(size=n)
    x2 = np.r_[np.zeros(2), x1[:-2]] + 0.001 * rng.normal(size=n)
    df = pd.DataFrame({"x1": x1, "x2": x2}, index=idx)
    seg = pd.Series("S", index=idx)
    mask = pd.Series(True, index=idx)
    res = choose_lag(df, ["x1", "x2"], seg, mask, l_max=5)
    assert res.L == 2
    assert list(res.table.columns) == ["l", "n_cols", "n_relations", "r_new"]
    assert list(res.table["l"]) == list(range(6))
    assert res.r_new[2] == 1 and res.r_new[0] == 0


def test_choose_lag_zero_when_no_relations():
    rng = np.random.default_rng(3)
    idx = _idx(1500)
    df = pd.DataFrame(rng.normal(size=(1500, 2)), index=idx, columns=["a", "b"])
    res = choose_lag(df, ["a", "b"], pd.Series("S", index=idx), pd.Series(True, index=idx), l_max=3)
    assert res.L == 0


def test_validation_spe_shape():
    rng = np.random.default_rng(4)
    n = 800
    idx = _idx(n)
    a = np.cumsum(rng.normal(size=n)) * 0.1
    df = pd.DataFrame({"x1": a + 0.05 * rng.normal(size=n), "x2": 2 * a + 0.05 * rng.normal(size=n),
                       "x3": rng.normal(size=n)}, index=idx)
    df["ctx__load"] = ["L06"] * (n // 2) + ["L07"] * (n // 2)
    seg = pd.Series(["A"] * (n // 2) + ["B"] * (n // 2), index=idx)
    mask = pd.Series(True, index=idx)
    out = validation_spe(df, ["x1", "x2", "x3"], seg, mask, l_max=2)
    assert list(out.columns) == ["l", "fit_load", "val_load", "mean_spe"]
    assert len(out) == 3 * 2
    assert set(zip(out.fit_load, out.val_load)) == {("L06", "L07"), ("L07", "L06")}
    assert np.isfinite(out["mean_spe"]).all()
