import json

import numpy as np
import pandas as pd

from DPCA import io
from DPCA.__main__ import main
from DPCA.core import fit_model, prepare, reconstruct, spe, t2
from DPCA.limits import Limits

KEYS = ["obs__nose_lhe_pct", "obs__fridge_100_torr", "obs__fridge_1000_torr"]


def _idx(n):
    return pd.date_range("2025-01-01", periods=n, freq="min", tz="UTC", name="t")


def _frame(n=400, seed=0):
    rng = np.random.default_rng(seed)
    idx = _idx(n)
    a = np.cumsum(rng.normal(size=n)) * 0.1
    df = pd.DataFrame({"x1": 10 + a + rng.normal(scale=0.05, size=n),
                       "x2": 100 * np.exp(a) + rng.normal(scale=0.05, size=n),
                       "x3": rng.normal(size=n)}, index=idx)
    return df, pd.Series("S", index=idx)


def test_save_load_round_trip(tmp_path):
    df, seg = _frame()
    m = fit_model(df, ["x1", "x2", "x3"], 2, 3, seg, pd.Series(True, index=df.index))
    lim = Limits(1.5, 2.5, 3.5, 4.5, 0.99)
    io.save(m, lim, tmp_path / "d", {"argv": ["fit"], "n": np.int64(3)})
    m2, lim2, meta = io.load(tmp_path / "d")
    assert lim2 == lim and meta["argv"] == ["fit"] and meta["n"] == 3
    assert m2.cols == m.cols and (m2.L, m2.k) == (m.L, m.k) and m2.scaler.logged == m.scaler.logged
    X, X2 = prepare(m, df, seg), prepare(m2, df, seg)
    pd.testing.assert_series_equal(t2(m, X), t2(m2, X2))
    pd.testing.assert_series_equal(spe(m, X), spe(m2, X2))
    pd.testing.assert_frame_equal(reconstruct(m, X), reconstruct(m2, X2))


def test_save_load_without_limits(tmp_path):
    df, seg = _frame()
    m = fit_model(df, ["x1", "x2"], 1, 1, seg, pd.Series(True, index=df.index))
    io.save(m, None, tmp_path, {})
    assert io.load(tmp_path)[1] is None


def _dataset(root):
    rng = np.random.default_rng(1)
    n = 600
    idx = _idx(n)
    a = np.cumsum(rng.normal(size=n)) * 0.1
    df = pd.DataFrame({KEYS[0]: 50 + 5 * a + rng.normal(scale=.1, size=n),
                       KEYS[1]: 100 + 3 * a + rng.normal(scale=.1, size=n),
                       KEYS[2]: 900 + 8 * a + rng.normal(scale=.1, size=n),
                       "ctx__aux": rng.normal(size=n)}, index=idx)
    df["der__fridge_t_k"] = 1.5
    df["ctx__load"] = ["L06"] * (n // 2) + ["L07"] * (n // 2)
    df["lbl__split"] = "train"
    df["lbl__episode_id"] = ["e1"] * (n // 2) + ["e2"] * (n // 2)
    df["lbl__mode"] = "hold"
    for c in ("lbl__boiloff_id", "lbl__non_fill_kind", "lbl__fill_id"):
        df[c] = None
    df["lbl__nose_level_fault"] = False
    (root / "dataset").mkdir(parents=True)
    (root / "labels").mkdir()
    df.to_parquet(root / "dataset" / "train.parquet")
    pd.DataFrame({"fill_id": ["f1"], "overfill": [False]}).to_csv(root / "labels" / "fills.csv", index=False)
    pd.DataFrame({"channel": [*KEYS, "ctx__aux"], "kept": True}).to_csv(root / "sel.csv", index=False)


def test_fit_cli_end_to_end(tmp_path, capsys):
    _dataset(tmp_path)
    out = tmp_path / "out"
    assert main(["fit", "--dataset", str(tmp_path / "dataset"), "--labels", str(tmp_path / "labels"),
                 "--selection", str(tmp_path / "sel.csv"), "--out", str(out), "--l-max", "2",
                 "--k-max", "2", "--rmse-z-max", "0.5", "--crossing-max-min", "3"]) == 0
    assert "twin k=" in capsys.readouterr().out
    for f in ("detector/lag_selection.csv", "detector/validation_spe.csv", "twin_basis/twin_k_sweep.csv",
              "detector/model.npz", "detector/manifest.json",
              "twin_basis/model.npz", "twin_basis/manifest.json"):
        assert (out / f).exists(), f
    md, lim, meta = io.load(out / "detector")
    mt, lim_t, meta_t = io.load(out / "twin_basis")
    assert lim is not None and lim_t is None
    assert md.cols == [*KEYS, "ctx__aux"] and mt.cols == KEYS and mt.L == md.L
    assert meta["fit_loads"] == ["L06", "L07"] and meta["n_fit_rows"] > 0
    assert isinstance(meta_t["criterion_met"], bool) and meta_t["fit"] == "twin_basis"
    json.loads((out / "detector" / "manifest.json").read_text())
    p = meta_t["parameters"]
    assert (p["k_max"], p["rmse_z_max"], p["crossing_max_min"]) == (2, 0.5, 3.0)
    assert len(pd.read_csv(out / "twin_basis" / "twin_k_sweep.csv")) <= 2
