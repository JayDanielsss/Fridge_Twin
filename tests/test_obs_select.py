"""Observation selection (#3) on synthetic frames."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fridge_twin.obs_select import data as D

RNG = np.random.default_rng(0)


def _frame(n: int = 240) -> pd.DataFrame:
    """Train-split-shaped frame: hold episode, a fill, production, plus fridge-like channels."""
    idx = pd.date_range("2024-06-17", periods=n, freq="1min", tz="America/Chicago")
    t = np.linspace(0, 1, n)
    f = pd.DataFrame(index=idx)
    f["lbl__split"] = "train"
    f["lbl__mode"] = "hold"
    f.loc[f.index[-40:], "lbl__mode"] = "production"
    f["lbl__episode_id"] = "E01"
    f.loc[f.index[-40:], "lbl__episode_id"] = None
    f["lbl__fill_id"] = None
    f.loc[f.index[100:120], "lbl__fill_id"] = "F01"
    f["lbl__nose_level_fault"] = False
    f.loc[f.index[10:15], "lbl__nose_level_fault"] = True
    f["obs__fridge_100_torr"] = 1 + 99 * t + RNG.normal(0, 0.1, n)          # positive, wide -> log
    f["obs__fridge_1000_torr"] = f.obs__fridge_100_torr - 2.0                 # goes below zero -> linear
    f["obs__main_return_1_psi"] = -0.5 + t + RNG.normal(0, 0.01, n)          # negative -> linear
    f["obs__nose_lhe_pct"] = 100 - 50 * t
    f["obs__heat_ex_top_ohm"] = 1000 + 400 * t
    f["obs__heat_ex_bottom_ohm"] = 1000 + 450 * t ** 2 + RNG.normal(0, 20, n)
    f["obs__ann_plate_top_ohm"] = 1500 - 400 * t + RNG.normal(0, 20, n)
    f["obs__separator_return_slm"] = RNG.normal(10, 1, n)
    f["obs__ivc_torr"] = 1e-6
    f["obs__insert_1_ohm"] = np.nan
    f["obs__insert_5_ohm"] = np.nan
    f["der__fridge_t_k"] = 1.5 + t
    for v in ("rv", "bv"):
        f[f"act__{v}_pos_turns"] = RNG.uniform(0, 3, n)
        f[f"act__{v}_cmd_turns"] = f[f"act__{v}_pos_turns"] + RNG.normal(0, 0.01, n)
    f["act__gvb_pos_turns"] = RNG.uniform(0, 0.28, n)
    f["ctx__magnet_lhe_l"] = 60.0
    return f


def test_load_train_never_opens_test(tmp_path, monkeypatch):
    df = _frame()
    df.to_parquet(tmp_path / "train.parquet")
    df.assign(lbl__split="test").to_parquet(tmp_path / "test.parquet")
    opened: list[str] = []
    real = pd.read_parquet

    def spy(path, *a, **k):
        opened.append(str(path))
        return real(path, *a, **k)

    monkeypatch.setattr(pd, "read_parquet", spy)
    out = D.load_train(tmp_path)
    assert len(out) == len(df)
    assert opened and not any(p.endswith("test.parquet") for p in opened)


def test_load_train_rejects_test_rows(tmp_path):
    df = _frame()
    df.iloc[:3, df.columns.get_loc("lbl__split")] = "test"
    df.to_parquet(tmp_path / "train.parquet")
    with pytest.raises(ValueError):
        D.load_train(tmp_path)


def test_fit_rows_hold_episode_and_fills_only():
    df = _frame()
    df.loc[df.index[-5:], "lbl__fill_id"] = "F02"     # a fill inside production still counts
    m = D.fit_rows(df)
    assert not m.iloc[10:15].any()                     # nose fault
    assert m.iloc[100:120].all()
    assert not m.iloc[-40:-5].any() and m.iloc[-5:].all()
    assert m.sum() == 200 - 5 + 5


def test_log_only_positive_wide_columns():
    fit = D.build_fit_data(_frame())
    assert "obs__fridge_100_torr" in fit.logged
    assert "obs__fridge_1000_torr" not in fit.logged
    assert "obs__main_return_1_psi" not in fit.logged
    assert "obs__heat_ex_top_ohm" not in fit.logged    # span < 10x
    assert not any(c.startswith("act__") for c in fit.logged)   # valve positions never logged
    assert np.allclose(fit.X.mean(), 0, atol=1e-9) and np.allclose(fit.X.std(ddof=0), 1)


def test_constant_columns_left_out():
    fit = D.build_fit_data(_frame())
    assert fit.constant == ["obs__ivc_torr"]
    assert "obs__ivc_torr" not in fit.X


def test_nan_rows_counted():
    df = _frame()
    df.iloc[30:37, df.columns.get_loc("obs__nose_lhe_pct")] = np.nan
    fit = D.build_fit_data(df)
    assert fit.n_rows_selected == 195 and fit.n_rows_dropped_nan == 7 and len(fit.X) == 188
    assert fit.raw.index.equals(fit.X.index)


def test_no_fit_rows_raises():
    df = _frame().assign(lbl__mode="production", lbl__fill_id=None)
    with pytest.raises(ValueError, match="no fit rows"):
        D.build_fit_data(df)


def test_inserts_not_candidates():
    c = D.candidates(_frame())
    assert not set(c) & set(D.INSERT_CHANNELS)
    assert {"act__rv_pos_turns", "act__rv_cmd_turns", "act__gvb_pos_turns", "der__fridge_t_k"} <= set(c)
    assert not any(x.startswith("ctx__") for x in c)


# --- Task 2: clustering and PCA -------------------------------------------------------------------
from fridge_twin.obs_select import analysis as A  # noqa: E402


def test_cluster_groups_monotone_copies():
    a = RNG.normal(size=500)
    X = pd.DataFrame({"a": a, "a_lin": 2 * a + 1, "a_exp": np.exp(a), "b": RNG.normal(size=500)})
    ids, Z = A.cluster(A.spearman_abs(X), 0.95)
    assert ids["a"] == ids["a_lin"] == ids["a_exp"] != ids["b"]
    assert Z.shape == (3, 4) and ids.min() == 1


def test_threshold_flag_splits():
    a = RNG.normal(size=2000)
    X = pd.DataFrame({"a": a, "c": a + RNG.normal(0, 0.45, 2000)})
    rho = A.spearman_abs(X).loc["a", "c"]
    assert 0.85 < rho < 0.95
    assert A.cluster(A.spearman_abs(X), 0.85)[0].nunique() == 1
    assert A.cluster(A.spearman_abs(X), 0.95)[0].nunique() == 2


def test_pca_n95_rank_two():
    f1, f2 = RNG.normal(size=(2, 1000))
    X = pd.DataFrame({f"c{i}": (f1 if i < 3 else f2) * (i + 1) + RNG.normal(0, 0.01, 1000) for i in range(6)})
    X = (X - X.mean()) / X.std(ddof=0)
    r = A.pca(X)
    assert r.n95 == 2
    assert np.isclose(r.explained.sum(), 1.0)
    assert list(r.loadings.index) == list(X.columns) and list(r.loadings.columns[:2]) == ["PC1", "PC2"]


def test_pca_has_no_scores():
    from dataclasses import fields
    X = pd.DataFrame(RNG.normal(size=(50, 3)), columns=list("xyz"))
    r = A.pca(X)
    assert {f.name for f in fields(r)} == {"explained", "loadings", "n95"}
    assert not hasattr(r, "scores")


# --- Task 3: keep/drop table and redundancy checks -----------------------------------------------
from fridge_twin.obs_select import select as SEL  # noqa: E402

COLS = ["channel", "cluster_id", "kept", "reason", "max_abs_corr_with", "corr_value", "top_pc_loading"]


def _fit(cols: dict[str, np.ndarray]) -> D.FitData:
    raw = pd.DataFrame(cols)
    X = (raw - raw.mean()) / raw.std(ddof=0)
    return D.FitData(X=X, raw=raw, logged=[], n_rows_selected=len(raw), n_rows_dropped_nan=0)


def _run(cols, priority=None, constant=()):
    fit = _fit(cols)
    fit.constant = list(constant)
    corr = A.spearman_abs(fit.X)
    ids, _ = A.cluster(corr, 0.95)
    pr = priority if priority is not None else pd.DataFrame(columns=["channel", "rank", "exclude_reason"])
    t = SEL.select(fit, corr, ids, A.pca(fit.X), pr)
    return t.set_index("channel"), ids


def _row(t, c):
    return t.loc[c]


def test_table_columns_exact():
    a = RNG.normal(size=300)
    t, _ = _run({"obs__x": a, "obs__y": RNG.normal(size=300)})
    assert list(t.reset_index().columns) == COLS


def test_must_keep_never_dropped():
    a = RNG.normal(size=300)
    t, ids = _run({"obs__nose_lhe_pct": a + RNG.normal(0, 0.01, 300), "obs__z": 3 * a,
                   "obs__other": RNG.normal(size=300)})
    assert ids["obs__nose_lhe_pct"] == ids["obs__z"]
    assert _row(t, "obs__nose_lhe_pct").kept and _row(t, "obs__nose_lhe_pct").reason == "must-keep"
    assert not _row(t, "obs__z").kept and "redundant with obs__nose_lhe_pct" in _row(t, "obs__z").reason


def test_two_must_keeps_both_kept():
    a = RNG.normal(size=300)
    t, _ = _run({"obs__heat_ex_top_ohm": a, "obs__heat_ex_bottom_ohm": a * 2 + 0.001 * RNG.normal(size=300),
                 "obs__q": a * 5})
    assert _row(t, "obs__heat_ex_top_ohm").kept and _row(t, "obs__heat_ex_bottom_ohm").kept
    assert "shares cluster" in _row(t, "obs__heat_ex_top_ohm").reason
    assert not _row(t, "obs__q").kept


def test_one_kept_per_cluster_without_must_keep():
    a, b = RNG.normal(size=(2, 300))
    t, ids = _run({"obs__a1": a, "obs__a2": 2 * a, "obs__a3": a ** 3, "obs__b": b})
    kept = t[t.kept]
    assert kept.groupby("cluster_id").size().eq(1).all()
    assert set(kept.cluster_id) == set(ids)
    assert "representative of cluster" in kept.reason.iloc[0]


def test_priority_beats_loading():
    a = RNG.normal(size=300)
    pr = pd.DataFrame({"channel": ["obs__a3", "obs__a1"], "rank": [1, 2], "exclude_reason": ["", ""]})
    t, _ = _run({"obs__a1": a, "obs__a2": 2 * a, "obs__a3": a ** 3}, priority=pr)
    assert _row(t, "obs__a3").kept and not _row(t, "obs__a1").kept and not _row(t, "obs__a2").kept


def test_exclude_reason_drops_singleton():
    pr = pd.DataFrame({"channel": ["obs__he3_probe_torr"], "rank": [99], "exclude_reason": ["He-3 probe"]})
    t, _ = _run({"obs__he3_probe_torr": RNG.normal(size=300), "obs__b": RNG.normal(size=300)}, priority=pr)
    r = _row(t, "obs__he3_probe_torr")
    assert not r.kept and r.reason == "excluded: He-3 probe"
    assert _row(t, "obs__b").kept


def test_never_keep_channels_dropped():
    a = RNG.normal(size=300)
    t, _ = _run({"der__fridge_t_k": a, "act__rv_cmd_turns": RNG.normal(size=300)})
    assert not _row(t, "der__fridge_t_k").kept and "not a DAQ channel" in _row(t, "der__fridge_t_k").reason
    assert not _row(t, "act__rv_cmd_turns").kept


def test_inserts_and_constants_reported_dropped():
    t, _ = _run({"obs__b": RNG.normal(size=300)}, constant=["obs__ivc_torr"])
    for c in D.INSERT_CHANNELS:
        assert not _row(t, c).kept and _row(t, c).reason.startswith("production insert only")
        assert _row(t, c).cluster_id == -1
    assert _row(t, "obs__insert_5_ohm").reason.endswith("known bad channel")
    assert not _row(t, "obs__ivc_torr").kept and _row(t, "obs__ivc_torr").reason == "constant on fit rows"


def test_redundancy_checks_cover_named_pairs():
    names = ["obs__fridge_1000_torr", "obs__fridge_100_torr", "der__fridge_t_k", "obs__main_return_1_psi",
             "obs__main_return_2_psi", "act__rv_cmd_turns", "act__rv_pos_turns", "act__bv_cmd_turns",
             "act__bv_pos_turns", *D.RESISTORS_BY_HEIGHT]
    X = pd.DataFrame(RNG.normal(size=(100, len(names))), columns=names)
    chk = SEL.redundancy_checks(A.spearman_abs(X))
    assert list(chk.columns) == ["pair", "a", "b", "abs_r"] and len(chk) == 13
    assert ("act__rv_cmd_turns", "act__rv_pos_turns") in set(zip(chk.a, chk.b))
    assert chk.abs_r.between(0, 1).all()


def test_priority_file_loads():
    pr = SEL.load_priority()
    assert list(pr.columns) == ["channel", "rank", "exclude_reason"]
    assert not set(pr.channel) & set(D.MUST_KEEP)


# --- Task 4: CLI, report, plots, ADR draft -------------------------------------------------------
import re  # noqa: E402

from fridge_twin.obs_select.__main__ import main as obs_main  # noqa: E402


def _cli(tmp_path, df=None):
    ds = tmp_path / "ds"
    ds.mkdir()
    df = _frame() if df is None else df
    for c in ("obs__heat_ex_bottom_ohm", "obs__ann_plate_top_ohm"):
        df[c] = df["obs__heat_ex_top_ohm"] * (1.1 if "bottom" in c else 0.9) + RNG.normal(0, 30, len(df))
    df["obs__separator_return_slm"] = RNG.normal(10, 1, len(df))
    df.to_parquet(ds / "train.parquet")
    out = tmp_path / "out"
    assert obs_main(["--dataset", str(ds), "--out", str(out)]) == 0
    return out


def test_cli_end_to_end_synthetic(tmp_path):
    out = _cli(tmp_path)
    for f in ("selection.csv", "loadings.csv", "redundancy_checks.csv", "scree.png", "dendrogram.png",
              "report.md", "adr-0003-draft.md"):
        assert (out / f).exists(), f
    sel = pd.read_csv(out / "selection.csv")
    assert list(sel.columns) == COLS
    assert sel.set_index("channel").loc[[c for c in D.MUST_KEEP], "kept"].all()
    pc = re.compile(r"^PC\d+$")
    for f in ("selection.csv", "redundancy_checks.csv"):
        assert not any(pc.match(c) for c in pd.read_csv(out / f).columns)
    report = (out / "report.md").read_text()
    assert "components for 95 % variance" in report
    adr = (out / "adr-0003-draft.md").read_text()
    assert "ADR-0003" in adr and "never" in adr.lower()


def test_report_states_fridge100_saturation(tmp_path):
    df = _frame()
    df.loc[df.index[:50], "obs__fridge_100_torr"] = 125.2
    report = (_cli(tmp_path, df) / "report.md").read_text()
    m = re.search(r"Fridge/100 saturated \(at or above 125 Torr\): ([\d.]+) %", report)
    assert m and float(m.group(1)) > 0


def test_mostly_tied_linear_pair_clusters():
    """A valve closed 90 % of the time (pot noise at zero) is still redundant with its command."""
    n = 2000
    cmd = np.where(RNG.uniform(size=n) < 0.9, 0.0, RNG.uniform(0.5, 3, n))
    pos = cmd + RNG.normal(0, 0.002, n)
    X = pd.DataFrame({"cmd": cmd, "pos": pos})
    X = (X - X.mean()) / X.std(ddof=0)
    assert A.abs_corr(X).loc["cmd", "pos"] > 0.99
    assert A.cluster(A.abs_corr(X), 0.95)[0].nunique() == 1


# --- Final review fixes ---------------------------------------------------------------------------
def test_float_noise_constant_is_constant():
    df = _frame()
    df["obs__ann_plate_bar_ohm"] = 5051.7 + 1e-12 * RNG.normal(size=len(df))
    fit = D.build_fit_data(df)
    assert "obs__ann_plate_bar_ohm" in fit.constant and "obs__ann_plate_bar_ohm" not in fit.X


def test_missing_must_keep_raises():
    df = _frame().drop(columns=["obs__heat_ex_top_ohm"])
    with pytest.raises(ValueError, match="obs__heat_ex_top_ohm"):
        D.build_fit_data(df)


def test_report_lists_low_information_channels(tmp_path):
    df = _frame()
    stuck = np.full(len(df), -0.192)
    stuck[::10] = -0.5 + RNG.normal(0, 0.01, len(stuck[::10]))
    # a stuck gauge the priority list does not exclude (Main Return #2 itself is excluded since 2026-12-13)
    df["obs__return_manifold_psi"] = stuck
    report = (_cli(tmp_path, df) / "report.md").read_text()
    sec = report.split("## Low-information channels", 1)[1].split("\n## ", 1)[0]
    assert "obs__return_manifold_psi" in sec


def test_adr_states_fridge100_saturation(tmp_path):
    df = _frame()
    df.loc[df.index[:80], "obs__fridge_100_torr"] = 125.2
    adr = (_cli(tmp_path, df) / "adr-0003-draft.md").read_text()
    assert "saturat" in adr and "Fridge/1000" in adr


def test_both_fridge_gauges_kept(tmp_path):
    """Jay 2026-12-13: Fridge/100 and Fridge/1000 together cover the full temperature range."""
    assert {"obs__fridge_100_torr", "obs__fridge_1000_torr"} <= set(D.MUST_KEEP)
    df = _frame()
    df.loc[df.index[:80], "obs__fridge_100_torr"] = 125.2
    out = _cli(tmp_path, df)
    sel = pd.read_csv(out / "selection.csv").set_index("channel")
    assert sel.loc["obs__fridge_1000_torr", "kept"] and sel.loc["obs__fridge_100_torr", "kept"]
    adr = (out / "adr-0003-draft.md").read_text()
    assert "Decision for Jay" not in adr and "full range" in adr


# --- Correlation plots ----------------------------------------------------------------------------
def test_pc_channel_corr_matches_scores():
    """corr(channel, PC) from loadings x sqrt(eigenvalue) equals the correlation with the (test-only) scores."""
    f1, f2 = RNG.normal(size=(2, 800))
    X = pd.DataFrame({f"c{i}": f1 * (i + 1) + f2 * (3 - i) + RNG.normal(0, 0.5, 800) for i in range(4)})
    X = (X - X.mean()) / X.std(ddof=0)
    r = A.pca(X)
    pc = A.pc_channel_corr(r)
    scores = X.to_numpy() @ r.loadings.to_numpy()          # computed here only, to check the formula
    for j in range(2):
        for c in X.columns:
            assert np.isclose(pc.loc[c, f"PC{j + 1}"], np.corrcoef(X[c], scores[:, j])[0, 1], atol=1e-9)
    assert list(pc.columns) == [f"PC{i + 1}" for i in range(r.n95)]


def test_signed_corr_keeps_magnitude():
    a = RNG.normal(size=500)
    X = pd.DataFrame({"a": a, "neg": -np.exp(a), "b": RNG.normal(size=500)})
    s = A.signed_corr(X)
    assert s.loc["a", "neg"] < -0.99 and np.allclose(s.abs(), A.abs_corr(X))


def test_cli_writes_correlation_plots(tmp_path):
    out = _cli(tmp_path)
    assert (out / "correlation.png").exists() and (out / "pc_correlation.png").exists()
    assert "correlation.png" in (out / "report.md").read_text()


def test_main_return_2_is_excluded_in_the_shipped_priority_list():
    """Main Return #2 is pinned at its -0.192 psi limit in phase-1 minutes (ADR-0003 amendment, 2026-12-13)."""
    from fridge_twin.obs_select.select import load_priority
    pr = load_priority().set_index("channel")
    assert isinstance(pr.loc["obs__main_return_2_psi", "exclude_reason"], str)
    assert pr.loc["obs__main_return_2_psi", "exclude_reason"].strip()
