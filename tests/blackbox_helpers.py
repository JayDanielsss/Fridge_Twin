"""Dataset-shaped synthetic episodes for the black-box twin tests (#7)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from fridge_twin.env import Episode

from .test_env import frame


def bb_frame(n=240, episode_id="E901", load="L06", start="2024-06-17 00:00", fill_at=None, fill_len=18,
             fill_type="top_up", draw_l=6.0, boiloff_at=None, boiloff_len=60, seed=0) -> pd.DataFrame:
    """A hold episode with optional fill and boil-off: nose falls, a fill opens the run valve and raises it."""
    rng = np.random.default_rng(seed)
    f = frame(n=n)
    f.index = pd.date_range(pd.Timestamp(start).tz_localize("America/Chicago"), periods=n, freq="1min", name="t")
    f["obs__nose_lhe_pct"] = np.clip(np.linspace(80.0, 40.0, n) + rng.normal(0, 0.2, n), 0, 100)
    f["obs__fridge_1000_torr"] = f["obs__fridge_100_torr"] = 3.0 + rng.normal(0, 0.01, n)
    f["obs__ivc_torr"] = 1e-6
    f["obs__main_return_slm"] = 5.0 + rng.normal(0, 0.05, n)
    for c in ("act__rv_cmd_turns", "act__bv_cmd_turns", "act__rv_pos_turns", "act__bv_pos_turns",
              "act__gvb_pos_turns"):
        f[c] = 0.0
    f["act__gvb_pos_turns"] = 0.237
    f["act__sep_setpoint_slm"] = 10.0
    f["lbl__mode"] = "hold"
    f["lbl__fill_id"] = pd.Series([None] * n, index=f.index, dtype=object)
    f["lbl__fill_type"] = pd.Series([None] * n, index=f.index, dtype=object)
    f["lbl__fill_lhe_drawn_l"] = np.nan
    for c in ("nose_lhe_pct_high", "nose_lhe_pct_low", "fridge_100_torr_high", "separator_return_torr_high",
              "magret_bypass_return_slm_high", "magnet_return_torr_high"):
        f[f"lbl__sat_{c}"] = False
    if boiloff_at is not None:
        sl = slice(boiloff_at, boiloff_at + boiloff_len)
        f.iloc[sl, f.columns.get_loc("lbl__mode")] = "boiloff"
        f.iloc[sl, f.columns.get_loc("obs__nose_lhe_pct")] = 0.0
        f.iloc[sl, f.columns.get_loc("lbl__sat_nose_lhe_pct_low")] = True
    if fill_at is not None:
        sl = slice(fill_at, fill_at + fill_len)
        for c in ("act__rv_cmd_turns", "act__rv_pos_turns"):
            f.iloc[sl, f.columns.get_loc(c)] = 3.0
        if fill_type == "cold_fill":
            for c in ("act__bv_cmd_turns", "act__bv_pos_turns"):
                f.iloc[sl, f.columns.get_loc(c)] = 3.0
        f.iloc[sl, f.columns.get_loc("act__sep_setpoint_slm")] = 20.0
        f.iloc[sl, f.columns.get_loc("obs__nose_lhe_pct")] = np.linspace(40, 100, fill_len)
        f.iloc[fill_at + fill_len:, f.columns.get_loc("obs__nose_lhe_pct")] = 100.0
        f.iloc[fill_at + fill_len:, f.columns.get_loc("lbl__sat_nose_lhe_pct_high")] = True
        f.iloc[sl, f.columns.get_loc("lbl__fill_id")] = f"F{episode_id[1:]}"
        f.iloc[sl, f.columns.get_loc("lbl__fill_type")] = fill_type
        f.iloc[sl, f.columns.get_loc("lbl__fill_lhe_drawn_l")] = draw_l
    f["lbl__episode_id"] = episode_id
    f["lbl__split"] = "train"
    f["ctx__load"] = load
    return f


def bb_episode(**kw) -> Episode:
    f = bb_frame(**kw)
    return Episode(f["lbl__episode_id"].iat[0], f, top_cup="NH3", load=f["ctx__load"].iat[0])


def bb_dataset(tmp_path, n_episodes=5, n=200):
    """A train.parquet of small episodes: hold, top-ups, a cold fill and a boil-off."""
    frames, start = [], pd.Timestamp("2024-06-06 00:00")
    for i in range(n_episodes):
        kw = {"fill_at": int(n * 0.6)} if i % 2 == 0 else {}
        if i == 1:
            kw = {"fill_at": n // 2, "fill_type": "cold_fill", "boiloff_at": 10, "boiloff_len": n // 2 - 20}
        frames.append(bb_frame(n=n, episode_id=f"E{901 + i}", load="L06" if i < 2 else "L07",
                               start=str(start + pd.Timedelta(days=i)), seed=i, **kw))
    d = pd.concat(frames)
    tmp_path.mkdir(parents=True, exist_ok=True)
    d.to_parquet(tmp_path / "train.parquet")
    return tmp_path
