"""Synthetic 1-minute frames shaped like the fridge channels, for detector tests."""

from __future__ import annotations

import numpy as np
import pandas as pd

CENTRAL = "America/Chicago"


def hold_frame(start="2024-06-17 00:00", hours=6.0) -> pd.DataFrame:
    """Hold mode: valves shut, nose falling slowly, resistors dry-ish, separator 10 slm."""
    idx = pd.date_range(pd.Timestamp(start).tz_localize(CENTRAL), periods=int(hours * 60), freq="1min")
    n = len(idx)
    f = pd.DataFrame(index=idx)
    f["nose"] = np.linspace(50.0, 40.0, n)
    f["rv"] = 0.0
    f["bv"] = 0.0
    f["ap_top"] = 1150.0
    f["hx_bot"] = 1090.0
    f["hx_top"] = 1050.0
    f["sep_flow"] = 10.6
    f["mag_l"] = np.linspace(70.0, 64.0, n)   # magnet boil-off trend: -1 L/h
    f["p_fridge"] = 600.0
    f["pump"] = "backing"
    return f


def add_top_up(f: pd.DataFrame, start: str, minutes=18, turns=3.0, nose_from=31.0, draw_l=6.0,
               overshoot=False) -> pd.DataFrame:
    """A top-up like Jun 17 2024 01:23: run valve 3 turns, nose -> 100%, Heat-Ex Bottom wet."""
    s = pd.Timestamp(start).tz_localize(CENTRAL)
    e = s + pd.Timedelta(minutes=minutes - 1)
    win = f.loc[s:e].index
    f.loc[win, "rv"] = turns
    f.loc[win, "sep_flow"] = 20.6
    f.loc[win, "p_fridge"] = 12.0
    f.loc[win, "nose"] = np.minimum(100.0, np.linspace(nose_from, 130.0, len(win)))
    f.loc[win[-4:], "hx_bot"] = 1420.0
    f.loc[win, "ap_top"] = 1460.0
    if overshoot:
        f.loc[win[-2:], "hx_top"] = 1450.0
    after = f.index > e
    f.loc[after, "nose"] = np.maximum(100.0 - np.arange(after.sum()) * 0.2, 0)
    f.loc[after, "mag_l"] -= draw_l
    f.loc[f.index >= s, "mag_l"] -= 0  # draw happens during the fill only
    ramp = np.linspace(0, draw_l, len(win))
    f.loc[win, "mag_l"] -= ramp
    return f


def add_blip(f: pd.DataFrame, start: str, minutes=1, turns=0.9) -> pd.DataFrame:
    """Run valve opened for a minute with no liquid response."""
    s = pd.Timestamp(start).tz_localize(CENTRAL)
    f.loc[s:s + pd.Timedelta(minutes=minutes - 1), "rv"] = turns
    return f


def add_boiloff(f: pd.DataFrame, start: str, hours=3.0, then_refill=True) -> pd.DataFrame:
    """Boil-off cooling: nose dry, separator ~1 slm, run + bypass valves 3 turns for hours."""
    s = pd.Timestamp(start).tz_localize(CENTRAL)
    e = s + pd.Timedelta(hours=hours) - pd.Timedelta(minutes=1)
    f.loc[s - pd.Timedelta(hours=1):, "nose"] = 0.0
    f.loc[s - pd.Timedelta(hours=1):, "ap_top"] = 1030.0
    f.loc[s - pd.Timedelta(hours=1):, "hx_bot"] = 1028.0
    f.loc[s:e, ["rv", "bv"]] = 3.0
    f.loc[s:e, "sep_flow"] = 1.2
    f.loc[s:e, "p_fridge"] = 5.0
    if then_refill:
        r0 = e + pd.Timedelta(minutes=1)
        r1 = r0 + pd.Timedelta(minutes=19)
        win = f.loc[r0:r1].index
        f.loc[win, ["rv", "bv"]] = 3.0
        f.loc[win, "sep_flow"] = 20.6
        f.loc[win, "nose"] = np.minimum(100.0, np.linspace(0, 140, len(win)))
        f.loc[win, "ap_top"] = 1450.0
        f.loc[win[-3:], "hx_bot"] = 1420.0
        f.loc[win[-2:], "hx_top"] = 1420.0
        f.loc[f.index > r1, "nose"] = 100.0
    return f
