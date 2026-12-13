"""Turn #1's interval labels (fills, non-fills, boil-off, episodes, exclusions) into per-minute columns.

Interval ends are inclusive. Where intervals touch (one episode ends on the minute the next starts), the
later one wins. `lbl__mode` is the fridge's operating mode, priority boiloff > production (boosters on) >
pump_off > no_data > hold. #1's exclusions (production, quench, no fill, ...) say why a minute is outside an
episode, not a mode, so they go in `lbl__excluded_reason` only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _paint(out: pd.DataFrame, df: pd.DataFrame, cols: dict[str, str]) -> None:
    """Write df[src] into out[dst] for the minutes of each interval (rows in start order)."""
    for r in df.sort_values("start").itertuples(index=False):
        sel = (out.index >= r.start) & (out.index <= r.end)
        for src, dst in cols.items():
            out.loc[sel, dst] = getattr(r, src)


def minute_labels(index: pd.DatetimeIndex, lab, pump: pd.Series) -> pd.DataFrame:
    out = pd.DataFrame(index=index)
    obj = ["lbl__episode_id", "lbl__fill_id", "lbl__fill_type", "lbl__non_fill_kind", "lbl__boiloff_id",
           "lbl__excluded_reason"]
    for c in obj:
        out[c] = pd.Series(None, index=index, dtype=object)
    out["lbl__fill_lhe_drawn_l"] = np.nan
    _paint(out, lab.episodes, {"episode_id": "lbl__episode_id"})
    _paint(out, lab.fills, {"fill_id": "lbl__fill_id", "type": "lbl__fill_type",
                            "operator_lhe_drawn_L": "lbl__fill_lhe_drawn_l"})
    _paint(out, lab.non_fills, {"kind": "lbl__non_fill_kind"})
    _paint(out, lab.boiloff, {"boiloff_id": "lbl__boiloff_id"})
    _paint(out, lab.exclusions, {"reason": "lbl__excluded_reason"})
    out["lbl__fill_lhe_drawn_l"] = out["lbl__fill_lhe_drawn_l"].astype(float)

    p = pump.reindex(index).fillna("no data")
    out["lbl__mode"] = np.select(
        [out.lbl__boiloff_id.notna(), p.eq("boosters"), p.eq("off"), p.eq("no data")],
        ["boiloff", "production", "pump_off", "no_data"], default="hold")
    return out


def nose_stale(nose: pd.Series, min_minutes: int = 30) -> pd.Series:
    """True where the nose level repeats exactly for >= `min_minutes` while strictly between 0 and 100 %
    (a probe in HOLD repeats its last reading; its CONT/HOLD mode is not logged, so this is inferred)."""
    v = nose.to_numpy(float)
    change = np.r_[True, (v[1:] != v[:-1]) | np.isnan(v[1:])]
    run_id = np.cumsum(change)
    length = pd.Series(run_id).map(pd.Series(run_id).value_counts()).to_numpy()
    stale = (length >= min_minutes) & (v > 0) & (v < 100)
    return pd.Series(stale, index=nose.index)
