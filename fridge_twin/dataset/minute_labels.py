"""Turn #1's interval labels (fills, non-fills, boil-off, episodes, exclusions) into per-minute columns.

Every interval is closed ([start, end], both minutes included), the convention #1's tables use. Intervals of
one kind (episodes, fills, non-fills, boil-off) never share a minute; `_paint` raises if they do.

`lbl__mode` (`MODES`), first match wins:
    excluded     inside a quench, atmosphere or data-gap exclusion (`EXCLUDED_REASONS`): not normal operation
    boiloff      boil-off cooling
    vapour_cooling  a warm fridge cooled with vapour (valve cracked, no liquid) before a fill
    production   boosters on, or microwaves on (even with the pumps in hold: Jay, 2026-12-13)
    pump_off     pump stack off (e.g. the Jun 18 / Jun 20 LCW shutdowns)
    no_data      pump-stack state unknown
    hold         everything else
`no_fill`, `fragment` and `partial_fill` exclusions are hold-mode time that is not cut into an episode, so they
stay `hold`; `lbl__excluded_reason` says why each minute is outside an episode.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..labels.detect import Params
from ..labels.microwaves import in_production
from ..util import in_intervals, run_lengths

MODES = ("hold", "production", "boiloff", "vapour_cooling", "pump_off", "excluded", "no_data")
EXCLUDED_REASONS = ("quench", "atm_window", "data_gap")
# Source (ADR-0005, train split only): in L06+L07 the nose level is never flat for more than 5 min mid-range
# (CONT), and the probe's HOLD updates come ~30 min apart, so flat runs last up to ~29 min. Any window from 6 to
# 27 min gives the same labels; 10 leaves margin on both sides (a 30 min window would miss most HOLD runs).
STALE_MIN_MINUTES = 10


def _paint(out: pd.DataFrame, df: pd.DataFrame, cols: dict[str, str], overlap_ok: bool = False) -> None:
    """Write df[src] into out[dst] for the minutes of each closed interval [start, end] (rows in start order).

    Raises if two intervals share a minute, unless `overlap_ok` (then the later start wins)."""
    df = df.sort_values("start")
    if not overlap_ok and len(df) > 1:
        clash = df.start.iloc[1:].to_numpy() <= df.end.iloc[:-1].to_numpy()
        if clash.any():
            k = int(clash.argmax())
            ids = df.iloc[[k, k + 1], 0].tolist()
            raise ValueError(f"intervals {ids[0]} and {ids[1]} overlap (closed intervals must not share a minute)")
    for r in df.itertuples(index=False):
        sel = in_intervals(out.index, [r.start], [r.end])
        for src, dst in cols.items():
            out.loc[sel, dst] = getattr(r, src)


def minute_labels(index: pd.DatetimeIndex, lab, pump: pd.Series, microwaves: pd.Series | None = None) -> pd.DataFrame:
    out = pd.DataFrame(index=index)
    obj = ["lbl__episode_id", "lbl__episode_type", "lbl__fill_id", "lbl__fill_type", "lbl__non_fill_kind", "lbl__boiloff_id",
           "lbl__excluded_reason"]
    for c in obj:
        out[c] = pd.Series(None, index=index, dtype=object)
    out["lbl__fill_lhe_drawn_l"] = np.nan
    _paint(out, lab.episodes, {"episode_id": "lbl__episode_id", "episode_type": "lbl__episode_type"})
    _paint(out, lab.fills, {"fill_id": "lbl__fill_id", "type": "lbl__fill_type",
                            "operator_lhe_drawn_L": "lbl__fill_lhe_drawn_l"})
    _paint(out, lab.non_fills, {"kind": "lbl__non_fill_kind"})
    _paint(out, lab.boiloff, {"boiloff_id": "lbl__boiloff_id"})
    _paint(out, lab.exclusions, {"reason": "lbl__excluded_reason"}, overlap_ok=True)
    out["lbl__fill_lhe_drawn_l"] = out["lbl__fill_lhe_drawn_l"].astype(float)

    p = pump.reindex(index).fillna("no data")
    ex = lab.exclusions[lab.exclusions.reason.isin(EXCLUDED_REASONS)]
    excluded = in_intervals(index, ex.start, ex.end)
    out["lbl__mode"] = np.select(
        [excluded, out.lbl__boiloff_id.notna(), out.lbl__non_fill_kind.eq("vapour_cooling"), in_production(p, microwaves),
         p.eq("off"), p.eq("no data")],
        ["excluded", "boiloff", "vapour_cooling", "production", "pump_off", "no_data"], default="hold")
    return out


def nose_stale(nose: pd.Series, min_minutes: int = STALE_MIN_MINUTES) -> pd.Series:
    """True where the nose level repeats exactly for >= `min_minutes` while strictly between 0 and 100 %.

    In CONT a falling level changes every few minutes (~0.37 % steps; never flat > 5 min in L06+L07); in HOLD
    the probe updates about every 30 min. The CONT/HOLD mode is not logged, so this is inferred from the trace.
    See `STALE_MIN_MINUTES` and ADR-0005."""
    v = nose.to_numpy(float)
    change = np.r_[True, ~(np.abs(v[1:] - v[:-1]) <= 1e-6)]   # NaN counts as a change; tolerate float noise
    length = run_lengths(change)
    stale = (length >= min_minutes) & (v > 0) & (v < 100)
    return pd.Series(stale, index=nose.index)


# The coldest any resistor reads in L06-L08 (1-minute means, about 1 K): Heat-Ex Bottom ~1459 ohm,
# Ann-Plate Top ~1506 ohm. Heat-Ex Top reached 1707 ohm with the fridge near 23 Torr, colder than any sensor at
# 1 K: a sensor fault, not liquid (Confluence "How to identify the fridge LHe level": "sometimes, Heat-Ex Top also
# shows abnormal behavior"). The ECL #5863 upticks (26 Jun 2024, <= ~1250 ohm) stay below it. Jay, 2026-12-13.
HEAT_EX_TOP_FAULT_OHM = 1510.0


def heat_ex_top_fault(hx_top: pd.Series, limit: float = HEAT_EX_TOP_FAULT_OHM) -> pd.Series:
    """True where Heat-Ex Top reads above `limit`: colder than any resistor reads, so a faulty reading.
    Marked only; each twin decides how to treat it. False where the reading is missing."""
    return (hx_top > limit).fillna(False).astype(bool)


def nose_fault(nose: pd.Series, ap_top: pd.Series, p: Params = Params()) -> pd.Series:
    """True where the probe reads full (>= `full_nose_pct`) while Ann-Plate Top reads dry
    (< `nose_fault_ap_ohm`): a false 100 % (seen Jul 6-7 2024 in L08, Cernox 7 at 44-77 K). Same rule as #1;
    the threshold's source is train-only (see `Params.nose_fault_ap_ohm`, ADR-0005)."""
    ap = ap_top.reindex(nose.index)
    return (nose >= p.full_nose_pct) & (ap < p.nose_fault_ap_ohm)
