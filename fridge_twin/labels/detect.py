"""Detect fills, non-fill valve openings and boil-off cooling in a 1-minute frame.

Input frame (tz-aware 1-minute index, every minute present):
    rv, bv          measured run / bypass valve positions (turns; RV Pot, BV Pot)
    nose            nose LHe level (%)
    ap_top, hx_bot, hx_top   fridge resistors (ohm; higher = colder, highest when liquid covers them)
    sep_flow        separator return flow (slm)
    p_fridge, p100  fridge pressure, Fridge/1000 and Fridge/100 (Torr), for the bath temperature; p100 optional
    pump            pump-stack state (backing / boosters / off / no data), optional
    microwaves      microwaves on (bool, from the splitter temperature), optional

Rules (thresholds in `Params`):
1. A minute is **open** when max(run, bypass) > `open_turns`.
2. **Boil-off cooling**: valve >= `boiloff_valve_turns` with the separator below `boiloff_sep_slm`,
   sustained for `boiloff_min_minutes` (gaps up to `boiloff_merge_gap_min` bridged). A mode, not a fill.
3. In production (boosters on, or microwaves on: `microwaves.in_production`), only openings >= `production_fill_turns` are fill candidates;
   the rest is the continuous production feed.
4. Each remaining open run (gaps up to `merge_gap_min` bridged) is a candidate. It is a **fill** if
   liquid arrived: the nose rose by `arrival_nose_rise` %, or Heat-Ex Bottom rose by
   `arrival_hxbot_rise` ohm *and* read wet (the resistors also move with fridge pressure
   when the GV bypass opens, so a rise alone is not liquid). Otherwise it is a **blip** (<= `blip_max_minutes`) or a **stall**.
5. A fill starting from a dry nose (<= `dry_nose_pct`) is a **cold fill**, otherwise a **top-up**.
   Target reached: Heat-Ex Top / Heat-Ex Bottom reading wet by `settle_min` after the close.
   **Wet**: Heat-Ex Bottom at or above its bath-temperature threshold (`wet.py`: ~1426 ohm at 1.1 K down to
   ~1253 ohm at 4.1 K, train-only fit); Heat-Ex Top, which has no such table, at or above `wet_ohm`.
   `wet_ohm` is also Heat-Ex Bottom's threshold for minutes with no bath temperature.
   A top-up reaching Heat-Ex Top is an **overfill** (liquid past Heat-Ex Bottom is only seen when it reaches
   Heat-Ex Top, the next sensor up); a cold fill reaching it is by design.
6. **Vapour cooling** (a mode, not part of the fill; Jay, 2026-12-13): a fill whose opening starts from a dry nose
   (<= `dry_nose_pct`) with the valve below `feed_max_turns` for at least `vapour_min_minutes` with no liquid, then opens wide (run or
   bypass >= `feed_max_turns`) and the liquid arrives, is split. The fill starts at the last time the valve
   opened wide before the liquid arrived; the time before is a `vapour_cooling` non-fill. Example: Jun 6 2024,
   run valve cracked 09:04-20:10 to cool a warm, empty fridge ("just kept cold with vapours", ECL #5427),
   then the bypass opened and the nose filled in ~14 min.
7. **Production kick** (excluded from fills for now): in production, with the nose full and the valve
   already open on the continuous feed, the run valve is kicked up for <= `kick_max_minutes` (bypass
   below `kick_max_bypass_turns`), usually right after Heat-Ex Bottom goes dry. It is a non-fill even
   though Heat-Ex Bottom comes back wet (e.g. Jun 13 2024 16:50 and 17:25).

The nose probe sometimes reads 100% while the resistors say the fridge is dry (e.g. Jul 6-7 2024):
readings >= `full_nose_pct` with Ann-Plate Top below `nose_fault_ap_ohm` are treated as invalid.
Source of the threshold, train split only (ADR-0005): with the nose dry, Ann-Plate Top reads 1017-1050 ohm
(L06 Jun 5-6 pumped empty, median 1019; L07 Jun 14-15 boil-off, median 1048); with the nose reading full it
never reads below 1109 ohm in L06+L07. 1080 ohm sits between the two.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..util import MIN, runs  # noqa: F401  (runs re-exported for callers of detect)
from .microwaves import in_production
from .wet import bath_t, hx_bot_threshold


@dataclass(frozen=True)
class Params:
    open_turns: float = 0.1
    merge_gap_min: int = 3
    boiloff_valve_turns: float = 0.9
    boiloff_sep_slm: float = 3.0
    boiloff_min_minutes: int = 45
    boiloff_merge_gap_min: int = 60
    full_nose_pct: float = 99.0
    feed_max_turns: float = 1.0
    production_fill_turns: float = 1.4
    arrival_nose_rise: float = 5.0
    arrival_hxbot_rise: float = 50.0
    blip_max_minutes: int = 3
    dry_nose_pct: float = 5.0
    wet_ohm: float = 1400.0               # Heat-Ex Top wet; Heat-Ex Bottom only when bath T is unknown (wet.py)
    settle_min: int = 10
    nose_fault_ap_ohm: float = 1080.0     # between dry (<= 1050) and full (>= 1109) in L06+L07; see module doc
    dry_search_h: float = 6.0
    next_fill_search_h: float = 12.0
    kick_max_minutes: int = 3
    kick_max_bypass_turns: float = 0.5
    kick_feed_lookback_min: int = 10      # the feed must be open from this many minutes before a kick ...
    kick_feed_skip_min: int = 2           # ... up to this many (the median over that window)
    short_fill_min: int = 5               # flags short_fill below this duration ...
    long_fill_min: int = 120              # ... and long_fill above this one
    boiloff_dry_pct: float = 1.0          # the nose counts as dry (for a boil-off's dry spell) at or below this
    boiloff_dry_merge_min: int = 10       # dry spells this close are one
    vapour_min_minutes: int = 60          # a slow, liquid-free lead-in at least this long is vapour cooling


@dataclass
class Detection:
    fills: pd.DataFrame
    non_fills: pd.DataFrame
    boiloff: pd.DataFrame
    minute_mode: pd.Series = field(repr=False)   # per minute: closed / fill / boiloff / vapour_cooling / production_feed / non_fill


FILL_COLUMNS = ["start", "end", "type", "mode", "duration_min", "nose_start_pct", "nose_end_pct",
                "max_run_turns", "max_bypass_turns", "reached_target", "overfill", "flags"]
NON_FILL_COLUMNS = ["start", "end", "kind", "mode", "duration_min", "max_run_turns",
                    "max_bypass_turns", "nose_start_pct", "nose_end_pct", "reason"]
BOILOFF_COLUMNS = ["start", "end", "duration_h", "nose_dry_start", "nose_dry_end", "next_fill_at",
                   "min_sep_slm", "max_run_turns", "max_bypass_turns", "flags"]


# --------------------------------------------------------------------------- run helpers

def bridge(intervals, gap_min: int):
    """Merge intervals whose gap is at most `gap_min` minutes."""
    out: list[list[pd.Timestamp]] = []
    for a, b in intervals:
        if out and (a - out[-1][1]) <= (gap_min + 1) * MIN:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def _span(f: pd.DataFrame, a, b) -> pd.DataFrame:
    return f.loc[a:b]


def _turns(s: pd.Series) -> float:
    """Largest valve position in turns (the pots read a little below 0 when shut)."""
    return round(max(float(s.max()), 0.0), 2)


def _pct(v) -> str:
    return "?" if pd.isna(v) else f"{v:.0f}"


def _first(s: pd.Series, default=np.nan):
    s = s.dropna()
    return s.iloc[0] if len(s) else default


# --------------------------------------------------------------------------- signals

def valid_nose(f: pd.DataFrame, p: Params) -> pd.Series:
    nose = f["nose"].clip(lower=0.0, upper=100.0)
    fault = (f["nose"] >= p.full_nose_pct) & (f["ap_top"] < p.nose_fault_ap_ohm)
    return nose.mask(fault)


def detect(f: pd.DataFrame, p: Params = Params()) -> Detection:
    f = f.copy()
    if "pump" not in f:
        f["pump"] = "backing"
    # Heat-Ex Bottom minus its wet threshold at this minute's bath temperature (>= 0 is wet)
    f["hx_bot_wet_margin"] = f["hx_bot"] - hx_bot_threshold(bath_t(f), p.wet_ohm)
    valve = pd.concat([f["rv"].clip(lower=0), f["bv"].clip(lower=0)], axis=1).max(axis=1).fillna(0.0)
    nose = valid_nose(f, p)
    production = in_production(f["pump"], f.get("microwaves"))

    # boil-off cooling
    bo_raw = (valve >= p.boiloff_valve_turns) & (f["sep_flow"] < p.boiloff_sep_slm)
    bo_ivs = [(a, b) for a, b in bridge(runs(bo_raw), p.boiloff_merge_gap_min)
              if (b - a) / MIN + 1 >= p.boiloff_min_minutes]
    boiloff = pd.Series(False, index=f.index)
    for a, b in bo_ivs:
        boiloff.loc[a:b] = True

    open_ = valve > p.open_turns
    candidate = open_ & ~boiloff & (~production | (valve >= p.production_fill_turns))
    feed = open_ & ~boiloff & ~candidate

    mode = pd.Series("closed", index=f.index, dtype=object)
    mode[boiloff] = "boiloff"
    mode[feed] = "production_feed"

    fills, non_fills = [], []
    for a, b in bridge(runs(candidate), p.merge_gap_min):
        row = _describe(f, nose, a, b, p)
        nose_rise, hxbot_rise = row.pop("nose_rise"), row.pop("hxbot_rise")
        dur, top = row["duration_min"], max(row["max_run_turns"], row["max_bypass_turns"])
        full = pd.notna(row["nose_start_pct"]) and row["nose_start_pct"] >= p.full_nose_pct
        on_feed = float(valve.loc[a - p.kick_feed_lookback_min * MIN:a - p.kick_feed_skip_min * MIN].median()) > p.open_turns
        if (row["mode"] == "production" and full and on_feed and dur <= p.kick_max_minutes
                and row["max_bypass_turns"] < p.kick_max_bypass_turns):
            kind, reason = "production_kick", (
                f"production kick: run valve up to {row['max_run_turns']:.1f} turns for {dur} min on top of the "
                "continuous feed, nose already full (excluded from fills for now)")
        elif full and top < p.feed_max_turns and dur > p.blip_max_minutes:
            kind, reason = "feed", (f"continuous feed: valve at most {top:.2f} turns for {dur} min "
                                    "with the nose already full (no fill target)")
        elif nose_rise >= p.arrival_nose_rise or hxbot_rise >= p.arrival_hxbot_rise:
            c = _vapour_cooling_end(f, nose, valve, a, b, p)
            if c is not None:
                v = _span(f, a, c - MIN)
                non_fills.append(dict(
                    start=a, end=c - MIN, kind="vapour_cooling", mode=row["mode"],
                    duration_min=int((c - a) / MIN), max_run_turns=_turns(v.rv), max_bypass_turns=_turns(v.bv),
                    nose_start_pct=row["nose_start_pct"], nose_end_pct=_first(nose.loc[a:c - MIN][::-1]),
                    reason=(f"vapour cooling: valve at most {max(_turns(v.rv), _turns(v.bv)):.2f} turns for "
                            f"{int((c - a) / MIN)} min with no liquid, before the valve opened wide at {c:%H:%M} "
                            "and the fill began")))
                mode.loc[a:c - MIN] = "vapour_cooling"
                row = _describe(f, nose, c, b, p)
                row.pop("nose_rise"), row.pop("hxbot_rise")
                a = c
            mode.loc[a:b] = "fill"
            fills.append(row)
            continue
        elif dur <= p.blip_max_minutes:
            kind, reason = "blip", f"blip: valve open {dur} min, no liquid response"
        elif full:
            kind, reason = "no_response", (
                f"valve open {dur} min (max {row['max_run_turns']:.1f} run / {row['max_bypass_turns']:.1f} "
                "bypass turns) with the nose already full; Heat-Ex Bottom never wet")
        else:
            kind, reason = "stall", (
                f"fill stall: valve open {dur} min (max {row['max_run_turns']:.1f} run / "
                f"{row['max_bypass_turns']:.1f} bypass turns) but no liquid arrived (nose "
                f"{_pct(row['nose_start_pct'])} -> {_pct(row['nose_end_pct'])}%, Heat-Ex Bottom not wet)")
        near_bo = [(s0, e0) for s0, e0 in bo_ivs
                   if a - p.boiloff_merge_gap_min * MIN <= e0 and b + p.boiloff_merge_gap_min * MIN >= s0]
        if near_bo and kind not in ("feed", "production_kick"):
            kind = "boiloff_transition"
            reason = (f"valve open {dur} min next to boil-off cooling "
                      f"({near_bo[0][0]:%m-%d %H:%M}-{near_bo[0][1]:%H:%M}) with no liquid: entry/exit of that mode")
        mode.loc[a:b] = "non_fill"
        non_fills.append({k: row[k] for k in NON_FILL_COLUMNS if k in row} | dict(kind=kind, reason=reason))

    # bridge short gaps in the feed, but never across a candidate opening (a kick, blip or fill inside the
    # feed keeps its own interval, so no minute is in two events)
    feed_bridged = pd.Series(False, index=f.index)
    for a, b in bridge(runs(feed), p.merge_gap_min):
        feed_bridged.loc[a:b] = True
    for a, b in runs(feed_bridged & ~candidate):
        x = _span(f, a, b)
        non_fills.append(dict(start=a, end=b, kind="production_feed", mode="production",
                              duration_min=int((b - a) / MIN) + 1,
                              max_run_turns=_turns(x.rv), max_bypass_turns=_turns(x.bv),
                              nose_start_pct=_first(nose.loc[a:b]), nose_end_pct=_first(nose.loc[a:b][::-1]),
                              reason="production continuous feed (boosters on, valve below "
                                     f"{p.production_fill_turns} turns)"))

    fills_df = pd.DataFrame(fills, columns=FILL_COLUMNS)
    nf_df = pd.DataFrame(non_fills, columns=NON_FILL_COLUMNS).sort_values("start").reset_index(drop=True)
    bo_df = _boiloff_table(f, nose, bo_ivs, fills_df, p)
    return Detection(fills_df, nf_df, bo_df, mode)


def _vapour_cooling_end(f: pd.DataFrame, nose: pd.Series, valve: pd.Series, a, b, p: Params):
    """Start of the real fill inside the opening [a, b] if it began with vapour cooling (rule 6), else None."""
    n0 = nose.loc[a - 3 * MIN:a + MIN].min()
    if pd.notna(n0) and n0 > p.dry_nose_pct:
        return None   # liquid already in the nose: a slow feed, not cooling an empty fridge
    n0 = 0.0 if pd.isna(n0) else n0
    hb0 = f["hx_bot"].loc[a - 2 * MIN:a].median()
    x = f.loc[a:b]
    liquid = (nose.loc[a:b] >= n0 + p.arrival_nose_rise) | (
        (x["hx_bot_wet_margin"] >= 0) & (x["hx_bot"] - hb0 >= p.arrival_hxbot_rise))
    if not liquid.any():
        return None
    arrival = liquid.idxmax()
    wide = valve.loc[a:arrival] >= p.feed_max_turns
    ups = wide.index[wide & ~wide.shift(1, fill_value=False)]
    if not len(ups):
        return None
    c = ups[-1]
    if (c - a) / MIN < p.vapour_min_minutes:
        return None
    return c


def _describe(f: pd.DataFrame, nose: pd.Series, a, b, p: Params) -> dict:
    x = _span(f, a, b)
    dur = int((b - a) / MIN) + 1
    n0 = nose.loc[a - 3 * MIN:a + MIN].min()
    n1 = nose.loc[b - 2 * MIN:b + 2 * MIN].max()
    flags = []
    if pd.isna(n0):
        flags.append("nose_probe_implausible_at_start")
    if pd.isna(n1):
        flags.append("nose_probe_implausible_at_end")
    hb0 = f["hx_bot"].loc[a - 2 * MIN:a].median()
    hb_max = f["hx_bot"].loc[a:b + 5 * MIN].max()
    hb_reached_wet = f["hx_bot_wet_margin"].loc[a:b + 5 * MIN].max() >= 0
    after = f.loc[a:b + p.settle_min * MIN]
    ht0 = f["hx_top"].loc[a - 2 * MIN:a].median()
    ht_wet = after["hx_top"].max() >= p.wet_ohm
    hb_wet = after["hx_bot_wet_margin"].max() >= 0
    if ht_wet and ht0 >= p.wet_ohm:
        flags.append("heatex_top_wet_before_fill")
    if (n0 if pd.notna(n0) else 0) >= p.full_nose_pct:
        flags.append("nose_at_100_before_fill")
    dry_start = (pd.isna(n0) and f["ap_top"].loc[a - 3 * MIN:a].median() < p.nose_fault_ap_ohm) or \
                (pd.notna(n0) and n0 <= p.dry_nose_pct)
    ftype = "cold_fill" if dry_start else "top_up"
    target = ("heatex_top" if ht_wet else "heatex_bottom" if hb_wet else
              "nose_100" if (pd.notna(n1) and n1 >= p.full_nose_pct) else "none")
    in_prod = in_production(f["pump"], f.get("microwaves")).loc[a:b].mean() > 0.5
    if in_prod:
        flags.append("production_mode")
    if dur < p.short_fill_min:
        flags.append("short_fill")
    if dur > p.long_fill_min:
        flags.append("long_fill")
    if max(x.rv.max(), x.bv.max()) < p.feed_max_turns:
        flags.append("slow_feed_below_1_turn")
    return dict(start=a, end=b, type=ftype, mode="production" if in_prod else "hold",
                duration_min=dur,
                nose_start_pct=round(float(n0), 1) if pd.notna(n0) else np.nan,
                nose_end_pct=round(float(n1), 1) if pd.notna(n1) else np.nan,
                max_run_turns=_turns(x.rv), max_bypass_turns=_turns(x.bv),
                reached_target=target, overfill=bool(ftype == "top_up" and target == "heatex_top"),
                flags=";".join(flags),
                nose_rise=(n1 if pd.notna(n1) else 0) - (n0 if pd.notna(n0) else 0),
                hxbot_rise=(hb_max - hb0) if pd.notna(hb0) and pd.notna(hb_max) and hb_reached_wet
                else 0.0)


def _boiloff_table(f, nose, bo_ivs, fills: pd.DataFrame, p: Params) -> pd.DataFrame:
    dry = (nose.isna() & (f["ap_top"] < p.nose_fault_ap_ohm)) | (nose <= p.boiloff_dry_pct)
    dry_runs = bridge(runs(dry), p.boiloff_dry_merge_min)
    rows = []
    for a, b in bo_ivs:
        x = _span(f, a, b)
        lo = a - pd.Timedelta(hours=p.dry_search_h)
        near = [(s, e) for s, e in dry_runs if s <= b and e >= lo]   # dry spells overlapping [lo, b]
        next_fill = fills[(fills.start >= a) & (fills.start <= b + pd.Timedelta(hours=p.next_fill_search_h))]
        flags = []
        if not near:
            flags.append("nose_never_dry")
            next_fill = next_fill.iloc[:0]
        rows.append(dict(start=a, end=b, duration_h=round(((b - a) / MIN + 1) / 60, 2),
                         nose_dry_start=near[0][0] if near else pd.NaT,
                         nose_dry_end=(near[-1][1] + MIN) if near else pd.NaT,
                         next_fill_at=next_fill.start.iloc[0] if len(next_fill) else pd.NaT,
                         min_sep_slm=round(float(x.sep_flow.min()), 1),
                         max_run_turns=_turns(x.rv), max_bypass_turns=_turns(x.bv),
                         flags=";".join(flags)))
    return pd.DataFrame(rows, columns=BOILOFF_COLUMNS)
