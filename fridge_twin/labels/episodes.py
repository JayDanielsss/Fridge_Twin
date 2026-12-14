"""Cut training episodes from the hold-mode / boil-off-cooling time inside each target load.

Excluded (each listed with its reason, clipped to the load):
    production       boosters on or microwaves on (production mode; phase 2), except during boil-off cooling and the fill
                     straight after it (boil-off beats production, as in `lbl__mode`)
    pump_stack_off   pump stack off (e.g. the LCW shutdowns Jun 18 and Jun 20)
    no_pump_data     pump-stack state unknown
    atm_window       fridge at (nearly) 1 atm (Fridge/1000 >= `atm_torr`; load/unload, R08)
    quench           a magnet quench, from `quenches.csv`, for `soft_quench_h` / `hard_quench_h`
    data_gap         valve or nose reading missing for >= `gap_min` minutes
    partial_fill     the part of a fill cut off by one of the above (an episode never opens or closes mid-fill)
    no_fill          an allowed stretch with neither a hold-mode fill nor boil-off cooling in it
    fragment         an allowed stretch shorter than `min_episode_h`

The allowed stretches left over are split into episodes of about `min_episode_h`..`max_episode_h`,
always at the end of a fill, so each episode starts with a full nose and contains the level falling,
the decision to fill and the fill. A piece left without a fill is merged back into the one before.
Because a cut must leave a fill in the rest, an episode can run past `max_episode_h`; `over_max_reason`
then lists its fill ends.

`episode_type`: `hold` (hold-mode fills), `hold+boiloff` (also boil-off cooling), or `boiloff`: a stretch
with boil-off cooling but no hold-mode fill (e.g. B04, Jul 7 2024: the nose runs dry, boil-off cooling,
then the cold fill that ends it). A boil-off episode is one recovery: it is not split.
Intervals are closed ([start, end], both minutes included) and never share a minute: an episode cut at a
fill ends on the fill's last minute, and the next one starts on the minute after it.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..util import CENTRAL, MIN, runs
from .detect import bridge
from .microwaves import in_production
QUENCHES_CSV = Path(__file__).with_name("quenches.csv")
EPISODE_COLUMNS = ["episode_id", "load", "start", "end", "duration_h", "episode_type", "n_fills", "fill_ids",
                   "boiloff_ids", "over_max_reason"]
EXCLUSION_COLUMNS = ["load", "start", "end", "duration_h", "reason", "detail"]


@dataclass(frozen=True)
class EpisodeParams:
    min_episode_h: float = 12.0
    max_episode_h: float = 24.0
    min_stretch_h: float = 2.0
    atm_torr: float = 730.0          # near 1 atm (760 Torr): Fridge/1000 peaks at 758.7 Torr in L06-L08
    soft_quench_h: float = 2.0
    hard_quench_h: float = 6.0
    gap_min: int = 10
    merge_min: int = 5
    min_fragment_listed_min: int = 30    # a too-short stretch with no fill is listed only from this long


def load_quenches(path: Path = QUENCHES_CSV) -> pd.DataFrame:
    q = pd.read_csv(path)
    q["time_central"] = pd.to_datetime(q.time_central).dt.tz_localize(CENTRAL)
    return q


def split_stretch(start, end, fill_ends, p: EpisodeParams) -> list[tuple]:
    """Split [start, end] at fill ends into pieces of min..max hours (see module doc).

    Pieces are closed intervals that never share a minute: a piece cut at a fill end `t` is (.., t) and the
    next one starts at t + 1 min."""
    ends = sorted(t for t in fill_ends if start < t < end)
    lo_h, hi_h = pd.Timedelta(hours=p.min_episode_h), pd.Timedelta(hours=p.max_episode_h)
    pieces, cur = [], start
    while end - cur > hi_h:
        window = [t for t in ends if cur + lo_h <= t <= cur + hi_h]
        keeps_fill = [t for t in window if any(u > t for u in ends)]   # leave a fill for the rest
        later = [t for t in ends if t > cur + hi_h]
        if keeps_fill:
            cut = keeps_fill[-1]
        elif window:
            cut = window[-1]
        elif later:
            cut = later[0]
        else:
            break
        pieces.append((cur, cut))
        cur = cut + MIN
    pieces.append((cur, end))
    # a piece with no fill ending inside it is merged into the piece before
    merged: list[tuple] = []
    for a, b in pieces:
        has_fill = any(a <= t <= b for t in ends)
        if merged and not has_fill:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    return merged


def _hours(a, b) -> float:
    return round(((b - a) / MIN + 1) / 60, 2)


def _boiloff_minutes(index: pd.DatetimeIndex, boiloff: pd.DataFrame, fills: pd.DataFrame,
                     p: EpisodeParams) -> pd.Series:
    """Boil-off cooling minutes, plus a fill that starts within `merge_min` of a boil-off interval's end
    (the fill that ends the recovery)."""
    m = pd.Series(False, index=index)
    for r in boiloff.itertuples():
        m.loc[r.start:r.end] = True
        if len(fills):
            nxt = fills[(fills.start > r.end) & (fills.start <= r.end + (p.merge_min + 1) * MIN)]
            for x in nxt.itertuples():
                m.loc[x.start:x.end] = True
    return m


def _reason_masks(f: pd.DataFrame, load_start, load_end, quenches: pd.DataFrame, p: EpisodeParams,
                  boiloff_minutes: pd.Series | None = None):
    pump = f["pump"].fillna("no data")
    bo = boiloff_minutes.reindex(f.index, fill_value=False) if boiloff_minutes is not None else False
    masks = {
        "production": (in_production(pump, f.get("microwaves")) & ~bo, "boosters on or microwaves on"),
        "pump_stack_off": (pump == "off", "pump stack off"),
        "no_pump_data": (pump == "no data", "pump-stack state unknown"),
        "atm_window": (f["p_fridge"] >= p.atm_torr, f"Fridge/1000 >= {p.atm_torr:.0f} Torr"),
    }
    q = pd.Series(False, index=f.index)
    q_detail = []
    for _, r in quenches.iterrows():
        hours = p.hard_quench_h if r.kind == "hard" else p.soft_quench_h
        a, b = r.time_central, r.time_central + pd.Timedelta(hours=hours) - MIN
        if b >= load_start and a <= load_end:
            q.loc[a:b] = True
            q_detail.append(f"{r.kind} quench {a:%m-%d %H:%M} ({r.source}), +{hours:g} h")
    masks["quench"] = (q, "; ".join(q_detail))
    missing = f["rv"].isna() | f["nose"].isna()
    gap = pd.Series(False, index=f.index)
    for a, b in runs(missing):
        if (b - a) / MIN + 1 >= p.gap_min:
            gap.loc[a:b] = True
    masks["data_gap"] = (gap, f"valve or nose reading missing >= {p.gap_min} min")
    return masks


def cut_episodes(f: pd.DataFrame, loads: pd.DataFrame, fills: pd.DataFrame, boiloff: pd.DataFrame,
                 quenches: pd.DataFrame, p: EpisodeParams = EpisodeParams()):
    """Return (episodes, exclusions). `fills` needs fill_id, start, end, mode; only hold fills are cut at."""
    ep_rows, ex_rows = [], []
    hold_fills = fills[fills["mode"] == "hold"] if len(fills) else fills
    n = 0
    for _, ld in loads.iterrows():
        lf = f.loc[ld.start:ld.end]
        excluded = pd.Series(False, index=lf.index)
        bo_min = _boiloff_minutes(lf.index, boiloff, fills, p)
        for reason, (mask, detail) in _reason_masks(lf, ld.start, ld.end, quenches, p, bo_min).items():
            mask = mask.reindex(lf.index, fill_value=False)
            excluded |= mask
            for a, b in bridge(runs(mask), p.merge_min):
                ex_rows.append(dict(load=ld.load_id, start=a, end=b, duration_h=_hours(a, b),
                                    reason=reason, detail=_detail(reason, detail, a)))
        for a, b in runs(~excluded):
            a, b = _trim_to_whole_fills(a, b, fills, ld.load_id, ex_rows)
            if a > b:
                continue
            in_stretch = hold_fills[(hold_fills.start >= a) & (hold_fills.end <= b)]
            has_bo = bool(bo_min.loc[a:b].any())
            if (b - a) < pd.Timedelta(hours=p.min_stretch_h):
                if len(in_stretch) or (b - a) >= p.min_fragment_listed_min * MIN:
                    ex_rows.append(dict(load=ld.load_id, start=a, end=b, duration_h=_hours(a, b),
                                        reason="fragment",
                                        detail=f"allowed stretch shorter than {p.min_stretch_h:g} h"
                                               + (f" (fills {', '.join(in_stretch.fill_id)})" if len(in_stretch) else "")))
                continue
            if in_stretch.empty and not has_bo:
                ex_rows.append(dict(load=ld.load_id, start=a, end=b, duration_h=_hours(a, b),
                                    reason="no_fill", detail="allowed stretch with no hold-mode fill or boil-off"))
                continue
            pieces = split_stretch(a, b, list(in_stretch.end), p) if len(in_stretch) else [(a, b)]
            for s, e in pieces:
                these = fills[(fills.start >= s) & (fills.start <= e)] if len(fills) else fills
                bos = boiloff[(boiloff.start <= e) & (boiloff.end >= s)] if len(boiloff) else boiloff
                kind = ("hold+boiloff" if len(bos) else "hold") if len(in_stretch) else "boiloff"
                n += 1
                ep_rows.append(dict(episode_id=f"E{n:03d}", load=ld.load_id, start=s, end=e,
                                    duration_h=_hours(s, e), episode_type=kind,
                                    n_fills=len(these), fill_ids=";".join(these.fill_id),
                                    boiloff_ids=";".join(bos["boiloff_id"]) if "boiloff_id" in bos else "",
                                    over_max_reason=_over_max(s, e, these, kind, p)))
    ep = pd.DataFrame(ep_rows, columns=EPISODE_COLUMNS)
    ex = pd.DataFrame(ex_rows, columns=EXCLUSION_COLUMNS)
    if len(ex):
        ex = ex.sort_values(["start", "reason"], kind="stable").reset_index(drop=True)
    return ep, ex


def _over_max(s, e, fills: pd.DataFrame, kind: str, p: EpisodeParams) -> str:
    """Why an episode runs past `max_episode_h` ("" if it does not)."""
    if (e - s) / MIN + 1 <= p.max_episode_h * 60:
        return ""
    ends = ", ".join(f"{(t - s) / pd.Timedelta(hours=1):.1f} h" for t in sorted(fills.end)) or "none"
    if kind == "boiloff":
        return f"boil-off recovery is not split; fill ends at {ends}"
    return (f"cut only at a fill end that leaves a fill for the rest, none in {p.min_episode_h:g}-"
            f"{p.max_episode_h:g} h; fill ends at {ends}")


def _trim_to_whole_fills(a, b, fills: pd.DataFrame, load_id: str, ex_rows: list) -> tuple:
    """Move a stretch's edges off any fill that straddles them, so an episode never opens or closes inside a
    fill (it would start mid-fill instead of with a full nose). The trimmed minutes are a `partial_fill`
    exclusion."""
    if not len(fills):
        return a, b
    for r in fills[(fills.start < a) & (fills.end >= a)].itertuples():
        cut = min(r.end, b)
        ex_rows.append(dict(load=load_id, start=a, end=cut, duration_h=_hours(a, cut), reason="partial_fill",
                            detail=f"stretch opens inside fill {r.fill_id}"))
        a = cut + MIN
    for r in fills[(fills.start <= b) & (fills.end > b) & (fills.start >= a)].itertuples():
        ex_rows.append(dict(load=load_id, start=r.start, end=b, duration_h=_hours(r.start, b),
                            reason="partial_fill", detail=f"stretch closes inside fill {r.fill_id}"))
        b = r.start - MIN
    return a, b


def _detail(reason: str, detail: str, start) -> str:
    if reason != "quench":
        return detail
    hits = [d for d in detail.split("; ") if d]
    return next((d for d in hits if f"{start:%m-%d}" in d), detail)
