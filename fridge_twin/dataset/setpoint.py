"""Infer the GV-bypass mode, its pressure set point and the temperature setpoint (neither is logged).

1. Mode per minute: the GV bypass is under PID when its position moves (rolling range above
   `move_turns`), manual when frozen, unknown without data. Runs shorter than `min_mode_run_min`
   take the mode of the run before them.
2. Inside each PID or manual run, fill minutes (setpoint suspended) are masked and a centred rolling median
   of fridge pressure is followed; a new segment starts when it moves by more than
   max(`shift_rel` x level, `shift_abs_torr`) and stays there for `min_segment_min`.
   Consecutive segments of the same mode whose levels are within that tolerance are merged (a fill or a
   short gap does not start a new plateau).
3. A segment's set point is the median pressure of the minutes near its level (a pump-down or fill at
   its edge does not pull it), rounded by `round_steps` (default 10 Torr above 100, 0.5 Torr above 10, else
   0.1 Torr; tuned in commit 81fdde2 from the spec's starting 5 Torr above 50 / 0.1 Torr below); the temperature setpoint is its ITS-90 He-4 temperature. PID segments are `high` confidence when they last
   `high_min_h` and their residual spread (1.4826 x MAD, robust to the regime edges) is within
   `high_rel_std` of the set point, else `medium`; manual plateaus are `low` (what the operator settled
   on, no set point logged). Ramps (spread above `ramp_rel_spread` x level, or a straight-line trend with
   R^2 above `ramp_r2` moving faster than `ramp_rel_per_h` x level per hour) are `transition` segments: listed, but not used.
4. Every other minute (fills, gaps, transitions) carries the nearest earlier segment (or the first one),
   with confidence `carried`; pressure and temperature setpoints always come from the same segment, and the
   pressure set point only while both that segment and the minute are under PID. A load with no usable
   segment gets NaN with confidence `none`. `mark_dry` then sets `dry` where the nose is dry.

Fridge pressure is the 100 Torr gauge below `FRIDGE_100_SWITCH_TORR` (better resolution), else the 1000 Torr gauge.

**Not causal.** Whole-segment medians, centred rolling windows and the backward fill of the first segment mean
the value at minute t depends on pressure after t (the mode, on GV-bypass motion up to ~7 min after t). The
columns in `NON_CAUSAL` are labels for analysis, not observations or replayed context for a twin or a policy;
`columns.csv` flags them in `non_causal`. (`ctx__temp_setpoint_*` keep their `ctx__` names, issue #19: a rename
would change obs_select's `der__` inputs and the sibling EDA.)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from .adapter import FRIDGE_100_SWITCH_TORR
from .vapour import its90_t
from ..util import equal_runs as _runs


# Columns from `infer` whose value at minute t uses data after t: labels only, never observations or context.
NON_CAUSAL: tuple[str, ...] = ("act__gvb_mode", "act__gvb_p_setpoint_torr", "ctx__temp_setpoint_k",
                               "ctx__temp_setpoint_conf")


@dataclass
class SetpointParams:
    mode_window_min: int = 15
    move_turns: float = 0.001
    min_mode_run_min: int = 5
    level_window_min: int = 60
    shift_rel: float = 0.05
    shift_abs_torr: float = 3.0
    shift_abs_above_torr: float = 50.0    # the absolute floor `shift_abs_torr` applies above this level ...
    shift_abs_low_torr: float = 0.05      # ... and this one below it
    min_segment_min: int = 30
    high_min_h: float = 2.0
    high_rel_std: float = 0.10
    ramp_rel_spread: float = 0.5
    ramp_r2: float = 0.5
    ramp_rel_per_h: float = 0.25
    round_steps: tuple = ((100.0, 10.0), (10.0, 0.5), (0.0, 0.1))   # (above Torr, step), first match

    def as_dict(self) -> dict:
        return asdict(self)


def fridge_pressure(p1000: pd.Series, p100: pd.Series) -> pd.Series:
    """Fridge/100 below `FRIDGE_100_SWITCH_TORR`, else Fridge/1000."""
    return p100.where(p100 < FRIDGE_100_SWITCH_TORR, p1000)


def gvb_mode(gvb: pd.Series, p: SetpointParams) -> np.ndarray:
    rng = gvb.rolling(p.mode_window_min, center=True, min_periods=3)
    moving = (rng.max() - rng.min()) > p.move_turns
    mode = np.where(gvb.isna(), "unknown", np.where(moving, "pid", "manual")).astype(object)
    runs = _runs(mode)
    for k, (s, e, v) in enumerate(runs):
        if v != "unknown" and e - s < p.min_mode_run_min:
            prev = next((r[2] for r in reversed(runs[:k]) if r[2] != "unknown"), None)
            nxt = next((r[2] for r in runs[k + 1:] if r[2] != "unknown"), v)
            mode[s:e] = prev or nxt
    return mode


def round_setpoint(x: float, p: SetpointParams) -> float:
    """Round a plateau level to the first `round_steps` step whose threshold it is above."""
    for above, step in p.round_steps:
        if x > above:
            break
    else:
        above, step = p.round_steps[-1]
    return round(round(float(x) / step) * step, 6)


def _tol(ref: float, p: SetpointParams) -> float:
    """How far the level must move to count as a new plateau (the absolute floor depends on the level)."""
    return max(p.shift_rel * abs(ref), p.shift_abs_torr if ref > p.shift_abs_above_torr else p.shift_abs_low_torr)


def _split(pv: np.ndarray, p: SetpointParams) -> list[tuple[int, int]]:
    """Split one run into plateaus by following the rolling median (indices relative to the run)."""
    med = pd.Series(pv).rolling(p.level_window_min, center=True, min_periods=5).median().to_numpy()
    valid = ~np.isnan(med)
    if not valid.any():
        return []
    bounds, s = [], 0
    ref = med[np.argmax(valid)]
    for i in range(len(med)):
        if valid[i] and abs(med[i] - ref) > _tol(ref, p):
            ahead = med[i:i + p.min_segment_min]
            ahead = ahead[~np.isnan(ahead)]
            if len(ahead) >= p.min_segment_min // 2 and (np.abs(ahead - ref) > _tol(ref, p)).all():
                bounds.append((s, i))
                s, ref = i, float(np.median(ahead))
    bounds.append((s, len(med)))
    return bounds


def _robust_spread(x: np.ndarray) -> float:
    """1.4826 x MAD: a std that a few minutes of the neighbouring regime at a segment's edge cannot inflate."""
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def _is_transition(v: np.ndarray, sp: float, spread: float, p: SetpointParams) -> bool:
    """A ramp, not a plateau: the spread is comparable to the level, or a straight-line trend explains most
    of the variance of the minutes near the level and moves faster than `ramp_rel_per_h` x the level per
    hour. Minutes far from the level (a pump-down or fill at a hold's end) are left out of the trend fit,
    so a hold that ends in a pump-down stays a hold; slow drift stays a plateau."""
    if sp <= 0 or spread > p.ramp_rel_spread * sp:
        return True
    x = np.arange(len(v), dtype=float)
    near = np.abs(v - np.median(v)) <= max(3 * spread, _tol(sp, p))
    x, v = x[near], v[near]
    if len(v) < 3 or np.ptp(v) == 0:
        return False
    slope, icpt = np.polyfit(x, v, 1)
    r2 = 1 - np.var(v - (slope * x + icpt)) / np.var(v)
    return r2 > p.ramp_r2 and abs(slope) * 60 > p.ramp_rel_per_h * sp


def mark_dry(conf: pd.Series, nose: pd.Series, dry_pct: float = 1.0, fault: pd.Series | None = None) -> pd.Series:
    """Setpoint confidence `dry` where the nose is dry (level <= `dry_pct`, or a false full reading flagged
    in `fault`): the fridge pressure is then not a bath temperature (e.g. L06 Jun 5-6 2024, pumped empty at
    ~0.35 Torr; L08 Jul 6 2024, probe stuck at 100 %). The value is kept."""
    dry = nose.reindex(conf.index).le(dry_pct)
    if fault is not None:
        dry |= fault.reindex(conf.index, fill_value=False).astype(bool)
    dry &= conf.ne("none")
    return conf.where(~dry, "dry")


def infer(p1000: pd.Series, p100: pd.Series, gvb: pd.Series, suspended: pd.Series,
          params: SetpointParams = SetpointParams()) -> tuple[pd.DataFrame, pd.DataFrame]:
    idx = p1000.index
    pr = fridge_pressure(p1000, p100)
    mode = gvb_mode(gvb, params)
    sus = suspended.reindex(idx, fill_value=False).to_numpy(bool)
    pv_all = pr.to_numpy(float).copy()
    pv_all[sus] = np.nan

    pieces = []  # [mode, minute indices]
    for s, e, m in _runs(mode):
        if m == "unknown":
            continue
        for a, b in _split(pv_all[s:e], params):
            sel = np.arange(s + a, s + b)
            sel = sel[~np.isnan(pv_all[sel])]
            if len(sel) < params.min_segment_min:
                continue
            level = float(np.median(pv_all[sel]))
            if pieces and pieces[-1][0] == m and abs(level - pieces[-1][2]) <= _tol(pieces[-1][2], params):
                merged = np.r_[pieces[-1][1], sel]
                pieces[-1] = [m, merged, float(np.median(pv_all[merged]))]
            else:
                pieces.append([m, sel, level])

    seg_of = np.full(len(idx), -1)  # minute -> index into segs, for minutes a usable segment covers
    segs = []
    for m, sel, level in pieces:
        v = pv_all[sel]
        near = np.abs(v - level) <= max(3 * _robust_spread(v - level), _tol(level, params))
        sp = round_setpoint(float(np.median(v[near])), params)   # set point from the minutes near the level only
        t = float(its90_t(sp))
        spread = _robust_spread(v - sp)
        if _is_transition(pv_all[sel], sp, spread, params):
            c = "transition"
        elif m == "pid":
            high = len(sel) >= params.high_min_h * 60 and spread <= params.high_rel_std * sp
            c = "high" if high else "medium"
        else:
            c = "low"
        if np.isfinite(t) and c != "transition":
            seg_of[sel] = len(segs)
        segs.append(dict(start=idx[sel[0]], end=idx[sel[-1]], mode=m, p_setpoint_torr=sp, temp_setpoint_k=t,
                         confidence=c, n_minutes=len(sel), resid_spread_torr=round(spread, 3)))

    # carry one segment id, so the pressure and temperature columns always come from the same segment
    own = seg_of >= 0
    carried_id = pd.Series(np.where(own, seg_of, np.nan), idx).ffill().bfill()
    has = carried_id.notna().to_numpy()
    sid = carried_id.fillna(-1).to_numpy(int)
    seg_df = pd.DataFrame(segs, columns=["start", "end", "mode", "p_setpoint_torr", "temp_setpoint_k",
                                         "confidence", "n_minutes", "resid_spread_torr"])
    pick = lambda col: np.where(has, seg_df[col].to_numpy()[sid] if len(seg_df) else np.nan, np.nan)
    per = pd.DataFrame(index=idx)
    per["act__gvb_mode"] = mode
    per["act__gvb_p_setpoint_torr"] = np.where((mode == "pid") & (pick("mode") == "pid"),
                                               pick("p_setpoint_torr"), np.nan).astype(float)
    per["ctx__temp_setpoint_k"] = pick("temp_setpoint_k").astype(float)
    per["ctx__temp_setpoint_conf"] = np.where(own, pick("confidence"), np.where(has, "carried", "none"))
    per["ctx__temp_setpoint_suspended"] = sus
    per["der__fridge_t_k"] = its90_t(pr.to_numpy(float))
    segments = seg_df
    segments.insert(0, "segment_id", [f"S{i + 1:03d}" for i in range(len(segments))])
    return per, segments
