"""Infer the GV-bypass mode, its pressure set point and the temperature setpoint (neither is logged).

1. Mode per minute: the GV bypass is under PID when its position moves (rolling range above
   `move_turns`), manual when frozen, unknown without data. Runs shorter than `min_mode_run_min`
   take the mode of the run before them.
2. Inside each PID or manual run, fill minutes (setpoint suspended) are masked and a centred rolling median
   of fridge pressure is followed; a new segment starts when it moves by more than
   max(`shift_rel` x level, `shift_abs_torr`) and stays there for `min_segment_min`.
   Consecutive segments of the same mode whose levels are within that tolerance are merged (a fill or a
   short gap does not start a new plateau).
3. A segment's set point is the median pressure, rounded (10 Torr above 100, 0.5 Torr above 10, else
   0.1 Torr); the
   temperature setpoint is its ITS-90 He-4 temperature. PID segments are `high` confidence when they last
   `high_min_h` and their residual std is within `high_rel_std` of the set point, else `medium`; manual
   plateaus are `low` (what the operator settled on, no set point logged).
4. Every other minute (fills, gaps, transitions) carries the nearest earlier value (or the first one),
   with confidence `carried`.

Fridge pressure is the 100 Torr gauge below 100 Torr (better resolution), else the 1000 Torr gauge.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from .vapour import its90_t


@dataclass
class SetpointParams:
    mode_window_min: int = 15
    move_turns: float = 0.001
    min_mode_run_min: int = 5
    level_window_min: int = 60
    shift_rel: float = 0.05
    shift_abs_torr: float = 3.0
    min_segment_min: int = 30
    high_min_h: float = 2.0
    high_rel_std: float = 0.10

    def as_dict(self) -> dict:
        return asdict(self)


def fridge_pressure(p1000: pd.Series, p100: pd.Series) -> pd.Series:
    return p100.where(p100 < 100, p1000)


def _runs(values: np.ndarray) -> list[tuple[int, int, object]]:
    """(start, stop, value) for runs of equal values; stop exclusive."""
    out, s = [], 0
    for i in range(1, len(values) + 1):
        if i == len(values) or values[i] != values[s]:
            out.append((s, i, values[s]))
            s = i
    return out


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


def _round_sp(x: float) -> float:
    if x > 100:
        return float(round(x / 10) * 10)
    if x > 10:
        return round(x * 2) / 2
    return round(float(x), 1)


def _tol(ref: float, p: SetpointParams) -> float:
    """How far the level must move to count as a new plateau (the absolute floor applies above 50 Torr)."""
    return max(p.shift_rel * abs(ref), p.shift_abs_torr if ref > 50 else 0.05)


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


def infer(p1000: pd.Series, p100: pd.Series, gvb: pd.Series, suspended: pd.Series,
          params: SetpointParams = SetpointParams()) -> tuple[pd.DataFrame, pd.DataFrame]:
    idx = p1000.index
    pr = fridge_pressure(p1000, p100)
    mode = gvb_mode(gvb, params)
    sus = suspended.reindex(idx, fill_value=False).to_numpy(bool)
    pv_all = pr.to_numpy(float).copy()
    pv_all[sus] = np.nan

    sp_torr = np.full(len(idx), np.nan)
    temp = np.full(len(idx), np.nan)
    conf = np.full(len(idx), None, dtype=object)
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

    segs = []
    for m, sel, level in pieces:
        sp = _round_sp(level)
        t = float(its90_t(sp))
        resid = float(np.std(pv_all[sel] - sp))
        if m == "pid":
            high = len(sel) >= params.high_min_h * 60 and resid <= params.high_rel_std * sp
            c = "high" if high else "medium"
        else:
            c = "low"
        if np.isfinite(t):
            temp[sel], conf[sel] = t, c
        if m == "pid":
            sp_torr[sel] = sp
        segs.append(dict(start=idx[sel[0]], end=idx[sel[-1]], mode=m, p_setpoint_torr=sp, temp_setpoint_k=t,
                         confidence=c, n_minutes=len(sel), resid_std_torr=round(resid, 3)))

    per = pd.DataFrame(index=idx)
    per["act__gvb_mode"] = mode
    sp_s = pd.Series(sp_torr, idx).ffill()
    per["act__gvb_p_setpoint_torr"] = sp_s.where(mode == "pid")
    carried = pd.isna(conf)
    per["ctx__temp_setpoint_k"] = pd.Series(temp, idx).ffill().bfill()
    per["ctx__temp_setpoint_conf"] = np.where(carried, "carried", conf)
    per["ctx__temp_setpoint_suspended"] = sus
    per["obs__fridge_t_k"] = its90_t(pr.to_numpy(float))
    segments = pd.DataFrame(segs, columns=["start", "end", "mode", "p_setpoint_torr", "temp_setpoint_k",
                                           "confidence", "n_minutes", "resid_std_torr"])
    segments.insert(0, "segment_id", [f"S{i + 1:03d}" for i in range(len(segments))])
    return per, segments
