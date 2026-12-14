"""Valve speeds from the raw ~1.6 s samples: run and bypass valves (command + pot), GV bypass (pot only)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .constants import MIN_EVENTS, Constant

CMD_CHANGE = 0.002           # turns per sample above which the command is moving (it is exact, no noise)
CMD_GAP_S = 4.0              # a command episode ends after this long without a change
POT_MOVE = 0.02              # turns away from rest that count as first movement (pot noise is about +/-0.005)
MAX_TRACK_S = 600.0          # a pot that has not reached the command within this long is not a clean move
SINGLE_SPEED_TOL = 0.20      # open and close medians within this fraction share one speed
GVB_NOISE = 0.004            # per-sample change below this is quantisation dither, not motion
GVB_GAP = 2                  # samples of rest tolerated inside a run
MOVE_COLUMNS = ["valve", "direction", "t_cmd", "delay_s", "speed_turns_s", "d_turns"]
GVB_COLUMNS = ["t_start", "t_end", "d_turns", "speed_turns_s"]


def _cross(t: np.ndarray, y: np.ndarray, level: float, rising: bool) -> float:
    """First time y crosses `level` (linear between samples); NaN if it never does."""
    hit = np.flatnonzero(y >= level if rising else y <= level)
    if not len(hit):
        return float("nan")
    i = hit[0]
    if i == 0:
        return t[0]
    return t[i - 1] + (level - y[i - 1]) / (y[i] - y[i - 1]) * (t[i] - t[i - 1])


def valve_moves(raw: pd.DataFrame, cmd_col: str, pot_col: str, min_step: float = 0.2,
                settle_tol: float = 0.05, valve: str | None = None) -> pd.DataFrame:
    """One row per command move of at least `min_step` turns (a step, or a ramp of command samples).

    The pot is tracked from the first command change until it is within `settle_tol` of the new command
    (or the next move starts / `MAX_TRACK_S` passes: then the move is dropped as not clean).
    speed = 0.8 * |d_pot| / (time from 10 % to 90 % of the pot's change); delay = first command change to
    first pot movement beyond `POT_MOVE` (0 if the pot is already moving at the first sample)."""
    valve = valve or cmd_col
    t = (raw.index - raw.index[0]).total_seconds().to_numpy() if len(raw) else np.array([])
    cmd, pot = raw[cmd_col].to_numpy(float), raw[pot_col].to_numpy(float)
    moving = np.flatnonzero(np.abs(np.diff(cmd)) > CMD_CHANGE) + 1          # samples where the command differs from before
    episodes = []                                                           # (first, last) sample of each command episode
    for i in moving:
        if episodes and t[i] - t[episodes[-1][1]] <= CMD_GAP_S:
            episodes[-1][1] = i
        else:
            episodes.append([i, i])
    rows = []
    for k, (a, b) in enumerate(episodes):
        step = cmd[b] - cmd[a - 1]
        if abs(step) < min_step:
            continue
        stop = episodes[k + 1][0] if k + 1 < len(episodes) else len(t)
        stop = min(stop, int(np.searchsorted(t, t[a] + MAX_TRACK_S)))
        near = np.flatnonzero(np.abs(pot[b:stop] - cmd[b]) <= settle_tol)
        if not len(near):
            continue
        end = b + near[0]
        p0 = np.nanmedian(pot[max(0, a - 6):a])                              # rest value before the move
        p1 = np.nanmedian(pot[end:min(stop, end + 4)])
        d = p1 - p0
        if abs(d) < min_step / 2:
            continue
        rising = d > 0
        seg_t, seg_y = t[a - 1:end + 1], pot[a - 1:end + 1]
        t10 = _cross(seg_t, seg_y, p0 + 0.1 * d, rising)
        t90 = _cross(seg_t, seg_y, p0 + 0.9 * d, rising)
        if not (t90 > t10):
            continue
        away = np.flatnonzero(np.abs(seg_y - p0) > POT_MOVE)
        delay = max(0.0, seg_t[away[0]] - t[a]) if len(away) else float("nan")
        rows.append(dict(valve=valve, direction="open" if step > 0 else "close", t_cmd=raw.index[a],
                         delay_s=delay, speed_turns_s=0.8 * abs(d) / (t90 - t10), d_turns=d))
    return pd.DataFrame(rows, columns=MOVE_COLUMNS)


def gvb_moves(raw: pd.DataFrame, col: str = "GVBypass Opening", min_run: float = 0.02) -> pd.DataFrame:
    """Monotone runs of the GV-bypass opening of at least `min_run` turns (no command channel).

    A run is consecutive samples that change by more than the dither `GVB_NOISE` in one direction (up to
    `GVB_GAP` resting samples inside); speed = slope from the sample before the run to its last sample."""
    t = (raw.index - raw.index[0]).total_seconds().to_numpy() if len(raw) else np.array([])
    y = raw[col].to_numpy(float)
    dy = np.diff(y)
    steps = np.flatnonzero(np.abs(dy) > GVB_NOISE)                           # dy[i] is the change into sample i + 1
    runs: list[list[int]] = []
    for i in steps:
        if runs and np.sign(dy[i]) == np.sign(dy[runs[-1][1]]) and i - runs[-1][1] <= GVB_GAP + 1:
            runs[-1][1] = i
        else:
            runs.append([i, i])
    rows = []
    for a, b in runs:
        d = y[b + 1] - y[a]
        if abs(d) >= min_run and t[b + 1] > t[a]:
            rows.append(dict(t_start=raw.index[a], t_end=raw.index[b + 1], d_turns=d,
                             speed_turns_s=abs(d) / (t[b + 1] - t[a])))
    return pd.DataFrame(rows, columns=GVB_COLUMNS)


def _iqr(x: pd.Series) -> float:
    return float(x.quantile(0.75) - x.quantile(0.25)) if len(x) else float("nan")


def speed_constants(moves: pd.DataFrame, gvb: pd.DataFrame) -> list[Constant]:
    """rv/bv speed (open, close; one shared speed when the medians are within 20 %), gvb_speed_max/median
    and valve_cmd_delay. Fewer than `MIN_EVENTS` events gives `not_enough_data` and no value."""
    nan = float("nan")
    rows = []
    for valve in ("rv", "bv"):
        own = moves[moves.valve == valve] if len(moves) else moves
        sp = {d: own.loc[own.direction == d, "speed_turns_s"] for d in ("open", "close")}
        med = {d: float(s.median()) if len(s) else nan for d, s in sp.items()}
        enough = all(len(s) >= MIN_EVENTS for s in sp.values())
        single = enough and abs(med["open"] - med["close"]) < SINGLE_SPEED_TOL * max(med.values())
        for d in ("open", "close"):
            s = pd.concat(sp.values()) if single else sp[d]
            if len(sp[d]) < MIN_EVENTS:
                rows.append(Constant(f"{valve}_speed_{d}", nan, "turn/s", len(sp[d]), nan,
                                     f"median of {d} moves (>= 0.2 turns)", "not_enough_data"))
                continue
            how = "single speed (open and close medians within 20 %)" if single else f"median of {d} moves"
            rows.append(Constant(f"{valve}_speed_{d}", float(s.median()), "turn/s", len(sp[d]), _iqr(s),
                                 f"{how}; 0.8 * |d pot| / (10-90 % time)", "measured"))
    g = gvb["speed_turns_s"] if len(gvb) else pd.Series(dtype=float)
    ok = len(g) >= MIN_EVENTS
    rows.append(Constant("gvb_speed_max", float(g.max()) if ok else nan, "turn/s", len(g), _iqr(g) if ok else nan,
                         "max slope of monotone GVB runs >= 0.02 turns", "measured" if ok else "not_enough_data"))
    rows.append(Constant("gvb_speed_median", float(g.median()) if ok else nan, "turn/s", len(g), _iqr(g) if ok else nan,
                         "median slope of monotone GVB runs >= 0.02 turns", "measured" if ok else "not_enough_data"))
    d = moves["delay_s"].dropna() if len(moves) else pd.Series(dtype=float)
    ok = len(d) >= MIN_EVENTS
    rows.append(Constant("valve_cmd_delay", float(d.median()) if ok else nan, "s", len(d), _iqr(d) if ok else nan,
                         "command change to first pot movement (> 0.02 turns), median over all moves; "
                         "resolution about 1.6 s", "measured" if ok else "not_enough_data"))
    return rows


def clock_check(raw_pot: pd.Series, store_pot: pd.Series, tol: float = 0.02) -> dict:
    """Raw samples averaged per minute against the store's 1-minute means of the same channel.

    A UTC/Central slip would put the median difference far above noise (and every lag hours out)."""
    mean = raw_pot.resample("1min").mean()
    both = pd.concat([mean, store_pot], axis=1, join="inner").dropna()
    diff = (both.iloc[:, 0] - both.iloc[:, 1]).abs()
    n = len(both)
    med = float(diff.median()) if n else float("nan")
    return dict(n_minutes=n, median_abs_diff=med, tol=tol, ok=bool(n) and med < tol)
