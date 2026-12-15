"""Fit windows (#41): which stretches of L06 + L07 the stage-1 fit rolls the twin over, and what it is scored against.

A window is `n` one-minute steps (default 2 h) of one episode, started from the recorded state of its first row
(the backend's reset rules). It never crosses an episode boundary (a window lives inside one episode frame), a gap (a
step that is not exactly one minute), an excluded minute (`lbl__excluded_reason`), a pump-off minute, or a minute
with no fridge pressure / Main Return reading. Windows slide by `stride` minutes inside each unbroken run; the last
one is anchored to the run's end so the run's tail is covered.

Targets are read once, here, from the recording of the window's own rows: the wet / dry state of the three crossing
sensors (Heat-Ex Bottom, Heat-Ex Top, Ann-Plate Top) and its crossing times, the nose level with its inequalities,
fridge pressure, Main Return, the manifold during fills, the dry-wall temperature (the target Cernox) and the fills
that lie wholly inside the window with the operator's draw estimate. Only train rows are ever read:
`assert_train_only` stops a frame that carries any other split.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..dataset.vapour import its90_t
from ..env.core import fridge_pressure_torr
from ..labels.wet import hx_bot_threshold
from . import column

N_STEPS = 120                  # 2 h
STRIDE = 60                    # minutes between window starts (default)
MIN_STEPS = 30                 # a run shorter than a full window still gives one window if it has this many steps
HX_TOP_WET_OHM = 1400.0        # Heat-Ex Top has no temperature table (ADR-0006)
CROSSING_SENSORS = ("heat_ex_bottom", "heat_ex_top", "ann_plate_top")
DEBOUNCE_MIN = 5               # a wet / dry run shorter than this inside a window is flicker, not a crossing
FILL_DILATE_MIN = 10           # manifold scored in fills and this long around them
VALVE_OPEN_TURNS = 0.05        # a valve above this counts as open for the manifold mask
DRY_NOSE_PCT = 1.0             # wall temperature scored against the Cernox while the nose probe reads <= this
MIN_LHE_L = 0.3                # operator draw estimates at or below this are bookkeeping noise (some are negative)


def assert_train_only(frame: pd.DataFrame) -> None:
    """The fit never reads L08: refuse a frame holding any row whose split is not train."""
    if "lbl__split" not in frame or not (frame["lbl__split"] == "train").all():
        bad = "no lbl__split column" if "lbl__split" not in frame else sorted(map(str, frame["lbl__split"].unique()))
        raise ValueError(f"the fit reads train rows only (lbl__split == 'train'); got {bad}")


def valid_rows(frame: pd.DataFrame) -> np.ndarray:
    """Rows a window may contain: no exclusion reason, pump stack not off, fridge pressure and Main Return read."""
    ok = frame["obs__fridge_1000_torr"].notna() & frame["obs__main_return_slm"].notna() \
        & frame["obs__nose_lhe_pct"].notna()
    if "lbl__excluded_reason" in frame:
        ok &= frame["lbl__excluded_reason"].isna()
    if "ctx__pump_state" in frame:
        ok &= (frame["ctx__pump_state"] != "off")
    return ok.to_numpy(bool)


def unbroken_runs(frame: pd.DataFrame, ok: np.ndarray) -> list[tuple[int, int]]:
    """Maximal [a, b) row ranges of valid rows with exactly one minute between neighbours."""
    n = len(frame)
    step_ok = np.ones(n - 1, bool) if n < 2 else (np.diff(frame.index.asi8) == 60_000_000_000)
    runs, a = [], None
    for i in range(n):
        if not ok[i]:
            if a is not None:
                runs.append((a, i))
                a = None
        elif a is None:
            a = i
        elif not step_ok[i - 1]:
            runs.append((a, i))
            a = i
    if a is not None:
        runs.append((a, n))
    return runs


def window_starts(runs: list[tuple[int, int]], n_steps: int = N_STEPS, stride: int = STRIDE) -> list[tuple[int, int]]:
    """(start row, steps) of every window: stride-spaced inside each run plus one anchored to the run's end."""
    out = []
    for a, b in runs:
        length = b - a - 1                                   # steps available (rows a..b-1)
        if length < MIN_STEPS:
            continue
        if length <= n_steps:
            out.append((a, length))
            continue
        starts = list(range(a, b - n_steps, stride))
        if not starts or starts[-1] != b - 1 - n_steps:
            starts.append(b - 1 - n_steps)
        out += [(s, n_steps) for s in starts]
    return out


# ------------------------------------------------------------------ recorded wet / dry state and crossings


def _debounce(state: np.ndarray, min_run: int = DEBOUNCE_MIN) -> np.ndarray:
    """Merge interior runs shorter than `min_run` into the run before them (the first and last runs are kept)."""
    s = state.copy()
    changed = True
    while changed:
        changed = False
        edges = np.flatnonzero(np.diff(s.astype(int))) + 1
        bounds = np.r_[0, edges, len(s)]
        for k in range(1, len(bounds) - 2):
            if bounds[k + 1] - bounds[k] < min_run:
                s[bounds[k]:bounds[k + 1]] = s[bounds[k] - 1]
                changed = True
                break
    return s


def recorded_wet(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    """Per crossing sensor, a bool per row: reading at or above its wet threshold (ADR-0006: Heat-Ex Bottom's table
    of the bath temperature, used for Ann-Plate Top too; Heat-Ex Top's fixed 1400 Ohm), debounced."""
    p = np.array([fridge_pressure_torr({"obs__fridge_100_torr": a, "obs__fridge_1000_torr": b})
                  for a, b in zip(frame["obs__fridge_100_torr"], frame["obs__fridge_1000_torr"])])
    thr = hx_bot_threshold(pd.Series(its90_t(p), index=frame.index), 1400.0).to_numpy()
    out = {}
    for name in CROSSING_SENSORS:
        r = frame[f"obs__{name}_ohm"].ffill().bfill().to_numpy(float)
        limit = HX_TOP_WET_OHM if name == "heat_ex_top" else thr
        out[name] = _debounce(r >= limit)
    return out


def recorded_events(wet: dict[str, np.ndarray]) -> list[tuple[int, int, float]]:
    """(sensor index, +1 gained liquid / -1 lost it, time in minutes) of every recorded crossing in the window; the
    time is half a minute before the first row of the new state."""
    ev = []
    for k, name in enumerate(CROSSING_SENSORS):
        s = wet[name].astype(int)
        for i in np.flatnonzero(np.diff(s)) + 1:
            ev.append((k, int(s[i] - s[i - 1]), float(i) - 0.5))
    return sorted(ev, key=lambda e: e[2])


def twin_events(volume_l: np.ndarray) -> list[tuple[int, int, float]]:
    """The twin's crossings from its column volume per minute (index 0 = reset): where it passes a sensor's mark,
    interpolated linearly between the two minutes, so the time moves continuously with the parameters."""
    ev = []
    for k, name in enumerate(CROSSING_SENSORS):
        d = volume_l - column.MARK_VOLUME_L[name]
        for i in range(len(d) - 1):
            if d[i] < 0.0 <= d[i + 1]:
                ev.append((k, 1, i + (-d[i]) / (d[i + 1] - d[i])))
            elif d[i] >= 0.0 > d[i + 1]:
                ev.append((k, -1, i + d[i] / (d[i] - d[i + 1])))
    return sorted(ev, key=lambda e: e[2])


CROSSING_CAP_MIN = 90.0        # a crossing the twin misses by more than this (or lacks) counts as this many minutes


def match_crossings(rec: list, twin: list, cap: float = CROSSING_CAP_MIN) -> list[tuple[int, int, float, float, float]]:
    """Per recorded crossing: (sensor, direction, recorded time, twin time or NaN, error in minutes). The twin's
    nearest crossing of the same sensor and direction within `cap` minutes; none: NaN and an error of `cap`."""
    rows = []
    for k, d, t in rec:
        cand = [tt for kk, dd, tt in twin if kk == k and dd == d and abs(tt - t) <= cap]
        if cand:
            tt = min(cand, key=lambda x: abs(x - t))
            rows.append((k, d, t, tt, tt - t))
        else:
            rows.append((k, d, t, float("nan"), cap))
    return rows


# ------------------------------------------------------------------ one window's targets


@dataclass
class Window:
    """One fit window and everything it is scored against (arrays indexed by minute 0..n, row 0 = the reset)."""
    episode_id: str
    start: int                         # row of the reset minute in the episode frame
    n: int                             # steps
    time0: pd.Timestamp = None
    wet: dict = field(default_factory=dict)              # sensor -> bool (n + 1)
    events: list = field(default_factory=list)           # recorded crossings (sensor, direction, minute)
    p_torr: np.ndarray = None                            # fridge pressure (n + 1)
    main_slm: np.ndarray = None
    nose_pct: np.ndarray = None
    nose_ok: np.ndarray = None                           # bool: probe not stale / faulty
    nose_sat_high: np.ndarray = None
    nose_sat_low: np.ndarray = None
    manifold_psi: np.ndarray = None
    manifold_mask: np.ndarray = None
    cernox_k: np.ndarray = None                          # median of Cernox 7 and 8
    wall_mask: np.ndarray = None
    fills: list = field(default_factory=list)            # (first minute, last minute, operator draw L)
    has_fill: bool = False

    @property
    def key(self) -> str:
        return f"{self.episode_id}@{self.start}"


def _fills_inside(frame: pd.DataFrame, a: int, n: int) -> list[tuple[int, int, float]]:
    if "lbl__fill_id" not in frame:
        return []
    ids = frame["lbl__fill_id"].to_numpy(object)
    lhe = frame["lbl__fill_lhe_drawn_l"].to_numpy(float)
    out = []
    seen = set()
    for i in range(a, a + n + 1):
        fid = ids[i]
        if not isinstance(fid, str) or fid in seen:
            continue
        seen.add(fid)
        rows = np.flatnonzero(ids == fid)
        if rows.min() > a and rows.max() <= a + n and np.isfinite(lhe[rows[0]]) and lhe[rows[0]] > MIN_LHE_L:
            out.append((int(rows.min() - a), int(rows.max() - a), float(lhe[rows[0]])))
    return out


def make_window(frame: pd.DataFrame, episode_id: str, a: int, n: int) -> Window:
    """The targets of rows a..a+n of an episode frame (a train frame: see `assert_train_only`)."""
    sl = frame.iloc[a:a + n + 1]
    wet = recorded_wet(sl)
    pr = np.array([fridge_pressure_torr({"obs__fridge_100_torr": x, "obs__fridge_1000_torr": y})
                   for x, y in zip(sl["obs__fridge_100_torr"], sl["obs__fridge_1000_torr"])])
    ids = frame["lbl__fill_id"].notna().to_numpy() if "lbl__fill_id" in frame else np.zeros(len(frame), bool)
    fill = np.convolve(ids.astype(float), np.ones(2 * FILL_DILATE_MIN + 1), "same")[a:a + n + 1] > 0
    valve = (sl["obs__fridge_1000_torr"].notna().to_numpy() & ((sl["act__rv_pos_turns"].to_numpy(float) > VALVE_OPEN_TURNS)
                                                                | (sl["act__bv_pos_turns"].to_numpy(float) > VALVE_OPEN_TURNS)))
    cx = np.full(n + 1, np.nan)
    if "phys__cernox7_k" in sl:
        both = np.vstack([sl["phys__cernox7_k"].to_numpy(float), sl["phys__cernox8_k"].to_numpy(float)])
        have = np.isfinite(both).any(axis=0)
        cx[have] = np.nanmedian(both[:, have], axis=0)
    cx[~(cx > 0.5)] = np.nan                                  # a zero or missing reading is no temperature
    flag = lambda c: sl[c].fillna(False).astype(bool).to_numpy() if c in sl else np.zeros(n + 1, bool)  # noqa: E731
    nose = sl["obs__nose_lhe_pct"].to_numpy(float)
    return Window(
        episode_id=episode_id, start=a, n=n, time0=sl.index[0], wet=wet, events=recorded_events(wet),
        p_torr=pr, main_slm=sl["obs__main_return_slm"].to_numpy(float), nose_pct=nose,
        nose_ok=~(flag("lbl__nose_level_stale") | flag("lbl__nose_level_fault")) & np.isfinite(nose),
        nose_sat_high=flag("lbl__sat_nose_lhe_pct_high"), nose_sat_low=flag("lbl__sat_nose_lhe_pct_low"),
        manifold_psi=sl["obs__return_manifold_psi"].to_numpy(float), manifold_mask=(fill | valve),
        cernox_k=cx, wall_mask=(nose <= DRY_NOSE_PCT) & np.isfinite(cx), fills=_fills_inside(frame, a, n),
        has_fill=bool(ids[a:a + n + 1].any()))


def build_windows(frames: dict[str, pd.DataFrame], n_steps: int = N_STEPS, stride: int = STRIDE) -> list[Window]:
    """Every window of every episode frame (all must be train frames), in episode then time order."""
    out = []
    for eid in sorted(frames):
        f = frames[eid]
        assert_train_only(f)
        for a, n in window_starts(unbroken_runs(f, valid_rows(f)), n_steps, stride):
            out.append(make_window(f, eid, a, n))
    return out
