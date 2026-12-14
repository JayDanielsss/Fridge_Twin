"""Valve speeds from the raw ~1.6 s samples: run and bypass valves (command + pot), GV bypass (pot only)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ..util import md_table  # noqa: E402
from . import Context, Section  # noqa: E402
from .constants import MIN_EVENTS, Constant  # noqa: E402
from .decisions import GVB_SAME_DRIVE  # noqa: E402

INK = "#333333"
OPEN, CLOSE = "#257de0", "#ec4647"

CMD_CHANGE = 0.002           # turns per sample above which the command is moving (it is exact, no noise)
CMD_GAP_S = 4.0              # a command episode ends after this long without a change
POT_MOVE = 0.02              # turns away from rest that count as first movement (pot noise is about +/-0.005)
MAX_DT_S = 5.0               # a longer gap between samples is missing data: no move or run is built across it
MAX_TRACK_S = 600.0          # a pot that has not reached the command within this long is not a clean move
SINGLE_SPEED_TOL = 0.20      # open and close medians within this fraction share one speed
GVB_NOISE = 0.004            # per-sample change below this is quantisation dither, not motion
GVB_GAP = 2                  # samples of rest tolerated inside a run
MOVE_COLUMNS = ["valve", "direction", "t_cmd", "delay_s", "speed_turns_s", "d_turns"]
GVB_COLUMNS = ["t_start", "t_end", "d_turns", "speed_turns_s", "nose_pct"]
GVB_MIN_RUN_S = 5.0          # shorter runs are 1-3 samples: their slope is set by the 1.6 s resolution, not by the motor
GVB_QUANTILE = 0.95          # gvb_speed_p95 is this quantile of the kept runs
DRY_NOSE_PCT = 1.0           # a run that starts with the raw nose level at or below this is in a dry fridge (the dataset's own `dry` threshold)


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
    dt = np.diff(t)
    moving = np.flatnonzero((np.abs(np.diff(cmd)) > CMD_CHANGE) & (dt <= MAX_DT_S)) + 1   # command differs from the previous sample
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
        if (np.diff(t[a - 1:end + 1]) > MAX_DT_S).any():                    # data missing inside the move
            continue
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


def gvb_moves(raw: pd.DataFrame, col: str = "GVBypass Opening", min_run: float = 0.02,
              nose: pd.Series | None = None) -> pd.DataFrame:
    """Monotone runs of the GV-bypass opening of at least `min_run` turns (no command channel).

    Steps across a gap longer than `MAX_DT_S` are ignored and never bridged. A run is consecutive samples that change by more than the dither `GVB_NOISE` in one direction (up to
    `GVB_GAP` resting samples inside); speed = slope from the sample before the run to its last sample.
    `nose_pct` is the raw nose level (`nose`, the last sample at or before the run's start; NaN if none)."""
    t = (raw.index - raw.index[0]).total_seconds().to_numpy() if len(raw) else np.array([])
    y = raw[col].to_numpy(float)
    dy = np.diff(y)
    dt = np.diff(t)
    steps = np.flatnonzero((np.abs(dy) > GVB_NOISE) & (dt <= MAX_DT_S))      # dy[i] is the change into sample i + 1
    runs: list[list[int]] = []
    for i in steps:
        if (runs and np.sign(dy[i]) == np.sign(dy[runs[-1][1]]) and i - runs[-1][1] <= GVB_GAP + 1
                and dt[runs[-1][1]:i + 1].max() <= MAX_DT_S):
            runs[-1][1] = i
        else:
            runs.append([i, i])
    rows = []
    for a, b in runs:
        d = y[b + 1] - y[a]
        if abs(d) >= min_run and t[b + 1] > t[a]:
            rows.append(dict(t_start=raw.index[a], t_end=raw.index[b + 1], d_turns=d,
                             speed_turns_s=abs(d) / (t[b + 1] - t[a]),
                             nose_pct=float(nose.asof(raw.index[a])) if nose is not None and len(nose) else float("nan")))
    return pd.DataFrame(rows, columns=GVB_COLUMNS)


def gvb_kept(gvb: pd.DataFrame) -> pd.DataFrame:
    """The GVB runs that say something about the motor: at least `GVB_MIN_RUN_S` long, and not starting in a dry
    fridge (nose level <= `DRY_NOSE_PCT`; a run with no nose reading is kept)."""
    if not len(gvb):
        return gvb
    long = (gvb.t_end - gvb.t_start).dt.total_seconds() >= GVB_MIN_RUN_S
    dry = gvb["nose_pct"].le(DRY_NOSE_PCT) if "nose_pct" in gvb else pd.Series(False, index=gvb.index)
    return gvb[long & ~dry]


def _iqr(x: pd.Series) -> float:
    return float(x.quantile(0.75) - x.quantile(0.25)) if len(x) else float("nan")


def speed_constants(moves: pd.DataFrame, gvb: pd.DataFrame) -> list[Constant]:
    """rv/bv speed (open, close; one shared speed when the medians are within 20 %), gvb_speed_p95/median (measured),
    gvb_speed_max (assumed: the RV speed, see `decisions.GVB_SAME_DRIVE`) and valve_cmd_delay. Fewer than
    `MIN_EVENTS` events gives `not_enough_data` and no value."""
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
                rows.append(Constant(f"{valve}_speed_{d}", nan, "turns/s", len(sp[d]), nan,
                                     f"median of {d} moves (>= 0.2 turns)", "not_enough_data"))
                continue
            how = "single speed (open and close medians within 20 %)" if single else f"median of {d} moves"
            rows.append(Constant(f"{valve}_speed_{d}", float(s.median()), "turns/s", len(sp[d]), _iqr(s),
                                 f"{how}; 0.8 * |d pot| / (10-90 % time)", "measured"))
    g = gvb_kept(gvb)["speed_turns_s"] if len(gvb) else pd.Series(dtype=float)
    ok = len(g) >= MIN_EVENTS
    status = "measured" if ok else "not_enough_data"
    kept = (f"runs of >= 0.02 turns lasting >= {GVB_MIN_RUN_S:g} s, nose level > {DRY_NOSE_PCT:g} % at the start "
            f"({len(g)} of {len(gvb)} runs)")
    rv = next(r for r in rows if r.name == "rv_speed_open")
    rows.append(Constant("gvb_speed_max", rv.value, "turns/s", rv.n_events, nan, GVB_SAME_DRIVE,
                         "assumed" if rv.status == "measured" else "not_enough_data"))
    rows.append(Constant("gvb_speed_p95", float(g.quantile(GVB_QUANTILE)) if ok else nan, "turns/s", len(g), nan,
                         f"resolution-limited; p95 of runs >= {GVB_MIN_RUN_S:g} s, dry-fridge runs excluded ({kept}); "
                         "a lower bound on the motor speed: the pot has 0.004-turn dither and 1.6 s samples", status))
    rows.append(Constant("gvb_speed_median", float(g.median()) if ok else nan, "turns/s", len(g), _iqr(g) if ok else nan,
                         f"median slope of {kept}", status))
    d = moves["delay_s"].dropna() if len(moves) else pd.Series(dtype=float)
    ok = len(d) >= MIN_EVENTS
    rows.append(Constant("valve_cmd_delay", float(d.median()) if ok else nan, "s", len(d), _iqr(d) if ok else nan,
                         "command change to first pot movement (> 0.02 turns), median over all moves; "
                         "below the 1.6 s raw resolution: the command channel is itself a rate-limited ramp, "
                         "so this is not an actuation lag", "measured" if ok else "not_enough_data"))
    return rows


MOVING_STD = 0.05            # turns: a minute counts for the clock check only if the raw pot moved this much in it
MIN_MOVING_MINUTES = 3


def clock_check(raw_pot: pd.Series, store_pot: pd.Series, tol: float = 0.02) -> dict:
    """Raw samples averaged per minute against the store's 1-minute means of the same channel.

    Only minutes where the raw pot moved (std > `MOVING_STD`) are compared: a valve that sits closed for
    most of the time gives a median difference near 0 even for a 5 h clock slip. With fewer than
    `MIN_MOVING_MINUTES` such minutes the clock is unverified (`ok` False)."""
    mean = raw_pot.resample("1min").mean()
    moving = raw_pot.resample("1min").std() > MOVING_STD
    both = pd.concat([mean, store_pot, moving.rename("moving")], axis=1, join="inner").dropna()
    both = both[both["moving"].astype(bool)]
    diff = (both.iloc[:, 0] - both.iloc[:, 1]).abs()
    n = len(both)
    med = float(diff.median()) if n else float("nan")
    return dict(n_minutes=n, median_abs_diff=med, tol=tol, ok=n >= MIN_MOVING_MINUTES and med < tol)


# --------------------------------------------------------------------------- report section

def plot_valve_moves(moves: pd.DataFrame, example: pd.DataFrame | None, path: Path) -> None:
    """Left: speed of every move per valve x direction. Right: the largest recorded move, command and pot."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    rng = np.random.default_rng(0)
    for i, (valve, direction) in enumerate([(v, d) for v in ("rv", "bv") for d in ("open", "close")]):
        g = moves[(moves.valve == valve) & (moves.direction == direction)] if len(moves) else moves
        if len(g):
            a.scatter(i + rng.uniform(-0.15, 0.15, len(g)), g.speed_turns_s, s=14, alpha=0.6,
                      color=OPEN if direction == "open" else CLOSE)
            a.hlines(g.speed_turns_s.median(), i - 0.3, i + 0.3, color=INK, lw=2)
    a.set_xticks(range(4), ["RV open", "RV close", "BV open", "BV close"])
    a.set_ylabel("speed (turns/s)")
    a.set_title("Valve speed per move (bar = median)", color=INK)
    if example is not None and len(example):
        s = (example.index - example.index[0]).total_seconds()
        b.plot(s, example.iloc[:, 0], color=INK, lw=1, label="command")
        b.plot(s, example.iloc[:, 1], color=OPEN, lw=1.5, label="pot")
        b.set_xlabel(f"seconds from {example.index[0]:%Y-%m-%d %H:%M:%S}")
        b.set_ylabel("turns")
        b.legend(frameon=False)
    b.set_title("Largest move", color=INK)
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _summary(moves: pd.DataFrame) -> pd.DataFrame:
    """Median, IQR and n of speed and delay per valve x direction."""
    rows = []
    for (valve, direction), g in moves.groupby(["valve", "direction"]):
        s = g.speed_turns_s
        rows.append(dict(valve=valve, direction=direction, n=len(g), median_turns_s=round(s.median(), 4),
                         q25=round(s.quantile(0.25), 4), q75=round(s.quantile(0.75), 4),
                         delay_median_s=round(g.delay_s.median(), 2)))
    return pd.DataFrame(rows, columns=["valve", "direction", "n", "median_turns_s", "q25", "q75", "delay_median_s"])


def valve_speed_section(ctx: Context) -> Section:
    """Valve speeds (run, bypass, GV bypass) and the clock check, from the raw files of the train windows.

    Writes valve_moves.csv and plots/valve_moves.png into `ctx.out`. Raises if the clock check fails or
    cannot be made (the lags of every later step depend on it)."""
    valve, gvb_raw = ctx.raw("fridge_valve"), ctx.raw("GVBypass")
    moves = pd.concat([valve_moves(valve, cmd, pot, valve=tag)
                       for tag, cmd, pot in (("rv", "Run Valve", "RV Pot"), ("bv", "Bypass Valve", "BV Pot"))],
                      ignore_index=True)
    gvb = gvb_moves(gvb_raw, nose=valve["Nose LHe Level"])
    moves.to_csv(ctx.out / "valve_moves.csv", index=False)

    store = pd.read_parquet(ctx.dataset / "train.parquet", columns=["act__rv_pos_turns"])["act__rv_pos_turns"]
    clock = clock_check(valve["RV Pot"], store)
    if not clock["ok"]:
        raise RuntimeError(
            f"Clock check failed: {clock['n_minutes']} moving minutes compared (need {MIN_MOVING_MINUTES}), raw RV Pot "
            f"minute means differ from the store by a median of {clock['median_abs_diff']:.3f} turns "
            f"(limit {clock['tol']}). A UTC/Central slip, or no overlap: the clock is unverified.")

    example = None
    if len(moves):
        big = moves.loc[moves.d_turns.abs().idxmax()]
        pair = ["Run Valve", "RV Pot"] if big.valve == "rv" else ["Bypass Valve", "BV Pot"]
        example = valve.loc[big.t_cmd - pd.Timedelta(seconds=20):big.t_cmd + pd.Timedelta(seconds=90), pair]
    plot_valve_moves(moves, example, ctx.out / "plots" / "valve_moves.png")

    consts = speed_constants(moves, gvb)
    kept = gvb_kept(gvb)
    gmax = next(c for c in consts if c.name == "gvb_speed_p95")
    gassumed = next(c for c in consts if c.name == "gvb_speed_max")
    gmed = next(c for c in consts if c.name == "gvb_speed_median")
    n_short = int(((gvb.t_end - gvb.t_start).dt.total_seconds() < GVB_MIN_RUN_S).sum()) if len(gvb) else 0
    n_dry = int(gvb["nose_pct"].le(DRY_NOSE_PCT).sum()) if len(gvb) else 0
    gv_row = (f"{len(gvb)} monotone runs of >= 0.02 turns; {n_short} last under {GVB_MIN_RUN_S:g} s (1-3 samples: their slope is "
              f"set by the 1.6 s resolution) and {n_dry} start with the nose level at or below {DRY_NOSE_PCT:g} % (a dry fridge, "
              f"where the bypass is not being controlled). {len(kept)} runs are kept: median {gmed.value:.3f} turns/s, "
              f"p95 {gmax.value:.3f} turns/s." if gmax.status == "measured" else
              f"{len(gvb)} monotone runs, {len(kept)} kept (>= {GVB_MIN_RUN_S:g} s, not in a dry fridge): too few.")
    above = (gmax.status == "measured" and gassumed.status == "assumed" and gmax.value > gassumed.value)
    confirm = ([f"`gvb_speed_p95` = {gmax.value:.3f} turns/s is above the assumed `gvb_speed_max` = {gassumed.value:.3f} "
                "turns/s (same drive as RV): the assumption does not hold"] if above else [])
    check = (f"{clock['n_minutes']} minutes where the pot moved, median |raw minute mean - store mean| = "
             f"{clock['median_abs_diff']:.4f} turns (limit {clock['tol']}): OK")
    mine = pd.DataFrame([vars(c) for c in consts if c.name.startswith(("rv_", "bv_", "valve_"))]).drop(columns=["unit"])
    body = "\n".join([
        f"Raw files: {len(valve)} fridge_valve and {len(gvb_raw)} GVBypass samples (about 1.6 s) inside the "
        "L06 and L07 windows (rows outside them are dropped, so a window edge is a gap). A move is a command change of at least 0.2 turns; speed = 0.8 * |d pot| / (10-90 % time). "
        "Gaps longer than 5 s between samples are never bridged.",
        "", f"**Clock check (raw vs store, RV Pot):** {check}", "",
        "### Run and bypass valves", "", md_table(_summary(moves), "_no moves_\n"),
        "The command channel is itself a rate-limited ramp, and the pot is already moving at the first changed "
        "command sample. So `valve_cmd_delay` is 0 s here: it is below the 1.6 s raw resolution and is **not** an "
        "actuation lag. The valve speed equals the command's ramp rate.", "",
        "### Constants", "", md_table(mine), "",
        "### GV bypass (no command channel)", "", gv_row,
        "`gvb_speed_p95` is the 95th percentile of those speeds, **resolution-limited**: a lower bound on the motor speed, "
        "not a measurement of it. The GV bypass logs no command, so its top speed cannot be measured: `gvb_speed_max` is "
        f"**assumed** equal to the RV speed ({gassumed.value:.3f} turns/s; Jay, 2026-12-14: all three valves use the same "
        "drive)" + (", and the p95 is below it, as it should be." if gassumed.status == "assumed" and not above else "."), "",
        "![valve moves](plots/valve_moves.png)", ""])
    return Section("Valve speeds", body, consts, confirm=confirm)
