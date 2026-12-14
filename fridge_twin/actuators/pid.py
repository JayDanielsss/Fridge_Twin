"""The GV-bypass PID as an ideal tracker (#28): how fast the fridge pressure followed a new set point in 2024.

The environment emulates the 2024 pressure PID as an ideal tracker (pressure moves to the set point with the dynamics
measured here). Steps are changes of the inferred set point in `setpoint_segments.csv` (L06 + L07, confidence medium
or better): pid -> pid with a different set point, and manual -> pid. The way the real PID differed from an ideal
one (hold-mode sawtooth, instability episodes) is documented, not emulated.

Time is handled by timestamp: every series sits on a full 1 min grid, so a missing minute is NaN and never shifts positions.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ..dataset.setpoint import fridge_pressure  # noqa: E402
from ..util import CENTRAL, MIN, in_intervals, md_table, true_runs  # noqa: E402
from . import TRAIN_LOADS, Context, Section, skip_warning  # noqa: E402
from .constants import MIN_EVENTS, Constant  # noqa: E402
from .speeds import GVB_NOISE  # noqa: E402

CONF_RANK = {"medium": 1, "high": 2}           # `low` and `transition` never qualify
GAP_MAX_MIN = 30                               # a step needs the previous segment to end within this many minutes
BASELINE_MIN = 5                               # pressure before the step: median of these minutes
WINDOW_MAX_MIN = 240                           # a step is followed at most this long (or to the end of its segment)
BAND_PCT, BAND_TORR = 0.05, 2.0                # settling band: the larger of 5 % of the set point and 2 Torr
SAT_TOL_TURNS = 0.01                           # the valve is "at a limit" within this of its max or of 0 (pot noise ~0.005)
SAT_RUN_MIN = 3                                # ... for this many minutes in a row
SAT_HORIZON_MIN = 60                           # saturation is looked for until settling, at most this long
SAW_MIN_MIN, SAW_SKIP_MIN = 60, 15             # sawtooth: segments of at least 60 min, first 15 min (the step) left out
SAW_PERIOD_RANGE = (3.0, 30.0)                 # minutes; slower swings are the fill and set-point changes, not hold
SAW_TREND_MIN = 61                             # slow trend taken out with a centred rolling median of this many minutes
BAND_SPLIT_TORR = 50.0                         # set-point bands for the constants: below / at or above
BAND_DIFF = 0.5                                # bands are split only if their medians differ by more than 50 %
INSTAB_PCT = 5                                 # instabilities flag the top this-many percent of segments by amplitude
NOSE_HIGH_PCT = 95.0                           # a flagged episode at or above this nose level does not match "nose level dropped"
SAW_INTERP_LIMIT = 5                           # minutes of gap bridged by interpolation in the sawtooth; longer gaps are left out
FULL_OPEN_TURNS = 0.23                         # GV bypass at or above this is fully open (~0.237): a hand move, not the PID
LARGE_FACTOR = 10                              # a segment is large when its amplitude is above this times the median segment amplitude
STEP_COLS = ["step_id", "t", "sp_from", "sp_to", "rise_min", "settle_min", "overshoot_pct", "saturated", "settle_censored"]
SAW_COLS = ["segment_id", "period_min", "amplitude_turns", "nose_pct_median"]


# --------------------------------------------------------------------------- inputs

def _segments(segments: pd.DataFrame) -> pd.DataFrame:
    """L06 + L07 rows only (L08 never), times as tz-aware Central, in time order."""
    s = segments[segments["load"].isin(TRAIN_LOADS)].copy()
    for c in ("start", "end"):
        s[c] = pd.to_datetime(s[c], utc=True).dt.tz_convert(CENTRAL)
    return s.sort_values(["load", "start"]).reset_index(drop=True)


def _qualifying_pid(s: pd.DataFrame, min_conf: str) -> pd.Series:
    return (s["mode"] == "pid") & (s["confidence"].map(CONF_RANK).fillna(0) >= CONF_RANK[min_conf])


def _grid(series: pd.Series) -> pd.Series:
    """The series on a full 1 min grid (missing minutes NaN)."""
    s = series[~series.index.duplicated()].sort_index()
    return s.reindex(pd.date_range(s.index.min(), s.index.max(), freq="1min", tz=s.index.tz))


def _pressure(df: pd.DataFrame) -> pd.Series:
    return _grid(fridge_pressure(df["obs__fridge_1000_torr"], df["obs__fridge_100_torr"]))


# --------------------------------------------------------------------------- valve limits and steps

def valve_limits(df: pd.DataFrame, segments: pd.DataFrame, min_conf: str = "medium") -> tuple[float, float]:
    """Observed (min, max) of `act__gvb_pos_turns` inside the qualifying pid segments; (NaN, NaN) if there are none."""
    s = _segments(segments)
    s = s[_qualifying_pid(s, min_conf)]
    valve = df["act__gvb_pos_turns"]
    v = valve[in_intervals(valve.index, s.start, s.end)].dropna()
    return (float(v.min()), float(v.max())) if len(v) else (np.nan, np.nan)


def _saturated(valve: pd.Series, limits: tuple[float, float]) -> bool:
    lo, hi = limits
    if np.isnan(hi):
        return False
    at_limit = ((valve >= hi - SAT_TOL_TURNS) | (valve <= SAT_TOL_TURNS)).to_numpy()
    return any(b - a >= SAT_RUN_MIN for a, b in true_runs(at_limit))


def _one_step(p: pd.Series, valve: pd.Series, t: pd.Timestamp, end: pd.Timestamp, sp_to: float,
              limits: tuple[float, float]) -> dict:
    base = p[t - BASELINE_MIN * MIN:t - MIN].median()
    win = p[t:min(end, t + WINDOW_MAX_MIN * MIN)].dropna()
    out = dict(rise_min=np.nan, settle_min=np.nan, overshoot_pct=np.nan, saturated=False, settle_censored=False)
    delta = sp_to - base
    band = max(BAND_PCT * abs(sp_to), BAND_TORR)
    if np.isnan(base) or len(win) < 2 or abs(delta) <= band:
        return out
    frac = (win - base) / delta
    hit10 = frac.index[(frac >= 0.1).to_numpy()]
    if len(hit10):
        hit90 = frac.index[(frac >= 0.9).to_numpy() & (frac.index >= hit10[0])]
        if len(hit90):
            out["rise_min"] = (hit90[0] - hit10[0]) / MIN
    outside = (win - sp_to).abs() > band
    if not outside.iloc[-1]:                                                  # still outside at the end: it never settled
        out["settle_min"] = ((outside[outside].index[-1] + MIN) - t) / MIN if outside.any() else 0.0
    out["overshoot_pct"] = float(max(0.0, ((win - sp_to) * np.sign(delta)).max() / abs(delta) * 100))
    until = t + (out["settle_min"] if not np.isnan(out["settle_min"]) else SAT_HORIZON_MIN) * MIN
    out["saturated"] = _saturated(valve[t:min(until, t + SAT_HORIZON_MIN * MIN)].dropna(), limits)
    if out["settle_min"] >= (win.index[-1] - t) / MIN - 1:                    # outside to the last minute of the window: the
        out["settle_min"], out["settle_censored"] = np.nan, True              # data ends before it settles, so no time is measured
    return out


def _step_rows(df: pd.DataFrame, segments: pd.DataFrame, min_conf: str) -> list[tuple[dict, pd.Timestamp]]:
    """(step fields, end of the segment that follows the step) for every step; fields without the timings."""
    s = _segments(segments)
    ok = _qualifying_pid(s, min_conf)
    rows = []
    for i in range(1, len(s)):
        a, b = s.iloc[i - 1], s.iloc[i]
        if not ok.iloc[i] or a["load"] != b["load"] or b["start"] - a["end"] > GAP_MAX_MIN * MIN:
            continue
        if a["mode"] == "pid" and not (ok.iloc[i - 1] and a["p_setpoint_torr"] != b["p_setpoint_torr"]):
            continue
        rows.append((dict(t=b["start"], sp_from=float(a["p_setpoint_torr"]), sp_to=float(b["p_setpoint_torr"])), b["end"]))
    return rows


def pid_steps(df: pd.DataFrame, segments: pd.DataFrame, min_conf: str = "medium") -> pd.DataFrame:
    """One row per set-point step: rise (10 -> 90 %), settling (last time outside the band, to the end of the segment),
    overshoot and whether the valve sat at a limit; NaN timings where the step never got there. A settling time that
    reaches the end of its window (outside the band until the last minute or the one before) is censored: NaN, with
    `settle_censored` True."""
    p, valve = _pressure(df), _grid(df["act__gvb_pos_turns"])
    limits = valve_limits(df, segments, min_conf)
    rows = []
    for k, (f, end) in enumerate(_step_rows(df, segments, min_conf)):
        rows.append(dict(step_id=k, **f, **_one_step(p, valve, f["t"], end, f["sp_to"], limits)))
    return pd.DataFrame(rows, columns=STEP_COLS)


# --------------------------------------------------------------------------- the gap: sawtooth and instabilities

def _saw_one(v: pd.Series) -> tuple[float, float]:
    """(period, robust peak-to-peak: 5th to 95th percentile) of the valve minus its 61 min rolling median; the period is the FFT peak within SAW_PERIOD_RANGE."""
    v = v.interpolate(limit_area="inside", limit=SAW_INTERP_LIMIT).dropna()
    if len(v) < SAW_MIN_MIN - SAW_SKIP_MIN:
        return np.nan, np.nan
    y = (v - v.rolling(SAW_TREND_MIN, center=True, min_periods=1).median()).to_numpy()
    n_fft = 8 * len(y)                                                        # zero padding: finer period grid
    spec = np.abs(np.fft.rfft(y * np.hanning(len(y)), n_fft))
    freq = np.fft.rfftfreq(n_fft, d=1.0)                                      # cycles per minute
    use = (freq >= 1 / SAW_PERIOD_RANGE[1]) & (freq <= 1 / SAW_PERIOD_RANGE[0])
    period = 1.0 / freq[use][np.argmax(spec[use])] if use.any() else np.nan
    return float(period), float(np.percentile(y, 95) - np.percentile(y, 5))


def sawtooth(df: pd.DataFrame, segments: pd.DataFrame, min_conf: str = "medium") -> pd.DataFrame:
    """Per qualifying pid segment of at least 60 min (its first 15 min left out): FFT-peak period and peak-to-peak of
    the detrended valve (minus its 61 min rolling median), with the median nose level.

    The segment is cut at the first minute the valve is fully open (`FULL_OPEN_TURNS`): an operator fully opens the
    GV bypass by hand after a TE hold or for a fill, and that move (and whatever follows it) is not PID oscillation."""
    s = _segments(segments)
    s = s[_qualifying_pid(s, min_conf) & ((s.end - s.start) / MIN + 1 >= SAW_MIN_MIN)]
    valve, nose = _grid(df["act__gvb_pos_turns"]), df["obs__nose_lhe_pct"]
    rows = []
    for r in s.itertuples():
        v = valve[r.start + SAW_SKIP_MIN * MIN:r.end]
        full = v.index[v >= FULL_OPEN_TURNS]
        if len(full):
            v = v[:full[0] - MIN]
        period, amp = _saw_one(v)
        rows.append(dict(segment_id=r.segment_id, period_min=period, amplitude_turns=amp,
                         nose_pct_median=float(nose[r.start:r.end].median())))
    return pd.DataFrame(rows, columns=SAW_COLS)


def instabilities(df: pd.DataFrame, segments: pd.DataFrame, min_conf: str = "medium") -> pd.DataFrame:
    """The sawtooth rows whose oscillation amplitude is above the 95th percentile of all of them (needs 3 or more segments)."""
    saw = sawtooth(df, segments, min_conf).dropna(subset=["amplitude_turns"])
    if len(saw) < MIN_EVENTS:
        return saw.iloc[0:0]
    return saw[saw.amplitude_turns > saw.amplitude_turns.quantile(1 - INSTAB_PCT / 100)].reset_index(drop=True)


def large_segments(saw: pd.DataFrame) -> pd.DataFrame:
    """The sawtooth rows with amplitude above `LARGE_FACTOR` times the median segment amplitude (needs 3 or more segments).
    Unlike `instabilities` this is absolute to the load: a calm load has none."""
    saw = saw.dropna(subset=["amplitude_turns"])
    if len(saw) < MIN_EVENTS:
        return saw.iloc[0:0]
    return saw[saw.amplitude_turns > LARGE_FACTOR * saw.amplitude_turns.median()].reset_index(drop=True)


def _range(lo: float, hi: float, fmt: str, unit: str) -> str:
    """One value when lo == hi, else 'lo to hi'."""
    return f"{lo:{fmt}}{unit}" if lo == hi else f"{lo:{fmt}} to {hi:{fmt}}{unit}"


def nose_clause(inst: pd.DataFrame) -> str:
    """What the flagged episodes say about the logs' 'unstable as the nose level dropped' (data-driven)."""
    nose = inst.nose_pct_median.dropna()
    if not len(inst):
        return "No episode was flagged, so the data neither supports nor contradicts that description."
    if not len(nose):
        return "The nose level of the flagged episodes is unknown, so the data cannot be compared with that description."
    where = f"nose level {_range(nose.min(), nose.max(), '.0f', ' %')}"
    if nose.min() >= NOSE_HIGH_PCT:
        return f"In L06+L07 the flagged episodes occurred at {where}, which does not match a falling nose."
    return f"In L06+L07 the flagged episodes occurred at {where}, so some are consistent with a dropping nose level."


def confirm_line(n_segments: int, inst: pd.DataFrame, large: pd.DataFrame | None = None, median_amp: float = np.nan) -> str:
    """The relative top-5 % flag, and (with `large`) every segment above `LARGE_FACTOR` times the median amplitude `median_amp`."""
    out = f"PID instability episodes (relative, top {INSTAB_PCT} % of {n_segments} segments): {len(inst)}"
    if len(inst):
        nose = inst.nose_pct_median.dropna()
        nose_txt = f"nose level {_range(nose.min(), nose.max(), '.0f', ' %')}" if len(nose) else "nose level unknown"
        out += f", amplitude {_range(inst.amplitude_turns.min(), inst.amplitude_turns.max(), '.3f', ' turns')}, {nose_txt}"
    if large is None:
        return out
    base = (f"the median segment amplitude is {median_amp:.3f} turns, {median_amp / GVB_NOISE:.1f} x the {GVB_NOISE:g}-turn dither, "
            "so most segments sit at the dither level")
    if not len(large):
        return f"{out}; {base}; no segment is above {LARGE_FACTOR} x the median"
    nose = large.nose_pct_median.dropna()
    nose_txt = f", nose level {_range(nose.min(), nose.max(), '.0f', ' %')}" if len(nose) else ""
    return (f"{out}; {base}; {len(large)} segments are above {LARGE_FACTOR} x the median ({', '.join(large.segment_id)}: amplitude "
            f"{_range(large.amplitude_turns.min(), large.amplitude_turns.max(), '.3f', ' turns')}{nose_txt}): comparable episodes, "
            "not only the top-5 % flag")


# --------------------------------------------------------------------------- constants

def _median_constant(name: str, vals: pd.Series, method: str) -> Constant:
    vals = vals.dropna()
    if len(vals) < MIN_EVENTS:
        return Constant(name, np.nan, "min", len(vals), np.nan, method + f"; fewer than {MIN_EVENTS} steps", "not_enough_data")
    return Constant(name, float(vals.median()), "min", len(vals), float(vals.quantile(.75) - vals.quantile(.25)), method, "measured")


def pid_constants(steps: pd.DataFrame, limits: tuple[float, float], n_segments: int = 0) -> list[Constant]:
    """Median rise and settling time over the unsaturated steps (plus a `_low` / `_high` row per set-point band where the
    band medians differ by more than 50 %), and the observed valve limits."""
    free = steps[~steps.saturated.astype(bool)]
    out, extra, limit_rows = [], [], []
    for name, col in (("pid_rise_time_min", "rise_min"), ("pid_settling_time_min", "settle_min")):
        method = f"median {col} of unsaturated set-point steps (L06+L07)"
        out.append(_median_constant(name, free[col], method))
        low, high = free[free.sp_to < BAND_SPLIT_TORR][col].dropna(), free[free.sp_to >= BAND_SPLIT_TORR][col].dropna()
        if len(low) >= MIN_EVENTS and len(high) >= MIN_EVENTS and \
                abs(low.median() - high.median()) > BAND_DIFF * min(low.median(), high.median()):
            extra += [_median_constant(f"{name}_low", low, method + f"; set point below {BAND_SPLIT_TORR:g} Torr"),
                      _median_constant(f"{name}_high", high, method + f"; set point at or above {BAND_SPLIT_TORR:g} Torr")]
    for name, v in (("gvb_min_turns", limits[0]), ("gvb_max_turns", limits[1])):
        ok = not np.isnan(v) and n_segments >= MIN_EVENTS
        limit_rows.append(Constant(name, float(v) if ok else np.nan, "turns", n_segments, np.nan,
                           "observed extreme of act__gvb_pos_turns in pid segments (L06+L07)",
                           "measured" if ok else "not_enough_data"))
    return out + extra + limit_rows


# --------------------------------------------------------------------------- plot and section

def plot_steps(df: pd.DataFrame, segments: pd.DataFrame, steps: pd.DataFrame, path: Path, min_conf: str = "medium") -> None:
    p = _pressure(df)
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2))
    for r in steps.itertuples():
        base = p[r.t - BASELINE_MIN * MIN:r.t - MIN].median()
        win = p[r.t:r.t + 120 * MIN]
        if np.isnan(base) or abs(r.sp_to - base) <= BAND_TORR:
            continue
        a.plot((win.index - r.t) / MIN, (win - base) / (r.sp_to - base), lw=0.9, color="#c0392b" if r.saturated else "#2c7fb8")
    a.axhline(1, color="grey", lw=0.6)
    a.axhspan(0.1, 0.9, color="grey", alpha=0.08)
    a.set(xlabel="minutes after the step", ylabel="fraction of the step", ylim=(-0.3, 1.6),
          title="Pressure response (red: valve saturated)")
    ok = steps.dropna(subset=["rise_min"])
    b.scatter(ok.sp_to, ok.rise_min, label="rise 10-90 %", color="#2c7fb8")
    b.scatter(steps.sp_to, steps.settle_min, label="settling", color="#e08214", marker="s")
    if len(steps):
        b.set_xscale("log")
        b.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    b.set(xlabel="new set point (Torr)", ylabel="minutes", title="Timing by set point")
    b.legend()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


NAMES = ("pid_rise_time_min", "pid_settling_time_min", "gvb_min_turns", "gvb_max_turns")


def pid_section(ctx: Context) -> Section:
    """Steps, valve limits, the sawtooth and instability episodes from `train.parquet` and `setpoint_segments.csv`;
    writes pid_steps.csv, pid_sawtooth.csv and plots/pid_steps.png into `ctx.out`."""
    need = {"train.parquet": ctx.dataset / "train.parquet", "setpoint_segments.csv": ctx.dataset / "setpoint_segments.csv"}
    missing = [k for k, v in need.items() if not v.exists()]
    if missing:
        skip_warning("pid", [need[k] for k in missing])
        body = f"Skipped: input missing ({', '.join(missing)}). Run the dataset tool first.\n"
        return Section("PID: ideal tracker and its gap", body, [
            Constant(n, np.nan, "min" if n.startswith("pid") else "turns", 0, np.nan, "inputs missing", "not_enough_data")
            for n in NAMES])
    cols = ["act__gvb_pos_turns", "obs__fridge_1000_torr", "obs__fridge_100_torr", "obs__nose_lhe_pct"]
    df = pd.read_parquet(need["train.parquet"], columns=cols)
    seg = pd.read_csv(need["setpoint_segments.csv"])
    steps = pid_steps(df, seg)
    limits = valve_limits(df, seg)
    saw = sawtooth(df, seg)
    inst = instabilities(df, seg)
    s = _segments(seg)
    n_seg = int(_qualifying_pid(s, "medium").sum())
    const = pid_constants(steps, limits, n_seg)
    steps.to_csv(ctx.out / "pid_steps.csv", index=False)
    saw.to_csv(ctx.out / "pid_sawtooth.csv", index=False)
    plot_steps(df, seg, steps, ctx.out / "plots" / "pid_steps.png")

    timed = steps.dropna(subset=["rise_min", "settle_min"])
    free = steps[~steps.saturated.astype(bool)]
    shown = steps.assign(t=pd.to_datetime(steps.t, utc=True).dt.tz_convert(CENTRAL).dt.strftime("%Y-%m-%d %H:%M")).round(1)
    sawn = saw.dropna(subset=["amplitude_turns"])
    large = large_segments(saw)
    flagged = pd.concat([inst, large]).drop_duplicates("segment_id")      # the top-5 % flag and every large segment
    med_amp = float(sawn.amplitude_turns.median()) if len(sawn) else float("nan")
    body = "\n".join([
        f"Train data only (L06 + L07). The environment's PID is an ideal tracker: pressure moves to the set point with the "
        f"dynamics below, and the valve stops at its observed limits. A step is a change of the inferred set point to a "
        f"`pid` segment of confidence medium or high, from a `pid` segment with a different set point or from a `manual` "
        f"segment, when the previous segment ends within {GAP_MAX_MIN} min. Pressure is the Fridge/100 gauge below 100 Torr, "
        f"else Fridge/1000. Rise = 10 to 90 % of the way from the median of the {BASELINE_MIN} min before to the new set "
        f"point; settling = time after which it stays within the larger of {BAND_PCT:.0%} of the set point and "
        f"{BAND_TORR:g} Torr to the end of the segment (at most {WINDOW_MAX_MIN} min); NaN if it never does. Saturated = valve "
        f"within {SAT_TOL_TURNS} turns of its max or of 0 for {SAT_RUN_MIN} min in a row before settling (at most "
        f"{SAT_HORIZON_MIN} min). Constants use unsaturated steps only.", "",
        f"### Steps: {len(steps)} found, {len(timed)} with a rise and a settling time, {len(free)} unsaturated", "",
        f"{int(steps.settle_censored.sum())} settling times ran to the end of their window (the step was still outside the band in "
        "its last minute): they are censored, left blank and flagged `settle_censored`, not counted as a settling time.", "",
        md_table(shown.drop(columns="step_id")),
        "![pid steps](plots/pid_steps.png)", "",
        "### Valve limits", "",
        f"Observed in {n_seg} pid segments: min {limits[0]:.3f}, max {limits[1]:.3f} turns. The tracker stops there.", "",
        "### Gap to an ideal tracker (documented, not emulated)", "",
        (f"Over {len(sawn)} pid segments of at least {SAW_MIN_MIN} min the valve oscillation has a median period of "
         f"{sawn.period_min.median():.1f} min (FFT peak of the detrended valve, {SAW_PERIOD_RANGE[0]:g} to "
         f"{SAW_PERIOD_RANGE[1]:g} min) and a median peak-to-peak (5th-95th percentile) amplitude of {med_amp:.3f} turns, "
         f"{med_amp / GVB_NOISE:.1f} x the {GVB_NOISE:g}-turn quantisation dither. Most segments sit at the dither level: the valve "
         f"was close to still in hold. {len(large)} of {len(sawn)} are above {LARGE_FACTOR} x the median "
         f"({', '.join(large.segment_id) or 'none'}); the largest amplitude is {sawn.amplitude_turns.max():.3f} turns."
         if len(sawn) else "No pid segment is long enough for a sawtooth estimate."), "",
        "### Sawtooth per segment (largest amplitude first)", "",
        md_table(sawn.sort_values("amplitude_turns", ascending=False).round(3), "_none_\n"),
        f"### Instability episodes (top {INSTAB_PCT} % by amplitude, {len(inst)})", "",
        md_table(inst.round(3)), "",
        f"Instabilities are relative: they flag the top {INSTAB_PCT} % of segments by oscillation amplitude, whatever the amplitude "
        f"(a calm load still has its top {INSTAB_PCT} %), so read the amplitudes, not the count. The confirm list therefore also "
        f"names every segment above {LARGE_FACTOR} x the median amplitude.", "",
        "The logs describe the PID going unstable as the nose level dropped and being re-tuned repeatedly; the table "
        f"gives the nose level of each episode. {nose_clause(flagged)} A fitted PI controller with deadband and rate limit is a follow-up.", "",
        "### Constants", "", md_table(pd.DataFrame([vars(c) for c in const])[["name", "value", "unit", "n_events", "spread", "status"]].round(3))])
    confirm = [confirm_line(len(sawn), inst, large, med_amp)]
    return Section("PID: ideal tracker and its gap", body, const, confirm)
