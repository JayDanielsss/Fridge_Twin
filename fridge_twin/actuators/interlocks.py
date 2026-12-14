"""Interlock check (#26): did the 2024 fill timer and Heat-Ex Top interlock act? The data decides.

A *close* is the run or bypass command dropping to <= `CLOSED_TURNS` after being open, found in the raw
~1.6 s samples. A close by an interlock and a close by an operator look the same in the command channel, so
no single close is attributed: the timer verdict rests on closes that cluster at one elapsed time while no
logbook entry or mention is near them (`timer_verdict`), the Heat-Ex Top verdict on its procedure signature: a trip
sets the bypass to 0.5 turns when the sensor reaches 1400 ohm (`heatex_verdict`).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .. import sources as S  # noqa: E402
from ..util import CENTRAL, md_table, true_runs  # noqa: E402
from . import Context, Section  # noqa: E402
from .constants import MIN_EVENTS, Constant  # noqa: E402
from .decisions import HEATEX_DEFAULT  # noqa: E402
from .speeds import CMD_CHANGE, INK, MAX_DT_S, OPEN  # noqa: E402

CLOSED_TURNS = 0.05          # a command at or below this is closed
RUN_GAP_S = 30.0             # an open run is broken by a longer gap; the logger's usual 9 s gaps are not (a gap hides nothing then)
PAIR_S = 30.0                # RV and BV closes this close together are one close of both valves
NEAR_LOG = pd.Timedelta(minutes=15)
HEX_WINDOW = pd.Timedelta(minutes=2)
HEX_WET_OHM = 1400.0         # Heat-Ex Top reads this or more when liquid reaches it
MIN_TIMER_MIN = 2.0          # a clock reading shorter than this (a pulse, a command right before the close) is no timer limit
CLUSTER_MIN = 1.0            # minutes: closes within this spread are one cluster
CANDIDATE_LIMIT_MIN = 10.0   # no cluster: openings are tested against N022/N081, which both closed after about 10 min
PAST_LIMIT_MIN = 1.0         # an opening runs "past" the limit when quiet for more than limit + this
FILL_TURNS = 1.4             # below this a valve is a trickle feed (the labels' own boundary), not a fill
HEX_TRIP_S = 120.0           # close at most this long after the stamp of the minute whose mean first reached 1400 ohm
TRIP_TURNS = 0.5             # a Heat-Ex Top trip sets the bypass here (Fridge Fill Procedure); the operator then sets 0
TRIP_TOL = 0.05
INFORMATIVE_S = 120.0        # a command this long after the opening ramp lets the two timer clocks be told apart
NAMED = ("N022", "N081")     # the two ~10 min closes of the issue, named by the case ids of rag_answers.json

CLOSE_COLUMNS = ["close_id", "t", "valves", "both_within_30s", "open_s", "since_cmd_s", "position_after",
                 "heat_ex_top_max_2min", "logbook_ids", "operator_logged", "fill_start"]
OPENING_COLUMNS = ["t", "valve", "peak_turns", "open_s", "quiet_s", "closed"]
TAG = {"Run Valve": "RV", "Bypass Valve": "BV"}


# --------------------------------------------------------------------------- raw scan

def _scan(raw: pd.DataFrame, col: str) -> tuple[list[dict], list[dict]]:
    """(closes, openings) of one valve command channel.

    Only runs that start and end inside the data count (a run that starts at the first sample, or at
    either side of a gap longer than `RUN_GAP_S`, has an unknown opening). The step into and out of
    `CLOSED_TURNS` must be one sample (`MAX_DT_S`): a close is never bridged over missing data."""
    if raw.empty:
        return [], []
    t = (raw.index - raw.index[0]).total_seconds().to_numpy()
    c = raw[col].to_numpy(float)
    dt = np.diff(t)
    cuts = np.concatenate([[0], np.flatnonzero(dt > RUN_GAP_S) + 1, [len(t)]])
    closes, openings = [], []
    for s, e in zip(cuts[:-1], cuts[1:]):
        for a0, b0 in true_runs(c[s:e] > CLOSED_TURNS):
            a, b = s + a0, s + b0                                   # open samples a..b-1; b is the first closed one
            if a0 == 0 or dt[a - 1] > MAX_DT_S:
                continue                                            # it was already open (or the opening is not seen)
            closed = b < e and dt[b - 1] <= MAX_DT_S
            end = b if closed else b - 1
            moved = np.flatnonzero(np.abs(np.diff(c[a - 1:end + 1])) > CMD_CHANGE) + a     # sample indices that changed
            quiet_s = float(np.diff(t[np.concatenate([moved, [end]])]).max()) if len(moved) else float("nan")
            openings.append(dict(t=raw.index[a], valve=TAG[col], peak_turns=float(c[a:b].max()),
                                 open_s=float(t[end] - t[a]), quiet_s=quiet_s, closed=closed))
            if not closed:
                continue
            i = b                                                   # walk back up the closing ramp to its first sample
            while i - 1 > a and c[i - 1] - c[i] > CMD_CHANGE and t[i] - t[i - 1] <= MAX_DT_S:
                i -= 1
            last = moved[moved <= i]
            after = c[(t >= t[b]) & (t <= t[b] + 30.0)]
            closes.append(dict(valve=TAG[col], t=raw.index[i], t_done=raw.index[b], open_s=float(t[i] - t[a]),
                               since_cmd_s=float(t[i] - t[last[-1]]) if len(last) else float("nan"),
                               position_after=float(np.median(after))))
    return closes, openings


def openings(raw: pd.DataFrame) -> pd.DataFrame:
    """One row per complete opening of RV or BV: peak position, length, and the longest stretch with no
    commanded change (`quiet_s`, up to the close or the last sample), `closed` False if it ran into a gap.
    RV and BV opened within 30 s of each other are one opening (the one that stayed quiet longer)."""
    rows = sorted((r for col in TAG for r in _scan(raw, col)[1]), key=lambda r: r["t"])
    kept: list[dict] = []
    for r in rows:                                  # RV and BV opened together are one opening: keep the quieter-longer one
        if kept and kept[-1]["valve"] != r["valve"] and (r["t"] - kept[-1]["t"]).total_seconds() <= PAIR_S:
            if (r["quiet_s"] if r["quiet_s"] == r["quiet_s"] else -1) > (kept[-1]["quiet_s"] if kept[-1]["quiet_s"] == kept[-1]["quiet_s"] else -1):
                kept[-1] = r
        else:
            kept.append(r)
    return pd.DataFrame(kept, columns=OPENING_COLUMNS)


def _times(series: pd.Series) -> pd.Series:
    """Naive logbook times read as Central; tz-aware ones left alone."""
    s = pd.to_datetime(series)
    return s.dt.tz_localize(CENTRAL, ambiguous="NaT", nonexistent="NaT") if s.dt.tz is None else s.dt.tz_convert(CENTRAL)


def _logbook_ids(t: pd.Timestamp, mentions: pd.DataFrame, entries: pd.DataFrame) -> list[str]:
    """Logbook entries whose referenced time (mentions: reference or stated start/end) or own time is within
    +/- `NEAR_LOG` of t, as 'LOG #id'."""
    ids: list[str] = []
    for col in ("ref_time", "stated_start", "stated_end"):
        if len(mentions) and col in mentions:
            when = _times(mentions[col])
            ids += list(mentions.entry[(when - t).abs() <= NEAR_LOG])
    if len(entries):
        ids += [f"{r.log} #{r.id}" for r in entries.itertuples() if abs(_times(pd.Series([r.date])).iloc[0] - t) <= NEAR_LOG]
    return list(dict.fromkeys(ids))


def _fill_starts(raw: pd.DataFrame) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """(start, end) of each period in which RV or BV was open: openings of the two valves that overlap, or
    start within `PAIR_S` of the other ending, are one fill."""
    spans = sorted((r["t"], r["t"] + pd.Timedelta(seconds=r["open_s"])) for col in TAG for r in _scan(raw, col)[1])
    merged: list[list[pd.Timestamp]] = []
    for a, b in spans:
        if merged and a <= merged[-1][1] + pd.Timedelta(seconds=PAIR_S):
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return [(a, b) for a, b in merged]


def closes(raw: pd.DataFrame, heat_ex_top: pd.Series, mentions: pd.DataFrame, entries: pd.DataFrame) -> pd.DataFrame:
    """One row per close of RV and/or BV (the two are one row when their closing ramps start within 30 s).

    t = start of the closing ramp; open_s = from the first sample above `CLOSED_TURNS` to t; since_cmd_s =
    from the last commanded change before the ramp to t; position_after = median command in the 30 s after
    the close; heat_ex_top_max_2min = max of the 1-minute Heat-Ex Top from 2 min before t to t;
    fill_start = when the open period (RV and/or BV, overlapping openings joined) containing the close began,
    so two closes at the end of one fill share it."""
    fills = _fill_starts(raw)
    rows = sorted((r for col in TAG for r in _scan(raw, col)[0]), key=lambda r: r["t"])
    merged: list[dict] = []
    for r in rows:
        prev = merged[-1] if merged else None
        if prev and prev["valves"] != r["valve"] and "+" not in prev["valves"] and (r["t"] - prev["t"]).total_seconds() <= PAIR_S:
            prev.update(valves="RV+BV", both_within_30s=True, position_after=max(prev["position_after"], r["position_after"]))
        else:
            merged.append(dict(r, valves=r.pop("valve"), both_within_30s=False))
    out = []
    for r in merged:
        t = r["t"]
        hex_win = heat_ex_top[(heat_ex_top.index >= t.floor("min") - HEX_WINDOW) & (heat_ex_top.index <= t)]
        ids = _logbook_ids(t, mentions, entries)
        fill = next((a for a, b in fills if a <= t <= b + pd.Timedelta(seconds=PAIR_S)), t)
        out.append(dict(t=t, valves=r["valves"], both_within_30s=r["both_within_30s"], open_s=r["open_s"],
                        since_cmd_s=r["since_cmd_s"], position_after=r["position_after"],
                        heat_ex_top_max_2min=float(hex_win.max()) if len(hex_win) else float("nan"),
                        logbook_ids="; ".join(ids), operator_logged=bool(ids), fill_start=fill))
    df = pd.DataFrame(out, columns=CLOSE_COLUMNS[1:])
    df.insert(0, "close_id", [f"C{i + 1:03d}" for i in range(len(df))])
    return df


# --------------------------------------------------------------------------- verdicts

def _cluster(minutes: pd.Series) -> pd.Series:
    """The largest group of values >= `MIN_TIMER_MIN` that fit in `CLUSTER_MIN` (the earliest on a tie)."""
    v = minutes.dropna()
    v = v[v >= MIN_TIMER_MIN].sort_values()
    best = v.iloc[:0]
    for i in range(len(v)):
        grp = v[(v >= v.iloc[i]) & (v <= v.iloc[i] + CLUSTER_MIN)]
        if len(grp) > len(best):
            best = grp
    return best


def timer_verdict(closes: pd.DataFrame, openings: pd.DataFrame) -> dict:
    """enabled / disabled / unknown for the fill timer, and whether a manual move restarts it.

    enabled: closes with no logged operator action cluster (spread <= 1 min, n >= 3) in time since opening
    or in time since the last command; the clock that clusters is the one the timer runs on.
    disabled: at least 3 fill-sized openings (peak >= `FILL_TURNS`) stay quiet (no command, no close) for
    longer than the limit (the cluster's, else `CANDIDATE_LIMIT_MIN`). Openings that outlast a cluster
    contradict it: closes that cluster while other fills run on are operator habit, so this wins over
    `enabled`. Neither is unknown. `resets_on_command` is None when the data cannot tell."""
    unl = closes[~closes.operator_logged.astype(bool)]
    by_open = _cluster(unl.set_index("close_id").open_s / 60.0)
    by_cmd = _cluster(unl.set_index("close_id").since_cmd_s / 60.0)
    best_n = max(len(by_open), len(by_cmd))
    nan = float("nan")
    enabled = best_n >= MIN_EVENTS
    resets, chosen = None, by_open
    if enabled:
        a, b = len(by_open) >= MIN_EVENTS, len(by_cmd) >= MIN_EVENTS
        if a and b:
            ids = set(by_open.index) | set(by_cmd.index)
            gap = (unl.set_index("close_id").loc[list(ids), "open_s"] - unl.set_index("close_id").loc[list(ids), "since_cmd_s"])
            if (gap > INFORMATIVE_S).any() and len(by_open) != len(by_cmd):
                resets, chosen = len(by_cmd) > len(by_open), (by_cmd if len(by_cmd) > len(by_open) else by_open)
        elif b:
            resets, chosen = True, by_cmd
        else:
            resets = False
    limit = (CANDIDATE_LIMIT_MIN if not enabled else float(chosen.median())) + PAST_LIMIT_MIN
    long_open = openings[(openings.peak_turns >= FILL_TURNS) & (openings.quiet_s > limit * 60.0)] if len(openings) else openings
    past = len(long_open) >= MIN_EVENTS
    clock = "time since the last command" if resets else "time since opening" if resets is False else "elapsed time"
    if past:
        seen = (f"the closes that cluster ({len(chosen)} at {chosen.median():.1f} min) are not a timer: " if enabled
                else f"no cluster among {len(unl)} unlogged closes; ")
        return dict(verdict="disabled", limit_min=nan, resets_on_command=None, n=len(long_open), spread_min=nan, member_ids=[],
                    evidence=f"{seen}{len(long_open)} fill openings stayed open with no command and no close for more than "
                             f"{limit:.1f} min (longest {long_open.quiet_s.max() / 60:.0f} min)")
    if enabled:
        return dict(verdict="enabled", limit_min=round(float(chosen.median()), 2), resets_on_command=resets, n=len(chosen),
                    spread_min=float(chosen.max() - chosen.min()), member_ids=list(chosen.index),
                    evidence=f"{len(chosen)} of {len(unl)} unlogged closes at {chosen.median():.1f} min of {clock} "
                             f"(spread {chosen.max() - chosen.min():.2f} min)")
    return dict(verdict="unknown", limit_min=nan, resets_on_command=None, n=best_n, spread_min=nan, member_ids=[],
                evidence=f"largest cluster of unlogged closes has {best_n} (need {MIN_EVENTS}); "
                         f"{len(long_open)} fill openings past {limit:.1f} min (need {MIN_EVENTS})")


def _stops_at_trip(bv: pd.Series) -> float | None:
    """The command value if the bypass command rests (two equal samples in a row) within `TRIP_TOL` of `TRIP_TURNS`."""
    v = bv.to_numpy()
    rest = np.flatnonzero((np.abs(np.diff(v)) < 1e-6) & (np.abs(v[1:] - TRIP_TURNS) <= TRIP_TOL))
    return float(v[rest[0] + 1]) if len(rest) else None


def heatex_verdict(bv: pd.Series, heat_ex_top: pd.Series, fills: list[tuple[pd.Timestamp, pd.Timestamp]] | None = None) -> dict:
    """enabled / disabled / unknown for the Heat-Ex Top interlock, from its signature in the Fridge Fill Procedure:
    when Heat-Ex Top reaches 1400 ohm "the software interlock sets [the bypass valve] at 0.5 turns automatically",
    and the operator then sets 0 by hand. A close straight to 0 is not a trip.

    A test is a wet crossing (the 1-min mean first at or above `HEX_WET_OHM`, the minute before dry) with the raw
    bypass command `bv` above `TRIP_TURNS` + `TRIP_TOL` at the crossing stamp. It trips if the command rests within
    `TRIP_TOL` of `TRIP_TURNS` within `HEX_TRIP_S` of the stamp. Crossings inside one of `fills` ((start, end)) count
    as one test per fill (tripped if any of them tripped). enabled: >= 3 tripped fills and no missed one; disabled:
    >= 3 missed and no tripped one; anything else is unknown. `n` counts the fills of the winning side (unknown: the
    larger side); `trip_turns` lists the rest positions of the trips."""
    wet = heat_ex_top >= HEX_WET_OHM
    one_minute = heat_ex_top.index.to_series().diff() == pd.Timedelta(minutes=1)
    crossing = wet & ~wet.shift(1, fill_value=True) & one_minute
    bv = bv[~bv.index.duplicated()].sort_index()
    tests: dict[object, list] = {}
    for t in crossing.index[crossing]:
        before = bv[:t]
        if not len(before) or before.iloc[-1] <= TRIP_TURNS + TRIP_TOL:
            continue
        stop = _stops_at_trip(bv[t - pd.Timedelta(seconds=60):t + pd.Timedelta(seconds=HEX_TRIP_S)])
        fill = next((a for a, z in (fills or []) if a <= t <= z), t)
        tests.setdefault(fill, []).append((t, stop))
    tripped = {f: [s for _, s in v if s is not None] for f, v in tests.items() if any(s is not None for _, s in v)}
    missed = [min(t for t, _ in v) for f, v in tests.items() if f not in tripped]
    trips = [s for v in tripped.values() for s in v]
    fmt = lambda ts: ", ".join(f"{x:%Y-%m-%d %H:%M}" for x in sorted(ts)) or "none"
    sides = (f"{len(tests)} fills where Heat-Ex Top went wet with the bypass above {TRIP_TURNS + TRIP_TOL:g} turns: "
             f"{len(tripped)} stopped at {TRIP_TURNS:g} turns ({fmt([min(t for t, _ in tests[f]) for f in tripped])}), "
             f"{len(missed)} did not ({fmt(missed)})")
    if len(tripped) >= MIN_EVENTS and not missed:
        return dict(verdict="enabled", n=len(tripped), trip_turns=trips, evidence=sides)
    if len(missed) >= MIN_EVENTS and not tripped:
        return dict(verdict="disabled", n=len(missed), trip_turns=[], evidence=sides)
    why = "contradictory evidence" if tripped and missed else f"fewer than {MIN_EVENTS} cases"
    return dict(verdict="unknown", n=max(len(tripped), len(missed)), trip_turns=[], evidence=f"{why}: {sides}")


def interlock_constants(timer: dict, heatex: dict, closes: pd.DataFrame) -> list[Constant]:
    """The constants.csv rows. Defaults: Heat-Ex Top always on (`decisions.HEATEX_DEFAULT`); fill timer on only if enabled.
    Verdict words are the `value` (a string); numbers stay numbers. `interlock_trip_position_turns` is the median
    rest position of the trips seen (the timer cluster's `position_after`, the Heat-Ex Top trips' `trip_turns`)
    when there are 3 or more, else the procedure value `TRIP_TURNS` for the bypass valve."""
    nan = float("nan")
    on = timer["verdict"] == "enabled"
    members = set(timer["member_ids"]) if on else set()
    pos = pd.concat([closes.loc[closes.close_id.isin(members), "position_after"],
                     pd.Series(heatex["trip_turns"] if heatex["verdict"] == "enabled" else [], dtype=float)])
    resets = {True: "yes", False: "no", None: "unknown"}[timer["resets_on_command"]]
    pos_ok = len(pos) >= MIN_EVENTS
    return [
        Constant("interlock_heatex_top_verdict", heatex["verdict"], "", heatex["n"], nan, heatex["evidence"], "verdict"),
        Constant("interlock_heatex_top_default", "on", "", heatex["n"], nan,
                 HEATEX_DEFAULT, "default"),
        Constant("interlock_fill_timer_verdict", timer["verdict"], "", timer["n"], nan, timer["evidence"], "verdict"),
        Constant("interlock_fill_timer_limit_min", timer["limit_min"] if on else nan, "min", timer["n"] if on else 0,
                 timer["spread_min"] if on else nan, "median elapsed time of the clustered unlogged closes",
                 "measured" if on else "not_enough_data"),
        Constant("interlock_fill_timer_resets_on_command", resets if on else nan, "", timer["n"] if on else 0, nan,
                 "which clock clusters: yes = time since the last command, no = time since opening, unknown = the data cannot tell"
                 if on else "no enabled timer, so no clock to classify",
                 "verdict" if on else "not_enough_data"),
        Constant("interlock_fill_timer_default", "on" if on else "off", "", timer["n"], nan,
                 "on at the measured limit only if the verdict is enabled", "default"),
        Constant("interlock_trip_position_turns", float(pos.median()) if pos_ok else TRIP_TURNS, "turns", len(pos),
                 float(pos.quantile(0.75) - pos.quantile(0.25)) if pos_ok else nan,
                 "median rest position of the bypass after the trips seen" if pos_ok else
                 f"no trip seen; procedure value: a Heat-Ex Top trip sets the bypass valve (only) to {TRIP_TURNS:g} turns, "
                 "and the operator then sets 0 (Fridge Fill Procedure wiki; Jay, 2026-12-14)",
                 "measured" if pos_ok else "procedure_fallback"),
    ]


# --------------------------------------------------------------------------- named cases

CASE = re.compile(r"On (\w{3}) (\d\d) (\d{4}) between (\d\d):(\d\d) and (\d\d):(\d\d)")


def named_cases(labels: Path, names=NAMED) -> pd.DataFrame:
    """The cases of `names` as asked in rag_answers.json (case id, window from the question), with the id the
    same window has in non_fills.csv today (the ids were renumbered after the questions were asked)."""
    path = labels / "rag_answers.json"
    answers = json.loads(path.read_text()) if path.exists() else {}
    nf = pd.read_csv(labels / "non_fills.csv") if (labels / "non_fills.csv").exists() else pd.DataFrame(columns=["non_fill_id", "start"])
    rows = []
    for v in answers.values():
        m = CASE.search(v.get("question", ""))
        if v.get("case_id") in names and m:
            mon, day, year, h0, m0, h1, m1 = m.groups()
            start = pd.Timestamp(f"{year} {mon} {day} {h0}:{m0}", tz=CENTRAL)
            end = pd.Timestamp(f"{year} {mon} {day} {h1}:{m1}", tz=CENTRAL)
            off = (pd.to_datetime(nf.start) - start.tz_localize(None)).abs() if len(nf) else pd.Series(dtype="timedelta64[ns]")
            rows.append(dict(name=v["case_id"], start=start, end=end,
                             non_fills_id=nf.non_fill_id[off.idxmin()] if len(off) and off.min() <= pd.Timedelta(minutes=2) else ""))
    return pd.DataFrame(rows, columns=["name", "start", "end", "non_fills_id"]).sort_values("name", ignore_index=True)


def case_rows(cases: pd.DataFrame, table: pd.DataFrame, windows) -> pd.DataFrame:
    """Each named case with the close found for it (a close from its start to 3 min after its end) or why none."""
    out = []
    for c in cases.itertuples():
        in_train = any(a <= c.start <= b for a, b in windows)
        hit = table[(table.t >= c.start) & (table.t <= c.end + pd.Timedelta(minutes=3))]
        row = dict(name=c.name, window=f"{c.start:%b %d %H:%M}-{c.end:%H:%M}", non_fills_id=c.non_fills_id,
                   status="found" if len(hit) else "no close found" if in_train else "outside the train windows (L08): not read")
        if len(hit):
            h = hit.iloc[0]
            row.update(close_id=h.close_id, valves=h.valves, open_s=round(h.open_s, 1), since_cmd_s=round(h.since_cmd_s, 1),
                       both_within_30s=h.both_within_30s, position_after=round(h.position_after, 3),
                       heat_ex_top_max_2min=round(h.heat_ex_top_max_2min, 1), operator_logged=h.operator_logged)
        out.append(row)
    return pd.DataFrame(out)


# --------------------------------------------------------------------------- report section

def plot_closes_elapsed(table: pd.DataFrame, path: Path) -> None:
    """Histogram of open_s and since_cmd_s (minutes) of the closes with no logged operator action."""
    unl = table[~table.operator_logged.astype(bool)]
    fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
    bins = np.arange(0, 31, 0.5)
    ax.hist(np.clip(unl.open_s / 60, 0, 30), bins=bins, histtype="stepfilled", alpha=0.45, color=OPEN, label="since opening")
    ax.hist(np.clip(unl.since_cmd_s / 60, 0, 30), bins=bins, histtype="step", lw=1.6, color=INK, label="since last command")
    ax.set_xlabel("minutes (longer than 30 shown at 30)")
    ax.set_ylabel("closes")
    ax.set_title(f"Closes with no logged operator action (n = {len(unl)})", color=INK)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _entries(ctx: Context) -> pd.DataFrame:
    return S.logbook_entries(ctx.root, cache=ctx.labels / "cache" / "logbook_entries.json")


def interlock_section(ctx: Context) -> Section:
    """Closes table, the two interlock verdicts, defaults and trip position, and N022 / N081 by name.

    Reads the raw fridge_valve files of the train windows, `obs__heat_ex_top_ohm` and the valve commands from
    train.parquet, and the logbook mentions of `ctx.labels`. Writes closes.csv and plots/closes_elapsed.png."""
    raw = ctx.raw("fridge_valve")
    train = pd.read_parquet(ctx.dataset / "train.parquet", columns=["obs__heat_ex_top_ohm"])
    hex_top = train["obs__heat_ex_top_ohm"]
    mpath = ctx.labels / "logbook_mentions.csv"
    mentions = pd.read_csv(mpath) if mpath.exists() else pd.DataFrame(columns=["entry", "ref_time", "stated_start", "stated_end"])
    table = closes(raw, hex_top, mentions, _entries(ctx))
    table.to_csv(ctx.out / "closes.csv", index=False)
    opens = openings(raw)
    timer, heatex = timer_verdict(table, opens), heatex_verdict(raw["Bypass Valve"], hex_top, _fill_starts(raw))
    consts = interlock_constants(timer, heatex, table)
    plot_closes_elapsed(table, ctx.out / "plots" / "closes_elapsed.png")

    cases = case_rows(named_cases(ctx.labels), table, ctx.windows)
    unl = table[~table.operator_logged.astype(bool)]
    show = pd.DataFrame([vars(c) for c in consts]).drop(columns=["unit", "spread", "method"])
    body = "\n".join([
        f"{len(table)} closes of RV and/or BV in the train windows ({int(table.both_within_30s.sum())} of both valves within 30 s), "
        f"{len(unl)} with no logbook mention or entry within 15 min; {len(opens)} openings. A close is the command dropping to "
        f"<= {CLOSED_TURNS} turns after being open; `t` is the start of its closing ramp. Runs are broken by raw gaps longer than "
        f"{RUN_GAP_S:.0f} s, and a close is never counted across a gap longer than {MAX_DT_S:.0f} s. "
        "A close by an interlock looks the same as one by an operator, so the verdicts rest on timing clusters and on the absence "
        "of a logbook entry, never on one case.", "",
        f"**Fill timer: {timer['verdict']}.** {timer['evidence']}. Restarts on a command: "
        f"{ {True: 'yes', False: 'no', None: 'cannot tell'}[timer['resets_on_command']] }.", "",
        f"**Heat-Ex Top: {heatex['verdict']}.** {heatex['evidence']}.", "",
        "### Constants", "", md_table(show), "",
        "### N022 and N081", "",
        "Named by the case ids of `rag_answers.json`; the ids in `non_fills.csv` were renumbered since.", "",
        md_table(cases, "_the labels folder has no rag_answers.json_\n"), "",
        "### Closes with no logged operator action", "",
        md_table(unl.assign(open_min=(unl.open_s / 60).round(2), since_cmd_min=(unl.since_cmd_s / 60).round(2),
                            position_after=unl.position_after.round(3))
                 .drop(columns=["open_s", "since_cmd_s", "operator_logged", "logbook_ids", "close_id"]), "_none_\n"), "",
        "![closes elapsed](plots/closes_elapsed.png)", ""])
    return Section("Interlocks", body, consts)
