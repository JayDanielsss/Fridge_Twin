"""Event-based response lags (action x observation) and fill milestones, from the 1-minute train data (#27).

An event is one action change: a run or bypass valve opening or closing (from the fill and non-fill tables,
refined to the minute in the command channel), a GV-bypass step of at least 0.02 turns, a separator set-point
change. Only events with 30 quiet minutes before them, and no other action change within 5 minutes after,
count for the matrix; every drop carries its reason. Per event and observation the response is a dead time
and a first-order time constant (`response`); a matrix cell pools them (`lag_matrix`).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ..labels.wet import hx_bot_threshold  # noqa: E402
from ..util import MIN, central, md_table, short_name, true_runs  # noqa: E402
from . import Context, Section, skip_warning  # noqa: E402
from .constants import MIN_EVENTS, Constant  # noqa: E402

STATUSES = ("response", "no_response", "not_enough_data")      # lag-matrix cell status
ACTIONS = ("rv", "bv", "gvb", "sep")
ACTION_NAME = {"rv": "run valve", "bv": "bypass valve", "gvb": "GV bypass", "sep": "separator set point"}
ACTION_COL = {"rv": "act__rv_cmd_turns", "bv": "act__bv_cmd_turns", "gvb": "act__gvb_pos_turns",
              "sep": "act__sep_setpoint_slm"}
VALVE_TURNS = {"rv": "max_run_turns", "bv": "max_bypass_turns"}
EVENT_COLUMNS = ["event_id", "action", "t", "direction", "size", "kept", "drop_reason", "source"]

QUIET_MIN = 30               # an event needs this many minutes without another action change before it
OVERLAP_MIN = 5              # another action change this soon after it confounds the response: overlap
VALVE_MIN_TURNS = 0.5        # a fill or non-fill row moves a valve if it reached at least this many turns
GVB_STEP = 0.02              # turns per minute: smaller moves are the PID's dither
BASE_MIN, MIN_BASE_POINTS = 10, 8
MIN_WINDOW = 10              # a response window cut short by the next event below this is not judged
CONSEC = 2                   # consecutive minutes beyond the noise that start a response
FRACTION = 0.63
MIN_RESPONSE_FRAC = 0.5
XCORR_LAGS = 120
HIST_STEP = 5
WET_OHM = 1400.0             # Heat-Ex Top, and Heat-Ex Bottom where the bath temperature is unknown (labels/wet.py)
NOSE_FULL = 99.5

OBS = {"ap": "obs__ann_plate_top_ohm", "nose": "obs__nose_lhe_pct", "hxb": "obs__heat_ex_bottom_ohm",
       "hxt": "obs__heat_ex_top_ohm"}
INK, SEQ = "#333333", "viridis"


# --------------------------------------------------------------------------- events

def _refine_open(cmd: pd.Series, t: pd.Timestamp, turns: float) -> pd.Timestamp:
    """First minute within 2 min of the nominal opening where the command is a quarter of its peak above the
    value 3 min before; the nominal minute if the channel shows no such rise."""
    w = cmd.loc[t - 2 * MIN:t + 2 * MIN]
    base = cmd.get(t - 3 * MIN, w.min() if len(w) else np.nan)
    hit = w[w >= base + 0.25 * turns]
    return hit.index[0] if len(hit) else t


def _refine_close(cmd: pd.Series, t: pd.Timestamp, turns: float) -> pd.Timestamp:
    """First minute within [t - 6 min, t + 1 min] that is a quarter of the peak below the peak so far."""
    w = cmd.loc[t - 6 * MIN:t + MIN]
    drop = w.cummax() - w
    hit = drop[(drop >= 0.25 * w.max()) & (w.cummax() >= 0.5 * turns)] if len(w) else w
    return hit.index[0] if len(hit) else t


def _valve_events(df: pd.DataFrame, table: pd.DataFrame, id_col: str) -> list[dict]:
    rows = []
    for r in table.itertuples():
        start, end = central(r.start), central(r.end)
        for action, turns_col in VALVE_TURNS.items():
            turns = getattr(r, turns_col)
            if not turns >= VALVE_MIN_TURNS or ACTION_COL[action] not in df:
                continue
            cmd = df[ACTION_COL[action]]
            for t, direction in ((_refine_open(cmd, start, turns), "open"), (_refine_close(cmd, end, turns), "close")):
                rows.append(dict(action=action, t=t, direction=direction, size=float(turns), source=getattr(r, id_col)))
    return rows


def _step_events(series: pd.Series, action: str, min_step: float) -> list[dict]:
    """Same-sign minute-to-minute changes of at least `min_step`, consecutive minutes joined into one event."""
    d = series.diff()
    d[series.index.to_series().diff() != MIN] = np.nan                    # no step across a data gap
    big = (d.abs() >= min_step).to_numpy()
    rows = []
    for a, b in true_runs(big):
        start = a
        for i in range(a + 1, b + 1):
            if i == b or np.sign(d.iloc[i]) != np.sign(d.iloc[start]):
                rows.append(dict(action=action, t=series.index[start], direction="up" if d.iloc[start] > 0 else "down",
                                 size=float(d.iloc[start:i].sum()), source=""))
                start = i
    return rows


def events(df: pd.DataFrame, fills: pd.DataFrame, non_fills: pd.DataFrame, quiet_min: int = QUIET_MIN) -> pd.DataFrame:
    """Every action change in `df`, with whether it counts for the matrix and, if not, why.

    `fills` and `non_fills` are the label tables (their rows outside `df` are ignored: this is how the test
    load stays out). Valve events are refined to the minute in the command channel. An event is dropped when
    another action changed within `quiet_min` minutes before it, or within `OVERLAP_MIN` minutes after it
    (an overlap: the response cannot be attributed to one action, so no overlapping action is kept)."""
    rows = []
    span = (df.index.min(), df.index.max())
    for table, id_col in ((fills, "fill_id"), (non_fills, "non_fill_id")):
        inside = table[[central(s) >= span[0] and central(e) <= span[1] for s, e in zip(table.start, table.end)]] if len(table) else table
        rows += _valve_events(df, inside, id_col)
    if ACTION_COL["gvb"] in df:
        rows += _step_events(df[ACTION_COL["gvb"]], "gvb", GVB_STEP)
    if ACTION_COL["sep"] in df:
        sp = df[ACTION_COL["sep"]]
        both = sp.notna() & sp.shift().notna() & (sp.index.to_series().diff() == MIN)
        for t in sp.index[both & (sp != sp.shift())]:
            rows.append(dict(action="sep", t=t, direction="up" if sp[t] > sp.shift()[t] else "down",
                             size=float(sp[t] - sp.shift()[t]), source=""))
    ev = pd.DataFrame(rows, columns=["action", "t", "direction", "size", "source"])
    ev = ev[ev.t.isin(df.index)].sort_values(["t", "action"]).reset_index(drop=True)
    ev.insert(0, "event_id", [f"E{i:04d}" for i in range(len(ev))])
    reasons = []
    for i, e in ev.iterrows():
        other = ev.drop(index=i)
        dt = (other.t - e.t) / MIN
        after = other[(dt >= 0) & (dt <= OVERLAP_MIN)]
        before = other[(dt < 0) & (dt >= -quiet_min)]
        if len(after):
            o = after.iloc[0]
            reasons.append(f"overlap: {o.action} {o.direction} at {o.t:%H:%M}, {int((o.t - e.t) / MIN)} min after")
        elif len(before):
            o = before.iloc[-1]
            reasons.append(f"another action change within {quiet_min} min before: {o.action} {o.direction} at {o.t:%H:%M}")
        else:
            reasons.append("")
    ev["drop_reason"] = reasons
    ev["kept"] = ev.drop_reason == ""
    return ev[EVENT_COLUMNS]


# --------------------------------------------------------------------------- response

def resolution(obs: pd.Series) -> float:
    """Smallest step a channel makes: the 5th percentile of its nonzero minute-to-minute |change|, 0 if it never
    changes. It is the noise floor of `response`: a channel that sits on one value has MAD 0, and a one-step
    flicker of a quantized channel is not a response."""
    d = obs.asfreq("1min").diff().abs().to_numpy(float)
    d = d[np.isfinite(d) & (d > 0)]
    return float(np.quantile(d, 0.05)) if len(d) else 0.0


def response(obs: pd.Series, t: pd.Timestamp, horizon: int = 120, until: pd.Timestamp | None = None,
             floor: float = 0.0) -> dict:
    """Dead time and first-order time constant of `obs` after an event at minute `t`, in minutes from `t`.

    baseline = median of the 10 min before `t`; noise = 3 x MAD of that window, at least `floor` (the channel's
    `resolution`: with MAD 0 a one-step blip would otherwise count). dead time = the first minute
    whose |obs - baseline| beats the noise for 2 consecutive minutes, searched to `horizon`. time constant = time
    from the dead time to 63 % of the change toward the plateau (median of the last quarter of the horizon;
    the last 5 minutes if `until`, the next action change, cuts the window short). `valid` is False if the
    baseline has under 8 points or the window is under 10 min: the event is then not counted.
    `responded` also needs the plateau to differ from the baseline by more than the noise: with 10 baseline points
    the 2-minute rule alone fires on about 60 % of pure white-noise windows (checked), and a blip that returns
    to baseline has no plateau to fit a time constant to."""
    grid = pd.date_range(t - BASE_MIN * MIN, t + horizon * MIN, freq="1min")
    x = obs.reindex(grid)
    pre, post = x.iloc[:BASE_MIN].dropna(), x.iloc[BASE_MIN:]
    last = horizon if until is None else min(horizon, int((until - t) / MIN) - 1)
    nan = dict(dead_min=np.nan, tau_min=np.nan, responded=False, valid=False)
    if len(pre) < MIN_BASE_POINTS or last < MIN_WINDOW:
        return nan
    base = float(pre.median())
    noise = max(3 * float((pre - base).abs().median()), floor)
    d = (post.iloc[:last + 1] - base).to_numpy()
    over = np.abs(d) > noise                                               # NaN compares False
    pair = np.flatnonzero(over[:-1] & over[1:]) if CONSEC == 2 else np.array([], int)
    if not len(pair):
        return dict(nan, valid=True)
    dead = int(pair[0])
    full = last == horizon
    tail = d[int(0.75 * horizon):] if full else d[max(last - 4, 0):last + 1]
    plateau = float(np.nanmedian(tail)) if np.isfinite(tail).any() else np.nan
    if not (np.isfinite(plateau) and abs(plateau) > noise):                # a blip that returns to baseline is no_response
        return dict(nan, valid=True)
    reach = np.flatnonzero(d[dead:] * np.sign(plateau) >= FRACTION * abs(plateau))
    return dict(dead_min=float(dead), tau_min=float(reach[0]) if len(reach) else np.nan, responded=True, valid=True)


def _iqr(x) -> float:
    x = pd.Series(x).dropna()
    return float(x.quantile(0.75) - x.quantile(0.25)) if len(x) else np.nan


def _xcorr_lag(a: pd.Series, o: pd.Series, ev: pd.DataFrame) -> float:
    """Lag (min) of the peak |cross-correlation| of the differenced action `a` and observation `o`, pooled over
    the windows [t - 10 min, t + 120 min] of the events `ev`. Both are differenced on the 1-minute grid, so a
    data gap gives NaN (counted as 0), not a multi-minute jump. A positive lag means the observation follows."""
    ga, go = a.asfreq("1min").diff(), o.asfreq("1min").diff()
    pad = XCORR_LAGS
    edge = 2 * pad + BASE_MIN                                             # zeros beyond the data, wide enough for any window
    xa = np.pad(np.nan_to_num(ga.to_numpy(float)), edge)
    xo = np.pad(np.nan_to_num(go.to_numpy(float)), edge)
    num, ea, eo = np.zeros(2 * pad + 1), 0.0, 0.0
    for t in ev.t:
        if t not in ga.index:
            continue
        i = ga.index.get_loc(t) - BASE_MIN + edge                         # window start in the padded arrays
        n = BASE_MIN + 120 + 1
        aw, ow = xa[i:i + n], xo[i:i + n]
        if len(aw) < n:
            continue
        ea += float(aw @ aw)
        eo += float(ow @ ow)
        num += np.correlate(xo[i - pad:i + n + pad], aw, mode="valid")    # element k pairs aw[j] with obs at lag k - pad
    if ea == 0 or eo == 0:
        return np.nan
    return float(np.argmax(np.abs(num)) - pad)


def lag_matrix(df: pd.DataFrame, events: pd.DataFrame, obs_cols: list[str]) -> pd.DataFrame:
    """One row per action x observation: median and IQR of dead time and time constant over the kept events
    that responded, `n` (kept events judged), `response_frac`, the secondary cross-correlation lag and
    `status`: `not_enough_data` if n < 3, `no_response` if n >= 3 but fewer than half the events responded,
    else `response`."""
    all_t = events.t.sort_values()
    floors = {c: resolution(df[c]) for c in obs_cols}
    rows = []
    for action in ACTIONS:
        mine = events[(events.action == action) & events.kept]
        for col in obs_cols:
            res = []
            for t in mine.t:
                nxt = all_t[all_t > t]
                until = nxt.iloc[0] if len(nxt) else None
                res.append(response(df[col], t, until=until, floor=floors[col]))
            r = pd.DataFrame([x for x in res if x["valid"]], columns=["dead_min", "tau_min", "responded", "valid"])
            n = len(r)
            frac = float(r.responded.mean()) if n else np.nan
            status = ("not_enough_data" if n < MIN_EVENTS else
                      "response" if frac >= MIN_RESPONSE_FRAC else "no_response")
            dead, tau = r.dead_min.dropna(), r.tau_min.dropna()
            rows.append(dict(action=action, observation=col,
                             dead_median=float(dead.median()) if len(dead) else np.nan, dead_iqr=_iqr(dead),
                             tau_median=float(tau.median()) if len(tau) else np.nan, tau_iqr=_iqr(tau),
                             n=n, response_frac=frac, xcorr_lag=_xcorr_lag(df[ACTION_COL[action]], df[col], mine) if n and ACTION_COL[action] in df else np.nan,
                             status=status))
    return pd.DataFrame(rows)


def history_constant(matrix: pd.DataFrame, must_keep: list[str] | None = None) -> Constant:
    """`obs_history_min`: the 90th percentile, over the must-keep observations, of the largest
    dead time + time constant among their responding cells, rounded up to 5 min.

    `n_events` is the median event count of the cells that set each observation's largest lag; `spread` the
    IQR of those lags. No responding cell gives `not_enough_data` and no value."""
    m = matrix[matrix.status == "response"]
    if must_keep is not None:
        m = m[m.observation.isin(must_keep)]
    m = m.assign(total=m.dead_median + m.tau_median.fillna(0.0)).dropna(subset=["total"])
    top = m.loc[m.groupby("observation").total.idxmax()] if len(m) else m
    method = "90th percentile over must-keep observations of the largest (dead time + time constant), rounded up to 5 min"
    if not len(top):
        return Constant("obs_history_min", np.nan, "min", 0, np.nan, method, "not_enough_data")
    value = float(np.ceil(np.quantile(top.total, 0.9) / HIST_STEP - 1e-9) * HIST_STEP)
    return Constant("obs_history_min", value, "min", int(top.n.median()), _iqr(top.total), method, "measured")


# --------------------------------------------------------------------------- milestones

def fill_open(df: pd.DataFrame, r) -> pd.Timestamp:
    """The fill's valve opening to the minute: the earliest refined opening of the valves it moved (the same
    refinement as the events), the nominal `start` if the command channels show none."""
    start = central(r.start)
    opens = [_refine_open(df[ACTION_COL[a]], start, getattr(r, col))
             for a, col in VALVE_TURNS.items()
             if ACTION_COL[a] in df and getattr(r, col, np.nan) >= VALVE_MIN_TURNS]
    return min(opens) if opens else start


MILESTONES = ["ap_top", "nose100", "heatex_bottom", "heatex_top"]
MILESTONE_COLUMNS = ["fill_id", "type", "t_open", *[f"{m}_min" for m in MILESTONES], *[f"{m}_already" for m in MILESTONES]]


def milestones(df: pd.DataFrame, fills: pd.DataFrame, search_min: int = 240) -> pd.DataFrame:
    """Per fill, minutes from the valve opening (`fill_open`, the events' time origin) to: Ann-Plate Top >= 1400
    ohm, nose >= 99.5 %, Heat-Ex Bottom wet (top-up; the bath-temperature threshold of ADR-0006, not a fixed
    1400 ohm), Heat-Ex Top >= 1400 ohm (cold fill). The search ends `search_min` minutes after the opening or at
    the next fill's opening. A milestone not reached (or of the other fill type, or never measured) stays NaN.
    A milestone already reached at the opening minute is NaN too, with `<name>_already` True: 0 would read as a
    rise time. Fills outside `df` are skipped."""
    t_open = pd.Series([fill_open(df, r) for r in fills.itertuples()], index=fills.index, dtype=object)
    inside = np.array([df.index.min() <= t <= df.index.max() for t in t_open], bool)
    f = fills[inside].assign(t_open=pd.DatetimeIndex(list(t_open[inside]))).sort_values("t_open")
    bath = df["der__fridge_t_k"] if "der__fridge_t_k" in df else pd.Series(np.nan, index=df.index)
    reached = {"ap_top": df[OBS["ap"]] >= WET_OHM, "nose100": df[OBS["nose"]] >= NOSE_FULL,
               "heatex_bottom": df[OBS["hxb"]] - hx_bot_threshold(bath, WET_OHM) >= 0, "heatex_top": df[OBS["hxt"]] >= WET_OHM}
    own = {"heatex_bottom": "top_up", "heatex_top": "cold_fill"}
    nxt = f.t_open.shift(-1)
    out = []
    for r, stop in zip(f.itertuples(), nxt):
        end = r.t_open + search_min * MIN
        if pd.notna(stop):
            end = min(end, stop - MIN)
        row = dict(fill_id=r.fill_id, type=r.type, t_open=r.t_open)
        for name, mask in reached.items():
            hit = mask.loc[r.t_open:end]
            hit = hit[hit]
            mine = own.get(name, r.type) == r.type and len(hit) > 0
            already = bool(mine and hit.index[0] == r.t_open)
            row[f"{name}_already"] = already
            row[f"{name}_min"] = float((hit.index[0] - r.t_open) / MIN) if mine and not already else np.nan
        out.append(row)
    return pd.DataFrame(out, columns=MILESTONE_COLUMNS)


# --------------------------------------------------------------------------- plot and report section

def plot_matrix(matrix: pd.DataFrame, path: Path) -> None:
    """Heatmap of the median dead time (min). Grey with 'n=k': fewer than 3 events (`not_enough_data`);
    white: enough events, `no_response`."""
    cols = list(matrix.observation.unique())
    pivot = lambda c: matrix.pivot(index="action", columns="observation", values=c).reindex(index=list(ACTIONS), columns=cols)
    status, n = pivot("status"), pivot("n")
    dead = pivot("dead_median").where(status == "response").astype(float)
    fig, ax = plt.subplots(figsize=(1 + 0.62 * len(cols), 3.6), constrained_layout=True)
    thin = (status == "not_enough_data").to_numpy()
    ax.imshow(np.where(thin, 1.0, np.nan), cmap="Greys", vmin=0, vmax=2, aspect="auto")
    im = ax.imshow(np.ma.masked_invalid(dead.to_numpy(float)), cmap=SEQ, aspect="auto", vmin=0)
    ax.set_xticks(range(len(cols)), [short_name(c) for c in cols], rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(ACTIONS)), [ACTION_NAME[a] for a in ACTIONS])
    top = np.nanmax(dead.to_numpy(float)) if np.isfinite(dead.to_numpy(float)).any() else 1.0
    for i in range(len(ACTIONS)):
        for j in range(len(cols)):
            v = dead.iat[i, j]
            if thin[i, j]:
                ax.text(j, i, f"n={int(n.iat[i, j])}", ha="center", va="center", fontsize=7, color=INK)
            elif np.isfinite(v):
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7, color="white" if v < 0.5 * top else INK)
    fig.colorbar(im, ax=ax, label="median dead time (min)")
    ax.set_title("Lag matrix: dead time after an action (grey: not_enough_data, fewer than 3 events; white: no_response)", color=INK, fontsize=10)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _load_inputs(ctx: Context):
    """(train frame, fills, non_fills, selection) or the name of the first missing input."""
    need = {"train.parquet": ctx.dataset / "train.parquet", "fills.csv": ctx.labels / "fills.csv",
            "non_fills.csv": ctx.labels / "non_fills.csv",
            "selection.csv": ctx.dataset.parent / "obs_select" / "selection.csv"}
    missing = [k for k, p in need.items() if not p.exists()]
    if missing:
        skip_warning("lag", [need[k] for k in missing])
        return missing
    return (pd.read_parquet(need["train.parquet"]), pd.read_csv(need["fills.csv"]), pd.read_csv(need["non_fills.csv"]),
            pd.read_csv(need["selection.csv"]))


def drop_summary(sub: pd.DataFrame) -> str:
    """Why the events of one action were dropped, with counts: the reason kind (`overlap`, `another action change within
    30 min before`) and the other action it names, e.g. '41 dropped: 30 overlap with rv, 4 another action change within 30 min before (rv)'."""
    parts: dict[str, int] = {}
    for reason in sub.drop_reason[~sub.kept.astype(bool)]:
        kind, _, rest = str(reason).partition(":")
        other = rest.split()[0] if rest.split() else "?"
        key = f"overlap with {other}" if kind == "overlap" else f"{kind} ({other})"
        parts[key] = parts.get(key, 0) + 1
    ordered = sorted(parts.items(), key=lambda kv: -kv[1])
    return f"{sum(parts.values())} dropped: " + ", ".join(f"{n} {k}" for k, n in ordered)


def lag_section(ctx: Context) -> Section:
    """Events, the lag matrix and the milestones from `train.parquet` only; writes events.csv, lag_matrix.csv,
    milestones.csv and plots/lag_matrix.png into `ctx.out`."""
    got = _load_inputs(ctx)
    if isinstance(got, list):
        body = f"Skipped: input missing ({', '.join(got)}). Run the dataset, labels and obs_select tools first.\n"
        return Section("Event lags and milestones", body, [Constant(
            "obs_history_min", np.nan, "min", 0, np.nan, "inputs missing", "not_enough_data")])
    df, fills, non_fills, sel = got
    kept = sel[sel.kept.astype(bool) & ~sel.channel.str.startswith("act__")]
    obs_cols = list(kept.channel)
    must = [c for c, why in zip(kept.channel, kept.reason) if str(why).startswith("must-keep")]
    ev = events(df, fills, non_fills)
    mat = lag_matrix(df, ev, obs_cols)
    ms = milestones(df, fills)
    ev.to_csv(ctx.out / "events.csv", index=False)
    mat.to_csv(ctx.out / "lag_matrix.csv", index=False)
    ms.to_csv(ctx.out / "milestones.csv", index=False)
    plot_matrix(mat, ctx.out / "plots" / "lag_matrix.png")
    const = history_constant(mat, must)

    outcome = ev.drop_reason.str.split(":").str[0].where(~ev.kept, "kept")
    count = pd.crosstab(ev.action, outcome).reset_index()
    counts = mat.status.value_counts()
    status_line = ", ".join(f"{counts.get(k, 0)} {k}" for k in STATUSES)
    empty = []
    for act in ACTIONS:
        sub = ev[ev.action == act]
        if len(sub) and not sub.kept.any():
            empty.append(f"No {ACTION_NAME[act]} event is kept ({drop_summary(sub)}): its row is `not_enough_data`, "
                         "not a measured absence of response.")
    cells = mat.assign(observation=mat.observation.map(short_name))[
        ["action", "observation", "n", "response_frac", "dead_median", "dead_iqr", "tau_median", "tau_iqr", "xcorr_lag", "status"]].round(1)
    cols = [f"{m}_min" for m in MILESTONES]
    med = ms.groupby("type")[cols].median().round(1)
    already = ms.groupby("type")[[f"{m}_already" for m in MILESTONES]].sum().astype(int)
    reached = ms.groupby("type")[cols].count().add_suffix("_reached")
    mtab = med.join(already).join(reached).join(ms.groupby("type").size().rename("fills")).reset_index()
    resp = mat[mat.status == "response"]
    body = "\n".join([
        f"Train data only ({len(df)} minutes, L06 + L07). Events: valve openings and closes from the fill and non-fill "
        f"tables (refined to the minute in the command channel), GV-bypass steps of at least {GVB_STEP} turns, "
        f"separator set-point changes. An event counts only if no other action changed in the {QUIET_MIN} min before "
        f"it or the {OVERLAP_MIN} min after it; overlapping actions are dropped, never attributed to both.", "",
        f"### Events ({int(ev.kept.sum())} kept of {len(ev)})", "", md_table(count),
        "### Lag matrix", "",
        "Dead time = first minute beyond the noise for 2 consecutive minutes, searched to 120 min (or to the next "
        "action change); noise = 3 x MAD of the 10 min before, at least the channel's resolution (its smallest "
        "nonzero step), and the plateau must differ from the baseline by more than the noise. Time constant = time "
        "from the dead time to 63 % of the change to the plateau. `not_enough_data`: fewer than 3 events. "
        "`no_response`: 3 or more events and fewer than half responded. `xcorr_lag` is the secondary cross-correlation "
        "lag of the differenced series over the event windows only.", "",
        f"Cells: {status_line}.", "", *[e + "\n" for e in empty],
        md_table(cells), "![lag matrix](plots/lag_matrix.png)", "",
        "### Milestones (minutes from the valve opening, median)", "",
        md_table(mtab),
        "`*_already` counts fills where the milestone was already reached at the opening minute: those minutes are "
        "left blank (0 would read as a rise time) and are not in the medians; `*_reached` counts the fills that reached "
        "it after the opening. The opening is the same refined minute the events use. Heat-Ex Bottom counts as wet at the "
        "bath-temperature threshold of ADR-0006 (1426 ohm at 1.1 K down to 1253 ohm at 4.1 K), not the fixed 1400 ohm of "
        "the issue text; Heat-Ex Top and Ann-Plate Top at 1400 ohm; nose at 99.5 %.", "",
        (f"### Observation history\n\n`obs_history_min` = {const.value:g} min ({const.status}), from {len(resp)} responding "
         f"cells; must-keep observations: {', '.join(short_name(c) for c in must)}.\n")
        if not np.isnan(const.value) else "### Observation history\n\nNo responding cell: `obs_history_min` is not_enough_data.\n"])
    return Section("Event lags and milestones", body, [const])
