"""Plots (PNG) and `report.md` for the DPCA detector and twin basis. Reads what `fit` and `detect` wrote."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from DPCA import io  # noqa: E402
from DPCA.core import MINUTE, contributions, prepare  # noqa: E402
from DPCA.data import fit_mask, segment_id  # noqa: E402
from DPCA.score import CROSSING_WINDOW_MIN, KEY_CHANNELS, KINDS, alarm_window, twin_metrics  # noqa: E402

# Okabe-Ito (colour-blind safe): one fixed colour per event kind, one per statistic
KIND_COLOUR = {"stall": "#E69F00", "no_response": "#56B4E9", "boiloff": "#D55E00",
               "overfill": "#CC79A7", "nose_level_fault": "#009E73"}
T2_COLOUR, SPE_COLOUR, LIMIT_COLOUR, INK = "#0072B2", "#7A3E9D", "#B2182B", "#333333"
DPI = 130


def _style(ax: plt.Axes) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#DDDDDD", lw=0.6)
    ax.set_axisbelow(True)


def _save(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


# ---- plots ----------------------------------------------------------------------------------------------

def plot_scree(eigvals: np.ndarray, k: int, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(np.arange(1, len(eigvals) + 1), np.clip(eigvals, 1e-12, None), color=T2_COLOUR, lw=1.5)
    ax.axvline(k + 0.5, color=LIMIT_COLOUR, ls="--", lw=1, label=f"retained k = {k}")
    ax.set(yscale="log", xlabel="component (strongest first)", ylabel="score variance (z-units squared)",
           title="Detector scree (fit rows)")
    ax.legend(frameon=False)
    _style(ax)
    _save(fig, path)


def plot_lag_selection(lag: pd.DataFrame, L: int, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.bar(lag["l"], lag["r_new"], color=T2_COLOUR, width=0.6)
    ax.axvline(L, color=LIMIT_COLOUR, ls="--", lw=1, label=f"chosen L = {L}")
    ax.set(xlabel="lag l (minutes)", ylabel="new linear relations r_new(l)",
           title="Ku lag selection", xticks=list(lag["l"]))
    ax.legend(frameon=False)
    _style(ax)
    _save(fig, path)


def plot_validation_spe(v: pd.DataFrame, L: int, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for (f, o), g in v.groupby(["fit_load", "val_load"]):
        ax.plot(g["l"], g["mean_spe"], marker="o", ms=4, lw=1.5, label=f"fit {f}, validate {o}",
                color=T2_COLOUR if f == "L06" else SPE_COLOUR)
    ax.axvline(L, color=LIMIT_COLOUR, ls="--", lw=1, label=f"chosen L = {L}")
    ax.set(xlabel="lag l (minutes)", ylabel="mean SPE on held-out load (z-units squared)",
           title="Held-out SPE by lag", xticks=sorted(v["l"].unique()))
    ax.legend(frameon=False)
    _style(ax)
    _save(fig, path)


def plot_k_sweep(sw: pd.DataFrame, k: int, met: bool, rmse_max: float, cross_max: float, path: Path) -> None:
    fig, (a, b) = plt.subplots(2, 1, figsize=(7, 7), sharex=True)
    pal = [T2_COLOUR, SPE_COLOUR, "#E69F00"]
    for c, col in zip(KEY_CHANNELS, pal):
        a.plot(sw["k"], sw[f"rmse_z_{c}"], lw=1.5, color=col, label=c.removeprefix("obs__"))
    a.axhline(rmse_max, color=LIMIT_COLOUR, ls="--", lw=1, label=f"criterion {rmse_max:g}")
    a.set(yscale="log", ylabel="held-out RMSE (z units)", title="Twin component sweep (L06 <-> L07)")
    a.legend(frameon=False, fontsize=8)
    for c, col in zip([c for c in sw.columns if c.startswith("gating_median_min_")], pal):
        b.plot(sw["k"], sw[c], lw=1.5, color=col, label=c.removeprefix("gating_median_min_obs__"))
    b.axhline(cross_max, color=LIMIT_COLOUR, ls="--", lw=1, label=f"criterion {cross_max:g} min")
    b.set(xlabel="components k", ylabel="gating median |crossing error| (min); inf not drawn")
    b.legend(frameon=False, fontsize=8)
    for ax in (a, b):
        ax.axvline(k, color=INK, ls=":", lw=1)
        _style(ax)
    a.text(k, a.get_ylim()[1], f" used k={k}" + ("" if met else " (criterion not met)"), va="top", fontsize=8)
    _save(fig, path)


def _gap_filled(s: pd.Series) -> pd.Series:
    """Insert NaN after every break in the 1-minute grid so a line is not drawn across a gap."""
    brk = np.r_[False, np.asarray((s.index[1:] - s.index[:-1]) > MINUTE)]
    pad = pd.Series(np.nan, index=s.index[brk] - MINUTE)
    return pd.concat([s, pad]).sort_index()


def plot_t2_spe(st: pd.DataFrame, ev: pd.DataFrame, lim, path: Path) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
    lo, hi = st.index.min(), st.index.max()
    min_w = (hi - lo) / 300  # events shorter than this are widened so they stay visible
    for ax, col, colour, limit, name in ((axes[0], "t2", T2_COLOUR, lim.t2, "T²"),
                                         (axes[1], "spe", SPE_COLOUR, lim.spe, "SPE")):
        ax.plot(_gap_filled(st[col]), color=colour, lw=0.5)
        al = st[col].where(st["alarm"])
        ax.plot(al.index, al, ls="none", marker=".", ms=2.5, color=INK)
        ax.axhline(limit, color=LIMIT_COLOUR, ls="--", lw=1.2)
        for r in ev.itertuples():
            ax.axvspan(r.start, max(r.end, r.start + min_w), color=KIND_COLOUR[r.kind], alpha=0.35, lw=0)
        ax.set(yscale="log", ylabel=f"{name} (dimensionless)" if col == "t2" else "SPE (z-units squared)")
        _style(ax)
    axes[1].set_xlabel("time (UTC)")
    handles = [Patch(color=KIND_COLOUR[k], alpha=0.5, label=k.replace("_", " ")) for k in KINDS if (ev.kind == k).any()]
    handles += [plt.Line2D([], [], color=LIMIT_COLOUR, ls="--", label=f"empirical limit ({100 * lim.q:g} %, leave-one-load-out)"),
                plt.Line2D([], [], color=INK, ls="none", marker=".", label="alarm minute")]
    axes[0].legend(handles=handles, frameon=False, fontsize=8, ncol=3, loc="upper left")
    axes[0].set_title("L08: T² and SPE, labelled events shaded")
    _save(fig, path)


def plot_contributions(ct: pd.Series, cs: pd.Series, title: str, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.5))
    for ax, s, name, colour in ((axes[0], ct, "T²", T2_COLOUR), (axes[1], cs, "SPE", SPE_COLOUR)):
        s = s.sort_values()
        ax.barh([c.split("__", 1)[-1] for c in s.index], s.to_numpy(), color=colour, height=0.6)
        ax.set(xlabel=f"mean {name} contribution over alarm minutes", title=name)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", color="#DDDDDD", lw=0.6)
        ax.set_axisbelow(True)
    fig.suptitle(title)
    _save(fig, path)


# ---- markdown -------------------------------------------------------------------------------------------

def _md(df: pd.DataFrame, fmt: dict[str, str] | None = None) -> str:
    fmt = fmt or {}
    head = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n"
    rows = []
    for r in df.itertuples(index=False):
        cells = []
        for c, v in zip(df.columns, r):
            cells.append("" if (isinstance(v, float) and np.isnan(v)) else format(v, fmt[c]) if c in fmt and not isinstance(v, str) else str(v))
        rows.append("| " + " | ".join(cells) + " |")
    return head + "\n".join(rows) + "\n"


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:.2f} %"


def _detection_table(ev: pd.DataFrame, summary: dict) -> pd.DataFrame:
    rows = []
    for k in KINDS:
        p = summary["per_kind"][k]
        sub = ev[(ev.kind == k) & (ev.detected.astype(str) == "True")]
        ttd = sub.time_to_detect_min.dropna()
        rows.append({"kind": k, "events": p["n"], "not scorable": p["n"] - p["scorable"],
                     "scorable": p["scorable"], "detected": p["detected"],
                     "missed": p["scorable"] - p["detected"],
                     "alarm active at start": p["alarm_active_at_start"], "detected in grace": p["detected_in_grace"],
                     "detection rate": _pct(p["detected"] / p["scorable"]) if p["scorable"] else "n/a",
                     "median time to detect (min)": f"{ttd.median():.1f}" if len(ttd) else "n/a",
                     "range (min)": f"{ttd.min():.0f}-{ttd.max():.0f}" if len(ttd) else "n/a"})
    return pd.DataFrame(rows)


def _lag_check(lag: pd.DataFrame, vspe: pd.DataFrame, L: int) -> str:
    """Cross-check of the Ku lag against held-out SPE, and the lags where Ku's r_new >= 0 assumption fails."""
    best = {f"fit {f} / validate {o}": int(g.l[g.mean_spe.idxmin()]) for (f, o), g in vspe.groupby(["fit_load", "val_load"])}
    neg = [int(l) for l in lag.l[lag.r_new < 0]]
    txt = ("Cross-check against held-out SPE: the lag with the lowest validation SPE is "
           + ", ".join(f"l = {v} ({k})" for k, v in best.items()) + f"; the Ku choice is L = {L}. ")
    txt += (f"r_new < 0 at l = {', '.join(map(str, neg))}: Ku assumes r_new >= 0, so the relation count is not separating "
            "cleanly at the chosen eps there." if neg else "r_new is never negative, as Ku assumes.")
    return txt + "\n"


def _event_table(ev: pd.DataFrame) -> pd.DataFrame:
    def status(r) -> str:
        if not bool(r.scorable):
            return "NOT SCORABLE (no valid lagged minute)"
        if str(r.detected) != "True":
            return "MISSED"
        if r.alarm_active_at_start:
            return "detected (alarm already active at start)"
        return "detected (in grace, after event end)" if r.detected_in_grace else "detected"
    out = pd.DataFrame({"event": ev.event_id, "kind": ev.kind, "start": ev.start.astype(str).str[:16],
                        "end": ev.end.astype(str).str[:16], "mode": ev["mode"], "episode frac": ev.episode_frac,
                        "status": [status(r) for r in ev.itertuples()], "time to detect (min)": ev.time_to_detect_min})
    return out


def write_report(out: Path, df_test: pd.DataFrame, overfill_ids: set[str]) -> Path:
    """Write all plots, `twin_basis/reconstruction.csv` and `report.md` under `out`."""
    out = Path(out)
    det_dir, twin_dir = out / "detector", out / "twin_basis"
    m, lim, dmeta = io.load(det_dir)
    twin, _, tmeta = io.load(twin_dir)
    dman = json.loads((det_dir / "manifest.json").read_text())
    tman = json.loads((twin_dir / "manifest.json").read_text())
    summary = json.loads((det_dir / "detector_summary.json").read_text())
    ev = pd.read_csv(det_dir / "events.csv", parse_dates=["start", "end"])
    st = pd.read_parquet(det_dir / "statistics_test.parquet")
    lag = pd.read_csv(det_dir / "lag_selection.csv")
    vspe = pd.read_csv(det_dir / "validation_spe.csv")
    sweep = pd.read_csv(twin_dir / "twin_k_sweep.csv")
    met = bool(tman["meta"]["criterion_met"])
    tp = tman["meta"]["parameters"]

    plot_scree(m.eigvals, m.k, det_dir / "scree.png")
    plot_lag_selection(lag, m.L, det_dir / "lag_selection.png")
    plot_validation_spe(vspe, m.L, det_dir / "validation_spe.png")
    plot_t2_spe(st, ev, lim, det_dir / "t2_spe_L08.png")
    plot_k_sweep(sweep, twin.k, met, tp["rmse_z_max"], tp["crossing_max_min"], twin_dir / "k_sweep.png")

    # contributions: mean over each detected event's alarm minutes (the event plus the grace period)
    X = prepare(m, df_test, segment_id(df_test))
    ct, cs = contributions(m, X)
    contrib_plots = []
    for r in ev.itertuples():
        if str(r.detected) != "True":
            continue
        rows = alarm_window(st["alarm"], r.start, r.end, summary["grace_min"])
        plot_contributions(ct.loc[rows].mean(), cs.loc[rows].mean(),
                           f"{r.event_id} ({r.kind}): mean contribution over {len(rows)} alarm minutes",
                           det_dir / f"contrib_{r.event_id}.png")
        contrib_plots.append(r.event_id)

    # the twin is only fitted on episode minutes: score L08 only there (channels masked before prepare, as in select.held_out)
    tmask = fit_mask(df_test, "twin_basis", overfill_ids)
    seg = segment_id(df_test)
    df_twin = df_test.assign(**{c: df_test[c].where(tmask) for c in twin.cols})
    n_twin_rows = len(prepare(twin, df_twin, seg))
    rec = twin_metrics(twin, df_twin, seg)
    rec.index.name = "channel"
    rec.to_csv(twin_dir / "reconstruction.csv")

    md = _markdown(m, lim, dman, tman, summary, ev, lag, vspe, sweep, twin, met, rec, contrib_plots, n_twin_rows)
    path = out / "report.md"
    path.write_text(md)
    return path


def _markdown(m, lim, dman, tman, summary, ev, lag, vspe, sweep, twin, met, rec, contrib_plots, n_twin_rows) -> str:
    dp, tp, dm = dman["meta"]["parameters"], tman["meta"]["parameters"], dman["meta"]
    n_stat = summary["n_statistic_rows"]
    L = [f"# DPCA detector and twin basis (#34)\n"]
    L.append(f"Detector: lag **L = {m.L}** minutes, **k = {m.k}** components, {len(m.cols)} channels "
             f"({len(m.cols) * (m.L + 1)} lagged columns). Twin basis: **k = {twin.k}**, {len(twin.cols)} `obs__` channels. "
             "Both are fitted on L06 + L07 only; every number below on L08 is out of sample.\n")

    L.append("## Parameters\n")
    L.append(f"- Lag search: l in 0..{dp['l_max']}, relation eigenvalue cut eps = {dp['eps']}, limit quantile q = {dp['q']}.")
    L.append(f"- Alarm: {summary['n_consec']} consecutive minutes with T2 or SPE over its limit; detection grace "
             f"{summary['grace_min']} min after an event ends.")
    L.append(f"- Twin criterion: key-channel RMSE <= {tp['rmse_z_max']:g} z units, median crossing error <= "
             f"{tp['crossing_max_min']:g} min, k_max = {tp['k_max']}.")
    L.append(f"- Detector fit rows: {dm['n_fit_rows']} (loads {', '.join(dm['fit_loads'])}); twin fit rows: "
             f"{tman['meta']['n_fit_rows']}.")
    L.append(f"- Git commit of the fit: `{dm['git_commit']}`.\n")

    L.append("## Lag selection (Ku et al.)\n")
    L.append(f"L is the largest l with r_new > 0, so **L = {m.L}**. `r_new(l) = n_relations(l) - sum_(i<l) (l-i+1) r_new(i)`.\n")
    L.append(_md(lag, {"r_new": ".0f"}))
    L.append("![lag selection](detector/lag_selection.png)\n")
    L.append(_lag_check(lag, vspe, m.L))
    L.append("### Held-out SPE by lag\n")
    L.append("Mean SPE on the held-out load (fit one of L06 / L07, validate on the other), k by parallel analysis per fold.\n")
    L.append(_md(vspe, {"mean_spe": ".4g"}))
    L.append("![validation SPE](detector/validation_spe.png)\n")
    L.append("![scree](detector/scree.png)\n")

    L.append("## Limits\n")
    L.append(_md(pd.DataFrame({"statistic": ["T2", "SPE"], "empirical (LOLO)": [lim.t2, lim.spe],
                               "textbook": [lim.t2_textbook, lim.spe_textbook]}), {"empirical (LOLO)": ".4g", "textbook": ".4g"}))
    L.append(f"The alarm uses the empirical limits. They are the {100 * dp['q']:g} % quantile of each load scored by a model fitted on the "
             "other load, so they include load-to-load shift; the textbook limits assume the fit rows are all there is and "
             "are far too tight for a new load.\n")

    L.append("## Detection on L08\n")
    L.append(f"{n_stat} L08 minutes have a valid lagged row and were scored; {summary['n_alarm']} of them are in alarm.\n")
    L.append("### False alarms\n")
    L.append(f"Normal minutes are the detector's fit definition applied to L08 (episode minutes minus boil-off, stalls, "
             f"unanswered fills, overfills and nose-level faults). Alarm minutes on normal minutes: "
             f"**{summary['n_false_alarm']} of {summary['n_normal_scorable']} = {_pct(summary['false_alarm_rate'])}**.\n")
    L.append("Sanity (alarm fraction of scored minutes in modes that should or should not alarm): "
             + ", ".join(f"{k} {_pct(v)} ({summary['sanity_counts'][k]['n_alarm']} of {summary['sanity_counts'][k]['n_scorable']})"
                         for k, v in summary["sanity"].items()) + ".\n")
    L.append("### Time to detect\n")
    L.append("Counts first: some kinds have only a handful of L08 events (one boil-off), so rates are coarse. "
             "Not scorable means no valid lagged minute inside the event, which is different from missed. "
             "Time to detect is minutes from event start to the first alarm minute, and an alarm counts if it falls between the "
             f"event start and {summary['grace_min']} min after its end.\n")
    L.append("**Qualified detections.** Some detections are not a fresh alarm raised by the event: 'alarm active at start' means "
             "the alarm run began before the event (so its time to detect of 0 is not a reaction to the event), and 'detected in "
             "grace' means the first alarm minute came after the event ended. Neighbouring events can share one alarm run this way, "
             "so read those detections as qualified, not as clean hits.\n")
    L.append(_md(_detection_table(ev, summary)))
    L.append("### Domain mismatch\n")
    n_ev, n_noep = len(ev), int((ev.episode_frac == 0).sum())
    n_prod = int((ev["mode"] == "production").sum())
    L.append(f"The detector is fitted on episode minutes and its false-alarm rate is measured on episode minutes only, but "
             f"{n_noep} of the {n_ev} L08 events have no episode minutes and {n_prod} lie mostly in production, which the spec "
             "treats as sanity-only. Detection of those events is therefore outside the fit domain; the per-event `mode` and "
             "`episode frac` columns below show where each lies. No event was rescored; how to score them is left to the "
             "project owner.\n")
    L.append("### Events\n")
    L.append(_md(_event_table(ev), {"time to detect (min)": ".0f", "episode frac": ".2f"}))
    L.append("![T2 and SPE on L08](detector/t2_spe_L08.png)\n")
    L.append("Shading marks each labelled event; events shorter than 1/300 of the span are drawn wider than they are.\n")
    if contrib_plots:
        L.append("Contribution plots (mean over the alarm minutes of each detected event): "
                 + ", ".join(f"`detector/contrib_{e}.png`" for e in contrib_plots) + ".\n")

    L.append("## Twin basis\n")
    if met:
        L.append(f"The component criterion **was met** at k = {twin.k}.\n")
    else:
        L.append(f"The component criterion **was NOT met** within the sweep (k up to {int(sweep.k.max())}); the largest k, "
                 f"{twin.k}, is used. Treat the twin basis as an approximation that has not reached the target.\n")
    L.append("A true crossing the reconstruction misses counts as infinite error in the gating median, so a sensor that is mostly "
             "missed cannot pass. A sensor with no true crossings in the validation rows passes vacuously.\n")
    best = {c.removeprefix("rmse_z_"): (float(sweep[c].min()), int(sweep.k[sweep[c].idxmin()]))
            for c in sweep.columns if c.startswith("rmse_z_")}
    last = sweep.iloc[-1]
    L.append("Best values over the sweep (held-out L06 <-> L07). The crossing criterion is on the gating median, which "
             "counts a missed crossing as infinite error; the matched-only median ignores misses and is shown for "
             "information only.\n")
    fails = []
    rm = {c: float(last["rmse_z_" + c]) for c in KEY_CHANNELS}
    bad = [c.removeprefix("obs__") for c, v in rm.items() if v > tp["rmse_z_max"]]
    if bad:
        fails.append("key-channel RMSE (" + ", ".join(bad) + ")")
    L.append(f"- key-channel RMSE in z units (criterion {tp['rmse_z_max']:g}): "
             + "; ".join(f"{c.removeprefix('obs__')} best {v:.3g} at k={k} (at used k: {last['rmse_z_' + c]:.3g})"
                         for c, (v, k) in best.items()))
    for c in [c for c in sweep.columns if c.startswith("gating_median_min_")]:
        s = c.removeprefix("gating_median_min_")
        g = sweep[c]
        gl = float(last[c])
        if gl > tp["crossing_max_min"]:
            fails.append(f"crossings ({s.removeprefix('obs__')})")
        L.append(f"- {s.removeprefix('obs__')}: gating median |crossing error| (misses = infinite) best "
                 f"{g.min():.3g} min at k={int(sweep.k[g.idxmin()])}, at used k {gl:.3g} min "
                 f"(criterion {tp['crossing_max_min']:g} min); matched-only median at used k "
                 f"{last['median_abs_error_min_' + s]:.3g} min; {int(last['n_missed_' + s])} crossings missed at used k")
    L.append("\nAt the used k the criterion fails on: " + ("; ".join(fails) if fails else "nothing (met)") + ".")
    L.append("\n![k sweep](twin_basis/k_sweep.png)\n")
    L.append("### Reconstruction on L08\n")
    L.append(f"Scored only on L08 episode minutes (the twin's fit domain); **{n_twin_rows}** L08 rows have a valid lagged "
             "window there.\n")
    L.append("RMSE in raw units of the clipped reconstruction against the true value, beside persistence (the value one "
             "minute earlier), on the same rows. Ratio below 1 means the twin basis beats persistence. Crossings are wet/dry "
             f"changes of the level resistors; error is to the nearest same-direction reconstructed crossing within {CROSSING_WINDOW_MIN} min.\n")
    t = rec.reset_index()
    t["rmse / persistence"] = t["rmse"] / t["rmse_persistence"]
    t["channel"] = t["channel"].str.removeprefix("obs__")
    t = t[["channel", "rmse", "rmse_persistence", "rmse / persistence", "n_crossings", "n_missed", "median_abs_error_min"]]
    L.append(_md(t, {"rmse": ".4g", "rmse_persistence": ".4g", "rmse / persistence": ".2f",
                     "median_abs_error_min": ".2f"}))
    return "\n".join(L) + "\n"
