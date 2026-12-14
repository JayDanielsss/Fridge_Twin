"""Review plots for the labelled periods, to check against the logbooks.

Writes into `<out>/plots/`:
- `days/<load>_<date>.png`: every day of each load, 00:00-24:00.
- `events/<id>.png`: one close-up per fill, boil-off interval, non-fill opening (not the production
  feed) and unmatched logbook mention, with the logbook lines near it printed under the plot.
- `index.md`: the events in tables, linked to their plots; cases that need confirmation are flagged.
- `review.csv`: one row per event with blank `verdict`, `note`, `new_start`, `new_end` and `new_kind` columns
  for the reviewer (filled in by hand, `python -m fridge_twin.labels.review` or `labels.window --save`). Rows with
  anything typed in them are kept when the plots are regenerated.

Each figure stacks the signals the labels come from, on separate axes (one quantity per axis):
label strip + logbook mentions, run/bypass valve turns, nose level, fridge resistors, magnet LHe,
separator flow. Coloured bands are the labels; grey bands are production mode (boosters on); the
hatched top row marks windows excluded from episodes, with the reason.
"""

from __future__ import annotations

import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from .. import sources as S  # noqa: E402
from ..util import runs  # noqa: E402
from .wet import bath_t, hx_bot_threshold  # noqa: E402

TZ = S.CENTRAL
INK, INK2, INK3 = "#191919", "#666666", "#9c9c9c"
GRID = "#e6e6e6"
COLORS = {  # label category -> colour (reference categorical palette, fixed order)
    "top_up": "#257de0",
    "cold_fill": "#6a4ce2",
    "non_fill": "#f47230",
    "boiloff": "#f2a600",
    "magnet_fill": "#008a17",
}
UNMATCHED = "#ec4647"
NAMES = {"top_up": "top-up", "cold_fill": "cold fill", "non_fill": "valve opening, not a fill",
         "boiloff": "boil-off cooling", "magnet_fill": "magnet fill (QT dewar)"}
REVIEW_KINDS = ("blip", "stall", "no_response", "boiloff_transition", "production_kick", "vapour_cooling")
PAD = pd.Timedelta(minutes=90)


def _ts(x) -> pd.Timestamp | None:
    return None if pd.isna(x) else S.central(x)


# --------------------------------------------------------------------------- event list

def events(lab) -> pd.DataFrame:
    """Every reviewable event: id, category, kind, start, end, load, summary, logbook_ids."""
    rows = []
    for r in lab.fills.itertuples():
        lhe = "" if pd.isna(r.operator_lhe_drawn_L) else f", LHe {r.operator_lhe_drawn_L:.1f} L"
        rows.append(dict(id=r.fill_id, category=r.type, kind=f"{r.type} ({r.mode})", start=r.start, end=r.end,
                         load=r.load, logbook_ids=r.logbook_ids,
                         summary=f"{r.type.replace('_', '-')} {r.mode}, nose {r.nose_start_pct:.0f}->"
                                 f"{r.nose_end_pct:.0f}%, run/bypass {r.max_run_turns}/{r.max_bypass_turns} turns, "
                                 f"target {r.reached_target}{', OVERFILL' if r.overfill else ''}{lhe}, "
                                 f"{r.confidence}"))
    nf = lab.non_fills[lab.non_fills.kind.isin(REVIEW_KINDS)]
    for r in nf.itertuples():
        rows.append(dict(id=r.non_fill_id, category="non_fill", kind=r.kind, start=r.start, end=r.end,
                         load=r.load, logbook_ids=r.logbook_ids, summary=r.reason))
    for r in lab.boiloff.itertuples():
        dry = f", nose dry {_hm(r.nose_dry_start)}-{_hm(r.nose_dry_end)}" if pd.notna(r.nose_dry_start) else ""
        rows.append(dict(id=r.boiloff_id, category="boiloff", kind="boiloff", start=r.start, end=r.end,
                         load=r.load, logbook_ids=r.logbook_ids,
                         summary=f"boil-off {r.duration_h:.1f} h, separator min {r.min_sep_slm} slm{dry}"
                                 f"{', ' + r.flags if r.flags else ''}"))
    m = lab.mentions
    for r in m[m.match_kind == "none"].itertuples():
        t = _ts(r.stated_start) or _ts(r.ref_time)
        rows.append(dict(id=r.mention_id, category="mention", kind="logbook_unmatched", start=t, end=t,
                         load="", logbook_ids=r.entry,
                         summary=f"unmatched logbook line: \"{r.text[:110]}\" (nearest {r.nearest_id}, "
                                 f"{r.nearest_offset_min:+.0f} min)"))
    ev = pd.DataFrame(rows)
    ev["start"] = ev.start.map(_ts)
    ev["end"] = ev.end.map(_ts)
    ev["needs_confirmation"] = ev.id.isin(_flagged_ids(lab))
    return ev.sort_values("start").reset_index(drop=True)


def _flagged_ids(lab) -> set[str]:
    ids = set()
    for r in lab.ambiguous.itertuples():
        ids.add(r.case_id)
        if r.case_id.startswith("G-"):  # group cases list their members in `subject`
            ids.update(s.strip() for s in r.subject.split(","))
    return ids


def _hm(t) -> str:
    t = _ts(t)
    return "?" if t is None else f"{t:%H:%M}"


# --------------------------------------------------------------------------- drawing

def _bands(lab):
    """(start, end, category, id) for every label band."""
    out = [(r.start, r.end, r.type, r.fill_id) for r in lab.fills.itertuples()]
    out += [(r.start, r.end, "non_fill", r.non_fill_id) for r in
            lab.non_fills[lab.non_fills.kind.isin(REVIEW_KINDS)].itertuples()]
    out += [(r.start, r.end, "boiloff", r.boiloff_id) for r in lab.boiloff.itertuples()]
    return [(_ts(a), _ts(b) + pd.Timedelta(minutes=1), c, i) for a, b, c, i in out]


def _mention_times(lab) -> pd.DataFrame:
    m = lab.mentions.copy()
    m["t"] = [(_ts(s) or _ts(r)) for s, r in zip(m.stated_start, m.ref_time)]
    return m


def plot_window(lab, t0: pd.Timestamp, t1: pd.Timestamp, title: str, path: Path | None,
                focus: tuple | None = None, caption: list[str] | None = None, wet_ohm: float | None = None):
    """Draw the stacked review plot for [t0, t1]. With a path, save it and close the figure; with
    path=None, return the figure (its axes in `fig.axes`, label strip first) for the caller to add to."""
    cap = caption or []
    fig_h = 11.5 + 0.17 * len(cap)
    fig, axes = plt.subplots(6, 1, sharex=True, figsize=(15, fig_h),
                             gridspec_kw=dict(height_ratios=HEIGHTS, hspace=0.08))
    draw_axes(axes, lab, t0, t1, focus=focus, wet_ohm=wet_ohm)
    fig.legend(handles=legend_handles(), loc="upper center", ncol=5, fontsize=8, frameon=False,
               bbox_to_anchor=(0.5, 1 - 0.55 / fig_h))
    fig.suptitle(title, x=0.06, y=1 - 0.12 / fig_h, ha="left", fontsize=12, color=INK)
    if cap:
        fig.text(0.06, 0.15 / fig_h, "\n".join(cap), fontsize=8, color=INK, va="bottom", ha="left",
                 family="monospace")
    fig.subplots_adjust(left=0.06, right=0.95, top=1 - 1.25 / fig_h, bottom=(0.9 + 0.17 * len(cap)) / fig_h)
    if path is None:
        return fig
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=100)
    plt.close(fig)


HEIGHTS = [1.1, 1, 1, 1.3, 1, 0.8]  # label strip, valves, nose, resistors, magnet, separator


def legend_handles() -> list:
    handles = [Patch(color=COLORS[k], alpha=0.5, label=NAMES[k]) for k in COLORS]
    return handles + [Patch(color=GRID, label="production (boosters on)"),
                      Patch(facecolor="none", edgecolor=INK3, hatch="///", label="excluded from episodes"),
                      plt.Line2D([], [], color=INK2, ls=(0, (4, 3)), label="episode boundary"),
                      plt.Line2D([], [], marker="v", color=INK, ls="", label="logbook mention"),
                      plt.Line2D([], [], marker="v", color=UNMATCHED, ls="", label="unmatched mention")]


def draw_axes(axes, lab, t0: pd.Timestamp, t1: pd.Timestamp, focus: tuple | None = None,
              wet_ohm: float | None = None) -> None:
    """Draw the six stacked panels for [t0, t1] into `axes` (label strip, valves, nose, resistors,
    magnet LHe, separator), which must share x."""
    wet_ohm = lab.params["detect"].wet_ohm if wet_ohm is None else wet_ohm
    fr = lab.frame.loc[t0:t1]
    bands = [b for b in _bands(lab) if b[1] >= t0 and b[0] <= t1]
    ment = _mention_times(lab)
    ment = ment[(ment.t >= t0) & (ment.t <= t1)]
    top, ax_v, ax_n, ax_r, ax_m, ax_s = axes

    # production mode and exclusions (background)
    boosters = fr["pump"].eq("boosters") if "pump" in fr else pd.Series(False, index=fr.index)
    for a, b in runs(boosters):
        for ax in axes[1:]:
            ax.axvspan(a, b + pd.Timedelta(minutes=1), color=GRID, lw=0, zorder=0)
    for k, r in enumerate(lab.exclusions.itertuples()):
        a, b = _ts(r.start), _ts(r.end) + pd.Timedelta(minutes=1)
        if b >= t0 and a <= t1:
            top.barh(2.55, b - a, left=a, height=0.35, facecolor="white", edgecolor=INK3, hatch="////", lw=0.6)
            top.text(max(a, t0), 2.78 + 0.3 * (k % 2), f" {r.reason}", fontsize=7, color=INK2, va="bottom", clip_on=True)

    # label bands
    for i, (a, b, cat, eid) in enumerate(bands):
        is_focus = focus is not None and eid == focus[2]
        for ax in axes[1:]:
            ax.axvspan(a, b, color=COLORS[cat], alpha=0.28 if is_focus else 0.16, lw=0, zorder=0.5)
        top.barh(1.35, b - a, left=a, height=0.45, color=COLORS[cat], edgecolor=INK if is_focus else "none",
                 lw=1.2)
        top.text(a, 1.6 + 0.3 * (i % 2), eid, fontsize=7.5, color=INK, va="bottom", ha="left",
                 fontweight="bold" if is_focus else "normal", clip_on=True)
    for r in lab.magnet_fills.itertuples():
        a, b = _ts(r.start), _ts(r.end)
        if b >= t0 and a <= t1:
            ax_m.axvspan(a, b, color=COLORS["magnet_fill"], alpha=0.14, lw=0, zorder=0.6)

    # episode boundaries
    for r in lab.episodes.itertuples():
        for t, lab_txt in ((_ts(r.start), f"{r.episode_id} ▸"), (_ts(r.end), None)):
            if t0 <= t <= t1:
                for ax in axes:
                    ax.axvline(t, color=INK2, lw=0.8, ls=(0, (4, 3)), zorder=1)
                if lab_txt:
                    top.text(t, 3.15, " " + lab_txt, fontsize=7.5, color=INK2, va="bottom", clip_on=True)
    for r in lab.loads.itertuples():
        for t, txt in ((r.start, f"{r.load_id} start"), (r.end, f"{r.load_id} end")):
            if t0 <= t <= t1:
                for ax in axes:
                    ax.axvline(t, color=INK, lw=1.4, zorder=1)
                top.text(t, 0.1, " " + txt, fontsize=8, color=INK, fontweight="bold", clip_on=True)

    # logbook mentions
    for j, r in enumerate(ment.itertuples()):
        unmatched = r.match_kind == "none"
        top.plot([r.t], [0.45], marker="v", ms=8, color=UNMATCHED if unmatched else INK,
                 mec="white", mew=1, zorder=3, clip_on=True)
        top.text(r.t, 0.45 - 0.33 * (1 + j % 2), r.mention_id, fontsize=7, ha="center", va="center",
                 color=UNMATCHED if unmatched else INK2, clip_on=True)
    top.set_ylim(-0.4, 3.5)
    top.set_yticks([0.45, 1.35, 2.55], ["logbook", "labels", "excluded"], fontsize=8)
    top.tick_params(axis="y", length=0)

    # signals
    ax_v.plot(fr.index, fr.rv, color=INK, lw=1.6, label="run valve (RV Pot)")
    ax_v.plot(fr.index, fr.bv, color=INK2, lw=1.6, ls=(0, (5, 2)), label="bypass valve (BV Pot)")
    ax_v.set_ylabel("valve\n(turns)")
    ax_v.set_ylim(-0.2, max(3.4, float(fr[["rv", "bv"]].max().max() or 0) + 0.3))
    ax_v.legend(loc="upper left", fontsize=8, ncol=2, frameon=True, facecolor="white", edgecolor="none", framealpha=0.9)

    ax_n.plot(fr.index, fr.nose, color=INK, lw=1.6)
    ax_n.set_ylim(-5, 108)
    ax_n.set_ylabel("nose LHe\n(%)")

    for col, name, ls in (("ap_top", "Ann-Plate Top", "-"), ("hx_bot", "Heat-Ex Bottom", (0, (5, 2))),
                          ("hx_top", "Heat-Ex Top", (0, (1, 1.5)))):
        ax_r.plot(fr.index, fr[col], color=INK if col == "ap_top" else INK2, lw=1.6, ls=ls, label=name)
    ax_r.plot(fr.index, hx_bot_threshold(bath_t(fr), wet_ohm), color=INK3, lw=0.9, ls=(0, (5, 2)),
              label="Heat-Ex Bottom wet (follows bath T)")
    ax_r.axhline(wet_ohm, color=INK3, lw=0.8, ls=":")
    ax_r.text(1.0, wet_ohm, f" Heat-Ex Top wet {wet_ohm:.0f} Ω", transform=ax_r.get_yaxis_transform(),
              fontsize=7.5, color=INK2, va="center", ha="left")
    ax_r.set_ylabel("resistors\n(Ω)")
    ax_r.legend(loc="upper left", fontsize=8, ncol=3, frameon=True, facecolor="white", edgecolor="none", framealpha=0.9)

    ax_m.plot(fr.index, fr.mag_l, color=INK, lw=1.6)
    ax_m.set_ylabel("magnet LHe\n(L)")

    ax_s.plot(fr.index, fr.sep_flow, color=INK, lw=1.6)
    ax_s.set_ylabel("separator\n(slm)")
    ax_s.set_ylim(-1, max(25.0, float(fr.sep_flow.max() or 0) * 1.08))

    for ax in axes:
        ax.set_xlim(t0, t1)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.spines["left"].set_color(INK3)
        ax.spines["bottom"].set_color(INK3)
        ax.tick_params(colors=INK2, labelsize=8)
        ax.yaxis.label.set_color(INK2)
        ax.yaxis.label.set_size(9)
        if ax is not top:
            ax.grid(axis="y", color=GRID, lw=0.6)
    span_h = (t1 - t0) / pd.Timedelta(hours=1)
    step = 2 if span_h > 12 else 1 if span_h > 5 else None
    loc = mdates.HourLocator(interval=step, tz=TZ) if step else mdates.MinuteLocator(byminute=range(0, 60, 15), tz=TZ)
    ax_s.xaxis.set_major_locator(loc)
    ax_s.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M\n%b %d" if step else "%H:%M", tz=TZ))
    ax_s.set_xlabel("US Central", color=INK2, fontsize=8)


def _caption(lab, t0, t1, ids: set[str], width: int = 165, limit: int = 14) -> list[str]:
    """Logbook lines in the window, or matched to the event, as 'M001 ECL #5434 07:26 [matched F002] text'."""
    m = _mention_times(lab)
    hit = m[((m.t >= t0) & (m.t <= t1)) | m.matched_id.fillna("").str.split(";").apply(lambda xs: bool(ids & set(xs)))
            | m.mention_id.isin(ids)]
    lines = []
    for r in hit.sort_values("t").head(limit).itertuples():
        tag = f"matched {r.matched_id}" if r.match_kind != "none" else "UNMATCHED"
        head = f"{r.mention_id} {r.entry:<10} {r.t:%m-%d %H:%M} [{tag}] "
        lines += textwrap.wrap(head + r.text, width, subsequent_indent=" " * len(head))[:2]
    if len(hit) > limit:
        lines.append(f"... {len(hit) - limit} more in logbook_mentions.csv")
    return ["Logbook lines:"] + lines if lines else ["Logbook lines: none in this window"]


# --------------------------------------------------------------------------- driver

def write_plots(lab, out: Path, days: bool = True, only: list[str] | None = None) -> Path:
    pdir = out / "plots"
    ev = events(lab)
    if only:
        ev = ev[ev.id.isin(only)]
    day_files = []
    if days and not only:
        for r in lab.loads.itertuples():
            for d in pd.date_range(r.start.normalize(), r.end.normalize(), freq="D"):
                path = pdir / "days" / f"{r.load_id}_{d:%Y-%m-%d}.png"
                plot_window(lab, d, d + pd.Timedelta(days=1), f"{r.load_id}  {d:%a %Y-%m-%d}", path)
                day_files.append((r.load_id, d, path))
    for r in ev.itertuples():
        t0, t1 = r.start - PAD, r.end + PAD
        flag = "   ⚑ needs confirmation" if r.needs_confirmation else ""
        title = f"{r.id}  {r.load}  {r.start:%Y-%m-%d %H:%M}-{r.end:%H:%M}   {r.summary}{flag}"
        plot_window(lab, t0, t1, textwrap.shorten(title, 190), pdir / "events" / f"{r.id}.png",
                    focus=(r.start, r.end, r.id), caption=_caption(lab, t0, t1, {r.id}))
    if not only:  # a partial run leaves index.md and review.csv as they were
        _write_index(pdir, ev, day_files, lab.params["detect"].wet_ohm)
        _write_review(pdir, ev)
    return pdir


def _write_index(pdir: Path, ev: pd.DataFrame, day_files, wet_ohm: float) -> None:
    lines = ["# Review plots for the labelled periods", "",
             "Each plot stacks: labels and logbook mentions, run/bypass valve turns, nose level, fridge "
             f"resistors (dashed: Heat-Ex Bottom wet threshold, which follows bath T; dotted: Heat-Ex Top wet at {wet_ohm:.0f} Ω), magnet LHe (green band: magnet fill), separator flow. Grey "
             "background is production mode (boosters on); the hatched row at the top marks windows excluded "
             "from episodes, with the reason. "
             "Close-ups print the logbook lines in or matched to the window under the plot.", "",
             "Record your verdicts in `review.csv` (`verdict`: ok / wrong / unsure / exclude, a `note`, corrected "
             "`new_start` / `new_end` times and a corrected `new_kind`), by hand or with `python -m fridge_twin.labels.review`; "
             "regenerating the plots keeps them.", ""]
    sections = [("Fills", ev.category.isin(["top_up", "cold_fill"])), ("Boil-off cooling", ev.category == "boiloff"),
                ("Valve openings that are not fills", ev.category == "non_fill"),
                ("Logbook mentions with no labelled event", ev.category == "mention")]
    for name, mask in sections:
        sub = ev[mask]
        if sub.empty:
            continue
        lines += [f"## {name} ({len(sub)})", "", "| id | load | start | end | kind | summary | logbook | ⚑ |",
                  "|---|---|---|---|---|---|---|---|"]
        for r in sub.itertuples():
            lines.append(f"| [{r.id}](events/{r.id}.png) | {r.load} | {r.start:%Y-%m-%d %H:%M} | {r.end:%H:%M} | "
                         f"{r.kind} | {r.summary.replace('|', '/')} | {r.logbook_ids or ''} | "
                         f"{'⚑' if r.needs_confirmation else ''} |")
        lines.append("")
    if day_files:
        lines += ["## Days", ""]
        for load, grp in pd.DataFrame(day_files, columns=["load", "d", "p"]).groupby("load", sort=False):
            lines.append(f"- **{load}**: " + " · ".join(
                f"[{r.d:%m-%d}](days/{r.p.name})" for r in grp.itertuples()))
        lines.append("")
    (pdir / "index.md").write_text("\n".join(lines))


def _review_key(df: pd.DataFrame) -> pd.Series:
    """Rows are matched by start time (ids are renumbered when the labels change), with mentions kept
    apart from events, so a verdict follows its event even if it becomes, say, a non-fill."""
    group = df.kind.str.startswith("logbook_unmatched").map({True: "mention", False: "event"})
    return df.start + "|" + group


REVIEW_FIELDS = ("verdict", "note", "new_start", "new_end", "new_kind")  # what the reviewer types; kept on regeneration
VERDICTS = ("ok", "wrong", "unsure", "exclude")  # exclude: drop this event from the labels


def read_review(pdir: Path) -> pd.DataFrame:
    """review.csv as strings, with every reviewer column present (older files lack the newer ones)."""
    r = pd.read_csv(pdir / "review.csv", dtype=str, keep_default_na=False)
    for col in REVIEW_FIELDS:
        if col not in r:
            r[col] = ""
    return r


def set_review(pdir: Path, event_id: str, start: str, **fields: str) -> pd.Series:
    """Set reviewer fields (verdict, note, new_start, new_end, new_kind) on the row for `event_id` whose label starts at
    `start` ('YYYY-MM-DD HH:MM'), and write review.csv. KeyError if there is no such row (e.g. a stale file)."""
    bad = set(fields) - set(REVIEW_FIELDS)
    if bad:
        raise ValueError(f"not a reviewer field: {sorted(bad)}")
    if fields.get("verdict", "") not in ("",) + VERDICTS:
        raise ValueError(f"verdict must be one of {VERDICTS} or blank, not {fields['verdict']!r}")
    r = read_review(pdir)
    hit = (r.id == event_id) & (r.start == start) & ~r.kind.str.endswith("(no longer labelled)")
    if hit.sum() != 1:
        raise KeyError(f"no row for {event_id} starting {start} in {pdir / 'review.csv'}; regenerate the plots")
    for col, val in fields.items():
        r.loc[hit, col] = val
    r.to_csv(pdir / "review.csv", index=False)
    return r[hit].iloc[0]


def _write_review(pdir: Path, ev: pd.DataFrame) -> None:
    path = pdir / "review.csv"
    new = pd.DataFrame(dict(id=ev.id, load=ev.load, kind=ev.kind, start=ev.start.dt.strftime("%Y-%m-%d %H:%M"),
                            end=ev.end.dt.strftime("%Y-%m-%d %H:%M"),
                            needs_confirmation=ev.needs_confirmation, logbook_ids=ev.logbook_ids.fillna(""),
                            plot=[f"events/{i}.png" for i in ev.id], verdict="", note="", new_start="", new_end="",
                            new_kind=""))
    if path.exists():
        old = read_review(pdir)
        old = old[(old[list(REVIEW_FIELDS)] != "").any(axis=1)]
        old = old.assign(kind=old.kind.str.replace(" (no longer labelled)", "", regex=False))
        typed = old.set_index(_review_key(old))
        key = _review_key(new)
        for col in REVIEW_FIELDS:
            new[col] = key.map(typed[col]).fillna("")
        gone = typed[~typed.index.isin(key)]
        if len(gone):  # keep verdicts on events that no longer exist, so nothing typed is lost
            new = pd.concat([new, gone.assign(kind=gone.kind + " (no longer labelled)")])
    new.to_csv(path, index=False)
