"""Write the label tables (CSV) and the Markdown report."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import pandas as pd

from ..util import central, md_table
from .pipeline import Labels

TIME_FMT = "%Y-%m-%d %H:%M"
FILL_TABLE = ["fill_id", "load", "type", "mode", "start", "end", "duration_min", "nose_start_pct",
              "nose_end_pct", "max_run_turns", "max_bypass_turns", "reached_target", "overfill",
              "operator_lhe_drawn_L", "lhe_method", "magnet_slope_pre_L_per_h", "magnet_slope_post_L_per_h",
              "magnet_fill_ids", "logbook_ids", "confidence", "episode_id", "flags", "review"]


def _fmt(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in df.columns:
        if isinstance(df[c].dtype, pd.DatetimeTZDtype):
            df[c] = df[c].dt.strftime(TIME_FMT)
    return df





def write_tables(lab: Labels, out: Path) -> dict[str, Path]:
    out.mkdir(parents=True, exist_ok=True)
    tables = {
        "fills": lab.fills.reindex(columns=FILL_TABLE).fillna({"review": ""}),
        "non_fills": lab.non_fills,
        "boiloff": lab.boiloff,
        "episodes": lab.episodes,
        "exclusions": lab.exclusions,
        "logbook_mentions": lab.mentions,
        "needs_confirmation": lab.ambiguous,
    }
    paths = {}
    for name, df in tables.items():
        paths[name] = out / f"{name}.csv"
        _fmt(df).to_csv(paths[name], index=False)
    return paths


def _counts(lab: Labels) -> pd.DataFrame:
    f, rows = lab.fills, []
    for l in lab.loads.itertuples():
        x = f[f.load == l.load_id]
        hold = x[x["mode"] == "hold"]
        ep = lab.episodes[lab.episodes.load == l.load_id]
        rows.append({
            "load": l.load_id,
            "top-ups (hold)": int((hold.type == "top_up").sum()),
            "cold fills (hold)": int((hold.type == "cold_fill").sum()),
            "top-ups (production)": int(((x["mode"] == "production") & (x.type == "top_up")).sum()),
            "cold fills (production)": int(((x["mode"] == "production") & (x.type == "cold_fill")).sum()),
            "overfills": int(x.overfill.sum()),
            "fills in episodes": int((x.episode_id != "").sum()),
            "boil-off intervals": int((lab.boiloff.load == l.load_id).sum()),
            "episodes": len(ep),
            "episode hours": round(float(ep.duration_h.sum()), 1),
        })
    df = pd.DataFrame(rows)
    total = df.drop(columns="load").sum(numeric_only=True)
    df = pd.concat([df, pd.DataFrame([{"load": "total", **total.to_dict()}])], ignore_index=True)
    ints = [c for c in df.columns if c not in ("load", "episode hours")]
    df[ints] = df[ints].astype(int)
    return df


def _checks(lab: Labels) -> pd.DataFrame:
    """The issue's named examples, checked against the tables."""
    T = central
    f, b, m = lab.fills, lab.boiloff, lab.mentions
    rows = []
    j17 = f[(f.start >= T("2024-06-17 01:15")) & (f.start <= T("2024-06-17 01:35"))]
    rows.append(("Jun 17 2024 fill (run valve 3 turns ~01:23-01:40, nose ~31% -> 100%) is a top-up",
                 "pass" if len(j17) == 1 and j17.iloc[0].type == "top_up" else "FAIL",
                 "; ".join(f"{r.fill_id} {r.start:%H:%M}-{r.end:%H:%M} {r.type} nose {r.nose_start_pct}->"
                           f"{r.nose_end_pct}%" for r in j17.itertuples()) or "no fill found"))
    for label, a, z in [("Jun 14-15", "2024-06-14", "2024-06-16"), ("Jul 7", "2024-07-07", "2024-07-08 12:00")]:
        bo = b[(b.start >= T(a)) & (b.start < T(z))]
        fills_in = f[f.apply(lambda r: any((r.start <= x.end) and (r.end >= x.start) for x in bo.itertuples()), axis=1)] \
            if len(bo) and len(f) else f.iloc[:0]
        rows.append((f"{label} come out as boil-off cooling, not fills",
                     "pass" if len(bo) and fills_in.empty else "FAIL",
                     "; ".join(f"{x.boiloff_id} {x.start:%m-%d %H:%M}-{x.end:%m-%d %H:%M}" for x in bo.itertuples())
                     or "no boil-off found"))
    # ECL #5867 logs a fill started 08:31 and finished 09:33; the DAQ shows the Jun 26 fill at ~10:01-10:31, so
    # both lines must be there, each matched to that fill or listed unmatched with it as the nearest event
    e = m[m.entry == "ECL #5867"]
    j26 = f[(f.start >= T("2024-06-26 08:00")) & (f.start <= T("2024-06-26 11:00"))]
    stated = sorted(e.stated_start.dropna().dt.strftime("%H:%M"))
    ok = (stated == ["08:31", "09:33"] and len(j26) == 1
          and all(j26.fill_id.iloc[0] in (r.matched_id or "").split(";") or
                  (r.match_kind == "none" and r.nearest_id == j26.fill_id.iloc[0]) for r in e.itertuples()))
    rows.append(("ECL #5867 (Jun 26) start 08:31 and end 09:33 lines are matched to, or listed with, the Jun 26 fill",
                 "pass" if ok else "FAIL",
                 "; ".join(f"{r.match_kind} {r.matched_id or ''} (nearest {r.nearest_id} {r.nearest_offset_min:+.0f} min)"
                           if r.match_kind == "none" else f"{r.match_kind} {r.matched_id}" for r in e.itertuples())))
    return pd.DataFrame(rows, columns=["check", "result", "detail"])


def write_report(lab: Labels, out: Path, rag_answers: dict[str, dict], data_root: Path,
                 argv: list[str], review_path: Path | None = None) -> Path:
    f = lab.fills
    nf = lab.non_fills
    m = lab.mentions
    p = lab.params
    parts = [
        "# Fill events and episodes: loads " + ", ".join(lab.loads.load_id) + "\n",
        f"Generated {datetime.now():%Y-%m-%d %H:%M} by `python -m fridge_twin.labels {' '.join(argv)}`.  \n"
        f"Data (read-only): `{data_root}`. Times are US Central.\n",
        "Tables in this folder: `fills.csv`, `non_fills.csv`, `boiloff.csv`, `episodes.csv`, "
        "`exclusions.csv`, `logbook_mentions.csv`, `needs_confirmation.csv`.\n",
        "## Counts per load and type\n",
        "Production-mode fills are labelled (they are real fills) but fall outside the phase-1 episodes.\n",
        md_table(_counts(lab)),
        "## Human review applied\n",
        _review_section(lab, review_path),
        "## Checks from the issue\n",
        md_table(_checks(lab)),
        "## Fills\n",
        md_table(f[["fill_id", "load", "type", "mode", "start", "end", "nose_start_pct", "nose_end_pct",
               "max_run_turns", "max_bypass_turns", "reached_target", "overfill", "operator_lhe_drawn_L",
               "logbook_ids", "confidence", "episode_id"]].assign(review=lab.fills.reindex(columns=["review"]).fillna("")["review"])),
        "Cold fills that reach Heat-Ex Top do so by design (`overfill` is False); a top-up that reaches "
        "Heat-Ex Top is flagged as an overfill: liquid past a top-up's target (Heat-Ex Bottom) is only seen when it "
        "reaches Heat-Ex Top, the next sensor up.\n",
        "## Boil-off cooling\n",
        md_table(lab.boiloff[["boiloff_id", "load", "start", "end", "duration_h", "nose_dry_start", "nose_dry_end",
                         "next_fill_at", "min_sep_slm", "logbook_ids", "flags"]]),
        "`nose_dry_start`/`nose_dry_end`: the dry spell (nose <= 1%, or the probe reading 100% while the "
        "resistors say dry) overlapping the interval or the 6 h before it. `next_fill_at`: the first fill "
        "after it went dry.\n",
        "## Episodes\n",
        md_table(lab.episodes.drop(columns="over_max_reason")),
        f"### Episodes longer than {p['episodes'].max_episode_h:g} h\n",
        "An episode is cut only at a fill end that leaves a fill for the rest (so each starts with a full "
        "nose), and a boil-off recovery is never split, so some run past the maximum:\n",
        md_table(lab.episodes[lab.episodes.over_max_reason != ""][["episode_id", "load", "episode_type", "duration_h",
                                                               "over_max_reason"]]),
        "### Excluded windows\n",
        md_table(lab.exclusions.groupby(["load", "reason"]).agg(windows=("start", "size"), hours=("duration_h", "sum"))
            .round(1).reset_index()),
        "Every window, with its detail, is in `exclusions.csv`.\n",
        "## Valve openings that are not fills\n",
        md_table(nf.groupby(["load", "kind"]).size().rename("count").reset_index()),
        md_table(nf[~nf.kind.isin(["production_feed", "feed"])][["non_fill_id", "load", "kind", "start", "end",
                                                             "reason", "logbook_ids"]]),
        "`feed` (sub-turn opening with the nose already full) and `production_feed` (continuous feed with the "
        "boosters on) rows are listed in `non_fills.csv`.\n",
        "### Production kicks (excluded from fills for now)\n",
        "In production, with the nose full and the valve already open on the continuous feed, the run valve "
        f"is kicked up for at most {p['detect'].kick_max_minutes} min (bypass below "
        f"{p['detect'].kick_max_bypass_turns} turns), usually right after Heat-Ex Bottom goes dry; Heat-Ex "
        "Bottom comes back wet. Like Jun 13 2024 16:50 and 17:25. Operators sometimes log these as fills "
        "(e.g. ECL #5493).\n",
        md_table(nf[nf.kind == "production_kick"][["non_fill_id", "load", "start", "end", "duration_min",
                                              "max_run_turns", "max_bypass_turns", "logbook_ids"]]),
        "Near misses, still labelled fills: production-mode openings with the nose already full that "
        "last at most 10 min, or open the bypass, or start from a closed valve.\n",
        md_table(f[(f["mode"] == "production") & (f.nose_start_pct >= 99) & (f.duration_min <= 10)]
            [["fill_id", "load", "start", "end", "duration_min", "max_run_turns", "max_bypass_turns",
              "reached_target", "logbook_ids"]]),
        "## Logbook matching\n",
        f"{len(m)} fridge-fill mentions in the logbooks during the loads: "
        + ", ".join(f"{k} {v}" for k, v in m.match_kind.value_counts().items()) + ".\n",
        "### Mentions not matched to any labelled event\n",
        md_table(m[m.match_kind == "none"][["mention_id", "entry", "ref_time", "stated_start", "phase", "text",
                                       "nearest_id", "nearest_offset_min"]]),
        "`nearest_offset_min`: minutes from the stated time to the nearest event (its start for a start "
        "line, its end for an end line); + means the event came later.\n",
        "## Needs human confirmation\n",
        _confirmations(lab.ambiguous, rag_answers),
        "## Method\n",
        _method(p),
    ]
    path = out / "report.md"
    path.write_text("\n".join(parts))
    return path


REVIEW_ACTION_NOTES = {
    "excluded": "dropped from the labels (an unmatched logbook mention is kept in logbook_mentions.csv as "
                "`excluded_by_review` and is no longer asked about)",
    "relabelled": "kind changed (and the times, if given); moved to another table when the family changed",
    "corrected": "start and/or end replaced",
    "trimmed": "not reviewed, but shared minutes with a corrected or relabelled event: trimmed to the minutes around "
               "it, or dropped if inside it (the reviewed times win)",
    "ok": "confirmed as labelled",
    "unsure": "nothing applied; kept and listed under needs human confirmation",
    "wrong": "marked wrong with no corrected time or kind: ambiguous, so nothing applied; kept and listed under "
             "needs human confirmation",
    "not_applied": "could not be applied (orphan, no live event with that id and start, bad time or kind)",
    "outside_loads": "row for a load not labelled in this run",
}


def _review_section(lab: Labels, review_path: Path | None) -> str:
    log = lab.review_log
    if log is None:
        return ("_Not applied_: these are the detector's raw labels (`--no-review`, or no review file).\n")
    from .apply_review import ACTIONS
    out = [f"Applied `{review_path}` after detection (overrides after detect): LHe draws, episodes and the cases "
           "below use the reviewed labels; `review.csv` and the plots stay keyed on the detector's ids and start "
           "times. Ids are the detector's and are not renumbered after drops; a relabelled event keeps its id "
           "(so a fill can have an N or M id). Reviewed fills (ok, corrected, relabelled) have confidence "
           "`reviewed`; the tables' `review` column says what was done.\n"]
    counts = log.action.value_counts()
    out.append(md_table(pd.DataFrame([dict(action=a, rows=int(counts.get(a, 0)), meaning=REVIEW_ACTION_NOTES[a])
                                      for a in ACTIONS])))
    out.append(_before_after(lab))
    ch = log[log.action.isin(["relabelled", "corrected", "trimmed"])]
    out.append(f"### Corrections ({len(ch)})\n")
    if len(ch):
        out.append(md_table(pd.DataFrame(dict(
            id=ch.id, load=ch.load, action=ch.action,
            old=ch.kind + " " + ch.start + "-" + ch.end.str[-5:],
            new=[f"{k or kind} {s or a}-{(e or b)[-5:]}" for k, kind, s, a, e, b in
                 zip(ch.new_kind, ch.kind, ch.new_start, ch.start, ch.new_end, ch.end)],
            note=[n or (d if a == "trimmed" else "") for n, d, a in zip(ch.note, ch.detail, ch.action)]))))
    ov = _overlaps(lab)
    out.append(f"### Reviewed events that now overlap another event ({len(ov)})\n")
    out.append(md_table(ov, empty="_none_\n") + ("\nA corrected time can run into a neighbouring event; check these.\n"
                                                 if len(ov) else ""))
    for action, title in (("excluded", "Excluded"), ("unsure", "Unsure (flagged)"), ("wrong", "Wrong, no correction (flagged)"),
                          ("not_applied", "Not applied")):
        sub = log[log.action == action]
        if len(sub):
            out.append(f"### {title} ({len(sub)})\n")
            out.append(md_table(sub[["id", "load", "kind", "start", "end", "verdict", "note", "detail"]]))
    return "\n".join(out)


def _overlaps(lab: Labels) -> pd.DataFrame:
    """Pairs of labelled events (fills, reviewable non-fills, boil-off) sharing a minute, where one was reviewed."""
    from .plots import REVIEW_KINDS
    nf = lab.non_fills[lab.non_fills.kind.isin(REVIEW_KINDS)]
    ev = pd.concat([lab.fills.assign(id=lab.fills.fill_id, kind=lab.fills.type + " (" + lab.fills["mode"] + ")"),
                    nf.assign(id=nf.non_fill_id), lab.boiloff.assign(id=lab.boiloff.boiloff_id, kind="boiloff")])
    ev = ev.reindex(columns=["id", "kind", "start", "end", "review"]).fillna({"review": ""}).sort_values("start")
    rows = []
    recs = list(ev.itertuples())
    for i, a in enumerate(recs):
        for b in recs[i + 1:]:
            if b.start > a.end:
                break
            if a.review in ("corrected", "relabelled") or b.review in ("corrected", "relabelled"):
                rows.append(dict(event=f"{a.id} {a.kind}", span=f"{a.start:%Y-%m-%d %H:%M}-{a.end:%m-%d %H:%M}",
                                 overlaps=f"{b.id} {b.kind}", other_span=f"{b.start:%Y-%m-%d %H:%M}-{b.end:%m-%d %H:%M}"))
    return pd.DataFrame(rows, columns=["event", "span", "overlaps", "other_span"])


def _before_after(lab: Labels) -> str:
    """Event counts per load and type, detector vs reviewed."""
    rows = []
    for l in lab.loads.load_id:
        for name, x in (("detector", lab.raw), ("reviewed", lab)):
            f = x.fills[x.fills.load == l]
            nf = x.non_fills[(x.non_fills.load == l) & ~x.non_fills.kind.isin(["feed", "production_feed"])]
            rows.append({"load": l, "labels": name,
                         **{k: int(((f.type + " (" + f["mode"] + ")") == k).sum()) for k in
                            ("top_up (hold)", "cold_fill (hold)", "top_up (production)", "cold_fill (production)")},
                         "non-fills (reviewable)": len(nf), "boil-off": int((x.boiloff.load == l).sum()),
                         "episodes": int((x.episodes.load == l).sum()),
                         "hold fills in episodes": int(((f["mode"] == "hold") & (f.episode_id != "")).sum())})
    return "### Counts, detector vs reviewed\n\n" + md_table(pd.DataFrame(rows))


def _confirmations(amb: pd.DataFrame, answers: dict[str, dict]) -> str:
    if amb.empty:
        return "_none_\n"
    out = []
    for r in amb.itertuples():
        ans = answers.get(f"{r.case_id}::{r.question}")
        out.append(f"### {r.case_id}: {r.kind}: needs human confirmation\n")
        out.append(f"- **What**: {r.subject}\n- **Why**: {r.detail}\n- **RAG question**: {r.question}\n")
        if ans:
            body = ans["answer"].strip().replace("\n", "\n  > ")
            out.append(f"- **RAG answer** ({ans['asked_at']}):\n\n  > {body}\n")
        else:
            out.append("- **RAG answer**: not yet consulted (run with `--ask-rag`).\n")
    return "\n".join(out)


def _method(p: dict) -> str:
    d, l, e = (asdict(p[k]) for k in ("detect", "lhe", "episodes"))
    return f"""**Fill detection** (`fridge_twin/labels/detect.py`). Valve positions are the measured RV Pot / BV Pot.
A minute is open when either valve is above {d['open_turns']} turns. Boil-off cooling is a valve at
>= {d['boiloff_valve_turns']} turns with the separator return below {d['boiloff_sep_slm']} slm for at least
{d['boiloff_min_minutes']} min (gaps up to {d['boiloff_merge_gap_min']} min bridged); it is a mode, not a fill.
With the boosters on, only openings of >= {d['production_fill_turns']} turns are fill candidates (the rest is
the production feed). A candidate is a fill when liquid arrives: the nose rises by >= {d['arrival_nose_rise']}%,
or Heat-Ex Bottom rises by >= {d['arrival_hxbot_rise']} ohm and reads wet (a rise alone can
be the fridge pressure dropping when the GV bypass opens). No liquid: a blip (<= {d['blip_max_minutes']} min),
a fill stall, or, with the nose already full, a no-response; a sub-{d['feed_max_turns']}-turn opening with a
full nose is a continuous feed. A fill from a nose at <= {d['dry_nose_pct']}% is a cold fill, otherwise a top-up.
The target reached is read from Heat-Ex Top / Bottom reading wet by {d['settle_min']} min after
the close. Heat-Ex Bottom is wet at or above a threshold that follows the bath temperature (from fridge pressure):
a wet sensor reads less when the bath is warmer, ~1426 ohm at 1.1 K down to ~1253 ohm at 4.1 K (`labels/wet.py`,
fitted on L06 + L07 only). Heat-Ex Top has no such fit and is wet at or above {d['wet_ohm']:.0f} ohm, which is also
Heat-Ex Bottom's threshold for minutes with no bath temperature. Nose readings of >= 99% while Ann-Plate Top is below {d['nose_fault_ap_ohm']:.0f} ohm are treated as a
probe fault (seen Jul 6-7 2024).

**Operator LHe draw** (`fridge_twin/labels/lhe.py`). Lines are fitted to the magnet LHe level (litres) over
{l['pre_min']} min before the valve opens and {l['post_min']} min starting {l['settle_min']} min after it closes
(skipping the level reading's transient). The draw is the step between the two lines at the middle of the fill,
so the magnet's own boil-off trend is not counted. With fewer than {l['min_points']} clean points on one side,
the other side's slope is used for both (`trend_pre_only` / `trend_post_only`). Magnet fills from the QT dewars
(Valve_study `qt_fills.csv`) are kept out of the fit windows with a {l['magnet_margin_min']} min margin, and the
windows never reach across one (`+magnet_fill_in_fit_window`); other fridge fills and boil-off intervals are kept
out the same way. When a magnet fill overlaps the fridge fill itself the two flows cannot be told apart in one
level reading, and the draw is left empty (`magnet_fill_overlap`).

**Episodes** (`fridge_twin/labels/episodes.py`). Inside each load, production (boosters), pump stack off,
unknown pump state, >= {e['atm_torr']:.0f} Torr (1 atm), magnet quenches (`quenches.csv`; +{e['soft_quench_h']:g} h
soft, +{e['hard_quench_h']:g} h hard) and data gaps >= {e['gap_min']} min are excluded. The remaining stretches with
a hold-mode fill are split at fill ends into pieces of {e['min_episode_h']:g}-{e['max_episode_h']:g} h where
possible; stretches shorter than {e['min_stretch_h']:g} h or with no fill are listed as excluded. Boil-off cooling
(and a fill straight after it) is never excluded as production; a stretch with boil-off but no hold-mode fill is
one `boiloff` episode (a recovery), not split.

**Logbook matching** (`fridge_twin/labels/logbook.py`). Fridge-fill lines are found in ELOG + ECL and their
clock times read relative to the comment or entry time; a start line is matched to the fill start (up to 60 min
of preparation), an end line to the fill end, others to the whole fill, within 15 min. A fill's confidence is
`stated` when a logbook line with a time matches it, `inferred` otherwise.
"""
