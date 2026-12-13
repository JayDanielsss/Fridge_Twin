"""Write the label tables (CSV) and the Markdown report."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import pandas as pd

from .pipeline import Labels

TIME_FMT = "%Y-%m-%d %H:%M"
FILL_TABLE = ["fill_id", "load", "type", "mode", "start", "end", "duration_min", "nose_start_pct",
              "nose_end_pct", "max_run_turns", "max_bypass_turns", "reached_target", "overfill",
              "operator_lhe_drawn_L", "lhe_method", "magnet_slope_pre_L_per_h", "magnet_slope_post_L_per_h",
              "magnet_fill_ids", "logbook_ids", "confidence", "episode_id", "flags"]


def _fmt(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in df.columns:
        if isinstance(df[c].dtype, pd.DatetimeTZDtype):
            df[c] = df[c].dt.strftime(TIME_FMT)
    return df


def _md(df: pd.DataFrame) -> str:
    if df.empty:
        return "_none_\n"
    df = _fmt(df).fillna("")
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(str(v).replace("|", "/").replace("\n", " ") for v in row) + " |")
    return "\n".join(lines) + "\n"


def write_tables(lab: Labels, out: Path) -> dict[str, Path]:
    out.mkdir(parents=True, exist_ok=True)
    tables = {
        "fills": lab.fills[FILL_TABLE],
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
    tz = "America/Chicago"
    T = lambda s: pd.Timestamp(s).tz_localize(tz)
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
                 argv: list[str]) -> Path:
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
        _md(_counts(lab)),
        "## Checks from the issue\n",
        _md(_checks(lab)),
        "## Fills\n",
        _md(f[["fill_id", "load", "type", "mode", "start", "end", "nose_start_pct", "nose_end_pct",
               "max_run_turns", "max_bypass_turns", "reached_target", "overfill", "operator_lhe_drawn_L",
               "logbook_ids", "confidence", "episode_id"]]),
        "Cold fills that reach Heat-Ex Top do so by design (`overfill` is False); a top-up that reaches "
        "Heat-Ex Top is flagged as an overfill: liquid past a top-up's target (Heat-Ex Bottom) is only seen when it "
        "reaches Heat-Ex Top, the next sensor up.\n",
        "## Boil-off cooling\n",
        _md(lab.boiloff[["boiloff_id", "load", "start", "end", "duration_h", "nose_dry_start", "nose_dry_end",
                         "next_fill_at", "min_sep_slm", "logbook_ids", "flags"]]),
        "`nose_dry_start`/`nose_dry_end`: the dry spell (nose <= 1%, or the probe reading 100% while the "
        "resistors say dry) overlapping the interval or the 6 h before it. `next_fill_at`: the first fill "
        "after it went dry.\n",
        "## Episodes\n",
        _md(lab.episodes.drop(columns="over_max_reason")),
        f"### Episodes longer than {p['episodes'].max_episode_h:g} h\n",
        "An episode is cut only at a fill end that leaves a fill for the rest (so each starts with a full "
        "nose), and a boil-off recovery is never split, so some run past the maximum:\n",
        _md(lab.episodes[lab.episodes.over_max_reason != ""][["episode_id", "load", "episode_type", "duration_h",
                                                               "over_max_reason"]]),
        "### Excluded windows\n",
        _md(lab.exclusions.groupby(["load", "reason"]).agg(windows=("start", "size"), hours=("duration_h", "sum"))
            .round(1).reset_index()),
        "Every window, with its detail, is in `exclusions.csv`.\n",
        "## Valve openings that are not fills\n",
        _md(nf.groupby(["load", "kind"]).size().rename("count").reset_index()),
        _md(nf[~nf.kind.isin(["production_feed", "feed"])][["non_fill_id", "load", "kind", "start", "end",
                                                             "reason", "logbook_ids"]]),
        "`feed` (sub-turn opening with the nose already full) and `production_feed` (continuous feed with the "
        "boosters on) rows are listed in `non_fills.csv`.\n",
        "### Production kicks (excluded from fills for now)\n",
        "In production, with the nose full and the valve already open on the continuous feed, the run valve "
        f"is kicked up for at most {p['detect'].kick_max_minutes} min (bypass below "
        f"{p['detect'].kick_max_bypass_turns} turns), usually right after Heat-Ex Bottom goes dry; Heat-Ex "
        "Bottom comes back wet. Like Jun 13 2024 16:50 and 17:25. Operators sometimes log these as fills "
        "(e.g. ECL #5493).\n",
        _md(nf[nf.kind == "production_kick"][["non_fill_id", "load", "start", "end", "duration_min",
                                              "max_run_turns", "max_bypass_turns", "logbook_ids"]]),
        "Near misses, still labelled fills: production-mode openings with the nose already full that "
        "last at most 10 min, or open the bypass, or start from a closed valve.\n",
        _md(f[(f["mode"] == "production") & (f.nose_start_pct >= 99) & (f.duration_min <= 10)]
            [["fill_id", "load", "start", "end", "duration_min", "max_run_turns", "max_bypass_turns",
              "reached_target", "logbook_ids"]]),
        "## Logbook matching\n",
        f"{len(m)} fridge-fill mentions in the logbooks during the loads: "
        + ", ".join(f"{k} {v}" for k, v in m.match_kind.value_counts().items()) + ".\n",
        "### Mentions not matched to any labelled event\n",
        _md(m[m.match_kind == "none"][["mention_id", "entry", "ref_time", "stated_start", "phase", "text",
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
or Heat-Ex Bottom rises by >= {d['arrival_hxbot_rise']} ohm and reaches {d['wet_ohm']:.0f} ohm (a rise alone can
be the fridge pressure dropping when the GV bypass opens). No liquid: a blip (<= {d['blip_max_minutes']} min),
a fill stall, or, with the nose already full, a no-response; a sub-{d['feed_max_turns']}-turn opening with a
full nose is a continuous feed. A fill from a nose at <= {d['dry_nose_pct']}% is a cold fill, otherwise a top-up.
The target reached is read from Heat-Ex Top / Bottom crossing {d['wet_ohm']:.0f} ohm by {d['settle_min']} min after
the close. Nose readings of >= 99% while Ann-Plate Top is below {d['nose_fault_ap_ohm']:.0f} ohm are treated as a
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
