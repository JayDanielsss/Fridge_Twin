"""Build every label table for the target loads (read-only on Data_Analaysis)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .. import sources as S
from ..util import MIN, runs
from .detect import Detection, Params, bridge, detect
from .episodes import EpisodeParams, cut_episodes, load_quenches
from .lhe import LheParams, operator_draw
from .microwaves import microwaves_on
from .logbook import extract_mentions, match_mentions, plain

DEFAULT_LOADS = ("L06", "L07", "L08")
FRAME_PAD_H = 12               # minutes read either side of the loads, so events at a load's edge are whole
BOILOFF_LOG_BEFORE_H = 6       # logbook entries this long before a boil-off interval may describe it ...
BOILOFF_LOG_AFTER_H = 12       # ... and this long after (end-of-shift summaries)
LHE_COLUMNS = ["operator_lhe_drawn_L", "lhe_method", "magnet_slope_pre_L_per_h", "magnet_slope_post_L_per_h",
               "magnet_fill_ids"]
MAX_PLAUSIBLE_DRAW_L = 25.0    # a draw above this is asked about (L06-L08 medians: cold fill 14 L, top-up 4 L)
BOILOFF_RE = re.compile(r"boil[- ]?off|vapou?rs?\b|equilibrium configuration|"
                        r"keep(?:ing)? (?:the )?(?:ammonia|fridge|target|nh3)[^.]{0,40}(?:cool|cold)|"
                        r"separa?tor[^.]{0,25}\b0 ?slm|closed? (?:the )?separa?tor|separa?tor (?:is |was )?closed",
                        re.I)


@dataclass
class Labels:
    loads: pd.DataFrame
    frame: pd.DataFrame
    detection: Detection
    fills: pd.DataFrame
    non_fills: pd.DataFrame
    boiloff: pd.DataFrame
    episodes: pd.DataFrame
    exclusions: pd.DataFrame
    mentions: pd.DataFrame
    ambiguous: pd.DataFrame
    magnet_fills: pd.DataFrame
    params: dict = field(default_factory=dict)
    raw: Labels | None = None            # the detector's labels when a review was applied (else None: these are raw)
    review_log: pd.DataFrame | None = None   # what the review did, row by row (apply_review.LOG_COLUMNS)

    @property
    def for_review(self) -> Labels:
        """The labels review.csv and the review plots are keyed on: always the detector's (raw) ones."""
        return self.raw if self.raw is not None else self


def _assign_load(df: pd.DataFrame, loads: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.insert(0, "load", None)
    for _, ld in loads.iterrows():
        df.loc[(df.start >= ld.start) & (df.start <= ld.end), "load"] = ld.load_id
    return df[df.load.notna()].reset_index(drop=True)


def _ids(df: pd.DataFrame, prefix: str, width: int, col: str) -> pd.DataFrame:
    df = df.reset_index(drop=True)
    df.insert(0, col, [f"{prefix}{i + 1:0{width}d}" for i in range(len(df))])
    return df


def build(root: Path, loads=DEFAULT_LOADS, params: Params = Params(), lhe_params: LheParams = LheParams(),
          ep_params: EpisodeParams = EpisodeParams(), cache_dir: Path | None = None,
          review: pd.DataFrame | None = None) -> Labels:
    """Label the loads. With `review` (review.csv as read by `apply_review.load_review`), the human review is applied
    after detection ("overrides after detect"); the returned labels are the reviewed ones and `.raw` holds the
    detector's. Without it the labels are the detector's own (`.raw` is None)."""
    ld = S.target_loads(root, list(loads))
    pad = pd.Timedelta(hours=FRAME_PAD_H)
    frame = S.minute_frame(root, ld.start.min() - pad, ld.end.max() + pad)
    frame["pump"] = S.pump_states(root).reindex(frame.index).fillna("no data")
    frame["microwaves"] = microwaves_on(S.splitter_temp(root, frame.index[0], frame.index[-1]).reindex(frame.index))
    cache = (cache_dir / "logbook_entries.json") if cache_dir else None
    entries = S.logbook_entries(root, cache)
    entries = entries[(entries.date >= ld.start.min() - pad) & (entries.date <= ld.end.max() + pad)]
    return label_frame(frame, ld, S.magnet_fills(root), entries, params, lhe_params, ep_params, review)


def label_frame(frame: pd.DataFrame, ld: pd.DataFrame, mf: pd.DataFrame, entries: pd.DataFrame,
                params: Params = Params(), lhe_params: LheParams = LheParams(),
                ep_params: EpisodeParams = EpisodeParams(), review: pd.DataFrame | None = None) -> Labels:
    """`build` on a minute frame already read (loads `ld`, magnet fills `mf`, logbook `entries`).

    Order: detect -> ids, LHe, logbook -> episodes, cases: the raw labels. With a review: apply it to the raw
    tables -> re-measure the changed events -> LHe and episodes again on the reviewed fills -> cases."""
    det = detect(frame, params)
    fills = _ids(_assign_load(det.fills, ld), "F", 3, "fill_id")
    non_fills = _ids(_assign_load(det.non_fills, ld), "N", 3, "non_fill_id")
    boil = _ids(_assign_load(det.boiloff, ld), "B", 2, "boiloff_id")
    fills = _with_lhe(frame, fills, boil, mf, lhe_params)

    # logbook
    events = pd.concat([fills[["fill_id", "start", "end"]],
                        non_fills[non_fills.kind.isin(["stall", "no_response", "blip", "boiloff_transition", "production_kick",
                                                         "vapour_cooling"])]
                        .rename(columns={"non_fill_id": "fill_id"})[["fill_id", "start", "end"]],
                        boil.rename(columns={"boiloff_id": "fill_id"})[["fill_id", "start", "end"]]]
                       ).sort_values("start").reset_index(drop=True)
    mentions = match_mentions(extract_mentions(entries), events)
    in_load = np.zeros(len(mentions), dtype=bool)
    for l in ld.itertuples():   # only mentions about the loads' time (their own or stated time)
        t = mentions.stated_start.fillna(mentions.ref_time)
        in_load |= ((t >= l.start) & (t <= l.end + pd.Timedelta(hours=1))).to_numpy()
    mentions = mentions[in_load].reset_index(drop=True)
    mentions.insert(0, "mention_id", [f"M{i + 1:03d}" for i in range(len(mentions))])

    def ids_for(event_id: str, kinds=("stated_time", "reference_time")):
        hit = mentions[mentions.match_kind.isin(kinds) & mentions.matched_id.fillna("").astype(str).str.split(";").apply(
            lambda xs: event_id in xs)]
        return "; ".join(dict.fromkeys(hit.entry))

    fills["logbook_ids"] = [ids_for(f) for f in fills.fill_id]
    fills["confidence"] = ["stated" if ids_for(f, ("stated_time",)) else "inferred" for f in fills.fill_id]
    non_fills["logbook_ids"] = [ids_for(n) for n in non_fills.non_fill_id]
    boil["logbook_ids"] = [_boiloff_entries(entries, r.start, r.end) for r in boil.itertuples()]

    quenches = load_quenches()
    raw = Labels(ld, frame, det, fills, non_fills, boil, pd.DataFrame(), pd.DataFrame(), mentions,
                 pd.DataFrame(), mf, dict(detect=params, lhe=lhe_params, episodes=ep_params))
    _episodes_and_cases(raw, quenches)
    if review is None:
        return raw
    return reviewed(raw, review, quenches)


def reviewed(raw: Labels, review: pd.DataFrame, quenches: pd.DataFrame | None = None) -> Labels:
    """The raw labels with the human review applied (see `apply_review`). The raw tables are not touched and stay
    in `.raw`: review.csv is keyed on the detector's start times, so plots and review.csv must use them."""
    from .apply_review import Tables, apply_review, remeasure, review_cases
    p = raw.params
    t, log = apply_review(Tables(raw.fills, raw.non_fills, raw.boiloff, raw.mentions), review, raw.loads)
    t = remeasure(t, raw.frame, p["detect"])
    fills = _with_lhe(raw.frame, t.fills, t.boiloff, raw.magnet_fills, p["lhe"])
    lab = Labels(raw.loads, raw.frame, raw.detection, fills, t.non_fills, t.boiloff, pd.DataFrame(), pd.DataFrame(),
                 t.mentions, pd.DataFrame(), raw.magnet_fills, p, raw=raw, review_log=log)
    _episodes_and_cases(lab, load_quenches() if quenches is None else quenches)
    lab.ambiguous = pd.concat([lab.ambiguous, review_cases(log)], ignore_index=True)
    return lab


def _with_lhe(frame: pd.DataFrame, fills: pd.DataFrame, boil: pd.DataFrame, mf: pd.DataFrame,
              lhe_params: LheParams) -> pd.DataFrame:
    """`fills` with the operator LHe draw columns (re)computed over each fill's own interval."""
    fills = fills.drop(columns=[c for c in LHE_COLUMNS if c in fills]).reset_index(drop=True)
    spans = [(r.start, r.end + lhe_params.settle_min * MIN) for r in fills.itertuples()]
    spans += [(r.start, r.end) for r in boil.itertuples()]
    draws = []
    for i, r in enumerate(fills.itertuples()):
        others = [sp for j, sp in enumerate(spans) if j != i]
        est = operator_draw(frame["mag_l"], r.start, r.end, mf, others, lhe_params)
        draws.append(dict(operator_lhe_drawn_L=est.litres, lhe_method=est.method,
                          magnet_slope_pre_L_per_h=est.slope_pre_l_per_h,
                          magnet_slope_post_L_per_h=est.slope_post_l_per_h,
                          magnet_fill_ids=est.magnet_fill_ids))
    return pd.concat([fills, pd.DataFrame(draws, index=fills.index, columns=LHE_COLUMNS)], axis=1)


def _episodes_and_cases(lab: Labels, quenches: pd.DataFrame) -> None:
    """Cut the episodes from `lab`'s fills and boil-off, tag each fill with its episode, find the ambiguous cases."""
    lab.episodes, lab.exclusions = cut_episodes(lab.frame, lab.loads, lab.fills, lab.boiloff, quenches,
                                                lab.params["episodes"])
    lab.fills["episode_id"] = ""
    for r in lab.episodes.itertuples():
        for fid in filter(None, r.fill_ids.split(";")):
            lab.fills.loc[lab.fills.fill_id == fid, "episode_id"] = r.episode_id
    lab.ambiguous = find_ambiguous(lab, lab.params["detect"])


def _boiloff_entries(entries: pd.DataFrame, start, end) -> str:
    win = entries[(entries.date >= start - pd.Timedelta(hours=BOILOFF_LOG_BEFORE_H))
                  & (entries.date <= end + pd.Timedelta(hours=BOILOFF_LOG_AFTER_H))]
    text = win.text.fillna("").map(plain) + " " + win.subject.fillna("")
    hit = win[text.str.contains(BOILOFF_RE)]
    return "; ".join(f"{r.log} #{r.id}" for r in hit.itertuples())


# --------------------------------------------------------------------------- ambiguous cases

def _t(ts) -> str:
    return f"{ts:%Y-%m-%d %H:%M}" if pd.notna(ts) else "?"


def find_ambiguous(lab: Labels, p: Params) -> pd.DataFrame:
    rows = []

    def add(case_id, kind, subject, detail, question):
        rows.append(dict(case_id=case_id, kind=kind, subject=subject, detail=detail, question=question))

    f = lab.fills
    for load, grp in f[f["flags"].str.contains("nose_at_100_before_fill") & (f["mode"] == "hold")].groupby("load"):
        add(f"G-{load}-nose100", "nose_full_at_start", ", ".join(grp.fill_id),
            f"{len(grp)} hold-mode fills in {load} start with the nose probe already at 100%; they are "
            "labelled top-ups because Heat-Ex Bottom went wet (liquid above the probe range).",
            f"In load {load} (2024), operators often opened the run valve for a few minutes while the nose "
            "level probe already read 100% (e.g. " + ", ".join(_t(t) for t in grp.start.head(4)) +
            "). Were these top-ups to Heat-Ex Bottom, and why was the nose probe at 100%?")
    for r in f.itertuples():
        reasons = [x for x in r.flags.split(";") if x in ("long_fill", "slow_feed_below_1_turn",
                                                           "nose_probe_implausible_at_start",
                                                           "heatex_top_wet_before_fill")]
        if r.reached_target == "none":
            reasons.append("no_fill_target_reached")
        if r.mode == "hold" and reasons:
            add(r.fill_id, "fill_" + "+".join(reasons), f"{r.fill_id} {r.load} {_t(r.start)}-{r.end:%H:%M}",
                f"{r.type}, {r.duration_min} min, nose {r.nose_start_pct}->{r.nose_end_pct}%, run/bypass "
                f"{r.max_run_turns}/{r.max_bypass_turns} turns, target {r.reached_target}; flags {r.flags}",
                f"What happened with the fridge (nose) fill between {_t(r.start)} and {r.end:%H:%M} on "
                f"{r.start:%b %d} 2024 (run valve {r.max_run_turns} turns, bypass {r.max_bypass_turns} turns, "
                f"nose {r.nose_start_pct}% -> {r.nose_end_pct}%)? Was it a normal top-up or cold fill?")
    unknown = f[f.operator_lhe_drawn_L.isna()]
    if len(unknown):
        add("G-lhe-unknown", "lhe_unknown", ", ".join(unknown.fill_id),
            f"{len(unknown)} fills have no operator LHe draw: " + "; ".join(
                f"{k} {len(g)}" for k, g in unknown.groupby("lhe_method")),
            "During June-July 2024, were the LHe amounts used by individual fridge (nose) fills ever logged, "
            "especially fills done during or right after a magnet fill?")
    odd = f[(f.operator_lhe_drawn_L < 0) | (f.operator_lhe_drawn_L > MAX_PLAUSIBLE_DRAW_L)]
    if len(odd):
        add("G-lhe-implausible", "lhe_implausible", ", ".join(odd.fill_id),
            f"draw below 0 L or above {MAX_PLAUSIBLE_DRAW_L:g} L (magnet level reading noisy or disturbed): " + "; ".join(
                f"{r.fill_id} {r.operator_lhe_drawn_L:+.1f} L" for r in odd.itertuples()),
            "How many litres of LHe does a typical fridge top-up and a cold fill take from the magnet "
            "(2024 logbook values)?")
    for r in lab.non_fills[lab.non_fills.kind.isin(["stall", "no_response"])].itertuples():
        add(r.non_fill_id, r.kind, f"{r.non_fill_id} {r.load} {_t(r.start)}-{r.end:%H:%M}", r.reason,
            f"On {r.start:%b %d} 2024 between {r.start:%H:%M} and {r.end:%H:%M} the run/bypass valves were "
            f"opened ({r.max_run_turns}/{r.max_bypass_turns} turns) but no liquid reached the nose. Was this a "
            "failed fridge fill (fill stall), or something else?")
    nf = lab.non_fills
    for r in nf[(nf.kind == "production_kick") & (nf.logbook_ids != "")].itertuples():
        add(r.non_fill_id, "production_kick_logged_as_fill", f"{r.non_fill_id} {r.load} {_t(r.start)}-{r.end:%H:%M}",
            f"{r.reason}; the logbook mentions it ({r.logbook_ids})",
            f"{r.logbook_ids} around {_t(r.start)} (2024): in production, the run valve was raised from the "
            f"continuous feed to {r.max_run_turns} turns for {r.duration_min} min with the nose already at 100%. "
            "Was this logged as a fridge fill, and is it the same operation as a hold-mode top-up?")
    for r in lab.boiloff.itertuples():
        if "nose_never_dry" in r.flags:
            add(r.boiloff_id, "boiloff_nose_not_dry", f"{r.boiloff_id} {r.load} {_t(r.start)}-{r.end:%H:%M}",
                f"valves open with the separator below {p.boiloff_sep_slm:g} slm, but the nose was never dry",
                f"On {r.start:%b %d} 2024 from {r.start:%H:%M} to {r.end:%H:%M} the run/bypass valves were open "
                "with the separator flow near 0 slm while the nose was not dry. Was this boil-off cooling, "
                "or a fill done with the separator closed?")
    m = lab.mentions
    for r in m[(m.match_kind == "none") & m.stated_start.notna()].itertuples():
        add(r.mention_id, "logbook_unmatched", f"{r.entry} ({_t(r.entry_time)})",
            f"\"{r.text}\" (stated {_t(r.stated_start)}); nearest event {r.nearest_id} "
            f"({r.nearest_offset_min:+.0f} min)",
            f"{r.entry} says \"{r.text[:160]}\". The DAQ shows no fridge fill at {_t(r.stated_start)}; the "
            f"nearest one is {r.nearest_offset_min:+.0f} min away. Was the logged time off, or was there no fill?")
    # long valve-open spans with a dry fridge that are not boil-off cooling
    fr, mode = lab.frame, lab.detection.minute_mode
    dry_open = (mode.isin(["production_feed", "non_fill"])) & (fr["ap_top"] < p.nose_fault_ap_ohm)
    for a, b in bridge(runs(dry_open), 30):
        if (b - a) >= pd.Timedelta(hours=1) and any((a >= l.start) & (a <= l.end) for l in lab.loads.itertuples()):
            add(f"D-{a:%m%d-%H%M}", "dry_open_not_boiloff", f"{_t(a)}-{_t(b)}",
                "valves open with dry resistors (Ann-Plate Top < "
                f"{p.nose_fault_ap_ohm:.0f} ohm) for {(b - a) / pd.Timedelta(hours=1):.1f} h, separator "
                f"{fr.sep_flow.loc[a:b].median():.0f} slm, pump {fr.pump.loc[a:b].mode().iat[0]}: not labelled boil-off",
                f"From {_t(a)} to {_t(b)} (2024) the fridge looks dry while the run/bypass valves were open and "
                f"the separator was at ~{fr.sep_flow.loc[a:b].median():.0f} slm. Was the fridge in boil-off "
                "cooling, a cooldown, or production? Why was the nose not filling?")
    add("Q-windows", "quench_window_length", "quenches.csv",
        f"quench windows use a default length (soft +{lab.params['episodes'].soft_quench_h:g} h, hard "
        f"+{lab.params['episodes'].hard_quench_h:g} h) after the logged quench time",
        "After a soft or hard magnet quench in June-July 2024, how long did it take for the fridge and "
        "magnet LHe level to return to normal hold operation?")
    return pd.DataFrame(rows, columns=["case_id", "kind", "subject", "detail", "question"])
