"""Apply the human review (`<out>/plots/review.csv`) to the detector's labels: "overrides after detect".

The detector's tables stay as they are; `apply_review` returns reviewed copies plus a log of what it did. A row is
matched to its event on (id, start): the detector's id and ORIGINAL start, which is what review.csv is keyed on, so
applying a correction never orphans its own row. Only rows with something typed in them count.

Per row (verdict first, then the corrections):
    exclude          the event is dropped (an unmatched logbook mention gets match_kind `excluded_by_review` instead,
                     so the logbook line stays in logbook_mentions.csv but is no longer asked about)
    unsure           nothing is applied, even typed times or kind; the event is kept, `review` = unsure, and it is
                     listed in needs_confirmation
    wrong, no correction   ambiguous (wrong how?), so nothing is applied: kept, `review` = wrong, needs_confirmation
    new_start / new_end    replace the times (`review` = corrected)
    new_kind               relabel (`review` = relabelled): a fill kind ("cold_fill (hold)") sets type and mode; across
                     families the event moves table (fill <-> non-fill <-> boil-off; a mention becomes a new event)
    ok, nothing else       `review` = ok
Then the reviewed times win: an unreviewed event that shares a minute with a corrected or relabelled event of the same
table is trimmed back to the minutes around it, or dropped if it lies inside it (`review` = trimmed, logged as
`trimmed` with what happened). Two reviewed events that overlap are left as they are and logged (`not_applied`).
A fill reviewed as ok, corrected or relabelled gets confidence `reviewed`. Ids never change: a relabelled event keeps
its detector id (so N001 can be a fill), which is what review.csv and the plots refer to. Rows that cannot be applied
(orphans, no live event with that id and start, a bad time or kind) are logged as `not_applied`, never dropped.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from .. import sources as S
from ..util import MIN

FMT = "%Y-%m-%d %H:%M"
REVIEW_FIELDS = ("verdict", "note", "new_start", "new_end", "new_kind")
ORPHAN = " (no longer labelled)"
FILL_KINDS = tuple(f"{t} ({m})" for t in ("top_up", "cold_fill") for m in ("hold", "production"))
ID_COL = {"fill": "fill_id", "non_fill": "non_fill_id", "boiloff": "boiloff_id", "mention": "mention_id"}
LOG_COLUMNS = ["id", "load", "kind", "start", "end", "verdict", "action", "new_kind", "new_start", "new_end",
               "note", "detail"]
# actions, in report order
ACTIONS = ("excluded", "relabelled", "corrected", "trimmed", "ok", "unsure", "wrong", "not_applied", "outside_loads")
FLAGGED = ("unsure", "wrong")


@dataclass
class Tables:
    fills: pd.DataFrame
    non_fills: pd.DataFrame
    boiloff: pd.DataFrame
    mentions: pd.DataFrame


def load_review(path: Path) -> pd.DataFrame:
    """review.csv as strings, every reviewer column present (orphans included: they are reported, not applied)."""
    r = pd.read_csv(path, dtype=str, keep_default_na=False)
    for col in REVIEW_FIELDS:
        if col not in r:
            r[col] = ""
    return r


def _family(kind: str) -> str:
    if kind.startswith(("top_up", "cold_fill")):
        return "fill"
    if kind == "boiloff":
        return "boiloff"
    if kind.startswith("logbook_unmatched"):
        return "mention"
    return "non_fill"


def _valid_kinds() -> set[str]:
    from .plots import relabel_kinds
    return set(relabel_kinds())


def _s(t) -> str:
    return "" if pd.isna(t) else f"{S.central(t):{FMT}}"


def _events(t: Tables) -> dict[tuple[str, str], tuple[str, int, str]]:
    """(id, start 'YYYY-MM-DD HH:MM') -> (family, row label, kind), the same ids/starts `plots.events` gives."""
    out = {}
    for r in t.fills.itertuples():
        out[(r.fill_id, _s(r.start))] = ("fill", r.Index, f"{r.type} ({r.mode})")
    for r in t.non_fills.itertuples():
        out[(r.non_fill_id, _s(r.start))] = ("non_fill", r.Index, r.kind)
    for r in t.boiloff.itertuples():
        out[(r.boiloff_id, _s(r.start))] = ("boiloff", r.Index, "boiloff")
    m = t.mentions
    if len(m):
        for r in m[m.match_kind == "none"].itertuples():
            ts = r.stated_start if pd.notna(r.stated_start) else r.ref_time
            out[(r.mention_id, _s(ts))] = ("mention", r.Index, "logbook_unmatched")
    return out


def _time(s: str):
    if len(s) != 16:
        raise ValueError
    return S.central(pd.Timestamp(s))


def _load_of(t, loads: pd.DataFrame | None) -> str:
    if loads is None:
        return ""
    hit = loads[(loads.start <= t) & (loads.end >= t)]
    return hit.load_id.iloc[0] if len(hit) else ""


def apply_review(t: Tables, review: pd.DataFrame, loads: pd.DataFrame | None = None) -> tuple[Tables, pd.DataFrame]:
    """Apply `review` (review.csv, as `load_review` reads it) to the tables. Returns (reviewed copies, log): the log
    has one row per typed review row (LOG_COLUMNS), `action` one of ACTIONS. The input tables are not changed.
    `loads` (load_id, start, end) gives a mention turned into an event its load, and puts rows of loads that are not
    in it under `outside_loads` (not applied, only counted)."""
    out = Tables(*(df.copy() for df in (t.fills, t.non_fills, t.boiloff, t.mentions)))
    for name in ("fills", "non_fills", "boiloff"):
        df = getattr(out, name)
        df["review"] = ""
    ev = _events(t)
    kinds = _valid_kinds()
    load_ids = set(loads.load_id) if loads is not None else None
    log, drop, moves = [], {"fill": [], "non_fill": [], "boiloff": []}, []
    typed = review[(review.reindex(columns=REVIEW_FIELDS).fillna("") != "").any(axis=1)]

    for r in typed.itertuples():
        row = dict(id=r.id, load=r.load, kind=r.kind, start=r.start, end=r.end, verdict=r.verdict,
                   new_kind=r.new_kind, new_start=r.new_start, new_end=r.new_end, note=r.note, detail="")

        def done(action, detail=""):
            log.append(row | dict(action=action, detail=detail))

        if load_ids is not None and r.load and r.load not in load_ids:
            done("outside_loads", f"load {r.load} not labelled in this run")
            continue
        if r.kind.endswith(ORPHAN):
            done("not_applied", "orphan: its event is no longer labelled by the detector")
            continue
        hit = ev.get((r.id, r.start))
        if hit is None:
            done("not_applied", f"no labelled event {r.id} starting {r.start} (stale review.csv?)")
            continue
        fam, idx, kind = hit
        if r.verdict == "exclude":
            if fam == "mention":
                out.mentions.loc[idx, "match_kind"] = "excluded_by_review"
            else:
                drop[fam].append(idx)
            done("excluded")
            continue
        if r.verdict == "unsure":
            ignored = [f"{c} {getattr(r, c)}" for c in ("new_start", "new_end", "new_kind") if getattr(r, c)]
            _mark(out, fam, idx, "unsure")
            done("unsure", "nothing applied" + (f" (ignored: {', '.join(ignored)})" if ignored else ""))
            continue
        new_kind = r.new_kind if r.new_kind and r.new_kind != kind else ""
        if new_kind and new_kind not in kinds:
            done("not_applied", f"new_kind {new_kind!r} is not a label kind")
            continue
        try:
            a = _time(r.new_start) if r.new_start else None
            b = _time(r.new_end) if r.new_end else None
        except ValueError:
            done("not_applied", f"bad time (want 'YYYY-MM-DD HH:MM'): {r.new_start!r} / {r.new_end!r}")
            continue
        src = _table(out, fam)
        start = a if a is not None else _start_of(src, fam, idx)
        end = b if b is not None else _end_of(src, fam, idx, start)
        if not start <= end:
            done("not_applied", f"start {start:{FMT}} after end {end:{FMT}}")
            continue
        if not new_kind and a is None and b is None:
            if r.verdict == "wrong":
                _mark(out, fam, idx, "wrong")
                done("wrong", "marked wrong with no corrected time or kind: kept, needs confirmation")
            elif r.verdict == "ok":
                _mark(out, fam, idx, "ok")
                done("ok")
            else:
                done("not_applied", "note only: nothing to apply")
            continue
        if fam == "mention" and not new_kind:
            done("not_applied", "a logbook mention can only be excluded or relabelled as an event")
            continue
        if new_kind and _family(new_kind) != fam:
            moves.append((fam, idx, new_kind, start, end, r))
            if fam != "mention":
                drop[fam].append(idx)
            done("relabelled", f"{kind} -> {new_kind}")
            continue
        _retime(src, fam, idx, start, end)
        if new_kind:
            _rekind(src, fam, idx, new_kind, kind, r.note)
        _mark(out, fam, idx, "relabelled" if new_kind else "corrected")
        done("relabelled" if new_kind else "corrected", f"{kind} -> {new_kind}" if new_kind else "")

    for fam, idxs in drop.items():
        name = {"fill": "fills", "non_fill": "non_fills", "boiloff": "boiloff"}[fam]
        setattr(out, name, getattr(out, name).drop(index=idxs))
    for fam, idx, new_kind, start, end, r in moves:
        _move(out, t, fam, idx, new_kind, start, end, r, loads)
    for fam in ("fill", "non_fill", "boiloff"):
        log += _trim_overlaps(out, fam)

    out.fills.loc[out.fills.review.isin(["ok", "corrected", "relabelled"]), "confidence"] = "reviewed"
    for name in ("fills", "non_fills", "boiloff"):
        df = getattr(out, name).sort_values("start", kind="stable").reset_index(drop=True)
        setattr(out, name, df)
    out.mentions = out.mentions.reset_index(drop=True)
    return out, pd.DataFrame(log, columns=LOG_COLUMNS)


CHANGED = ("corrected", "relabelled")


def _trim_overlaps(out: Tables, fam: str) -> list[dict]:
    """Let corrected / relabelled events win over the unreviewed events of their table that share a minute with
    them: trim the neighbour to the minutes before (or after) the reviewed interval, or drop it if nothing is left.
    Returns log rows. Overlaps between two reviewed events are logged, not resolved."""
    name = {"fill": "fills", "non_fill": "non_fills", "boiloff": "boiloff"}[fam]
    df, idc = getattr(out, name), ID_COL[fam]
    kind_of = lambda r: f"{r['type']} ({r['mode']})" if fam == "fill" else ("boiloff" if fam == "boiloff" else r["kind"])  # noqa: E731
    log, drop = [], []
    for i in df.index[df.review.isin(CHANGED)]:
        a, b = df.at[i, "start"], df.at[i, "end"]
        for j in df.index[(df.index != i) & (df.start <= b) & (df.end >= a)]:
            if j in drop:
                continue
            n = df.loc[j]
            row = dict(id=n[idc], load=n["load"], kind=kind_of(n), start=_s(n.start), end=_s(n.end), verdict="",
                       new_kind="", note="")
            if n.review in CHANGED + ("ok",):
                log.append(row | dict(action="not_applied", new_start="", new_end="",
                                      detail=f"overlaps reviewed {df.at[i, idc]} ({_s(a)}-{_s(b)[-5:]}); both reviewed, left as is"))
                continue
            s, e = (n.start, min(n.end, a - MIN)) if n.start < a else (b + MIN, n.end)
            why = f"overlapped reviewed {df.at[i, idc]} ({_s(a)}-{_s(b)[-5:]})"
            if s > e:
                drop.append(j)
                log.append(row | dict(action="trimmed", new_start="", new_end="", detail=f"dropped: inside {why[11:]}"))
                continue
            _retime(df, fam, j, s, e)
            df.at[j, "review"] = "trimmed"
            log.append(row | dict(action="trimmed", new_start=_s(s), new_end=_s(e), detail=f"trimmed to {_s(s)}-{_s(e)[-5:]}: {why}"))
    setattr(out, name, df.drop(index=drop))
    return log


def _table(t: Tables, fam: str) -> pd.DataFrame:
    return {"fill": t.fills, "non_fill": t.non_fills, "boiloff": t.boiloff, "mention": t.mentions}[fam]


def _mark(t: Tables, fam: str, idx, action: str) -> None:
    if fam != "mention":
        _table(t, fam).loc[idx, "review"] = action


def _start_of(df, fam, idx):
    if fam == "mention":
        r = df.loc[idx]
        return S.central(r.stated_start if pd.notna(r.stated_start) else r.ref_time)
    return df.loc[idx, "start"]


def _end_of(df, fam, idx, start):
    return start if fam == "mention" else df.loc[idx, "end"]


def _minutes(a, b) -> int:
    return int((b - a) / MIN) + 1


def _retime(df: pd.DataFrame, fam: str, idx, a, b) -> None:
    df.loc[idx, "start"], df.loc[idx, "end"] = a, b
    if fam == "boiloff":
        df.loc[idx, "duration_h"] = round(_minutes(a, b) / 60, 2)
    else:
        df.loc[idx, "duration_min"] = _minutes(a, b)


def _fill_kind(kind: str) -> tuple[str, str]:
    typ, mode = kind.split(" (")
    return typ, mode.rstrip(")")


def _rekind(df: pd.DataFrame, fam: str, idx, new_kind: str, old_kind: str, note: str) -> None:
    """Relabel within the family: a fill's type and mode, a non-fill's kind."""
    if fam == "fill":
        df.loc[idx, "type"], df.loc[idx, "mode"] = _fill_kind(new_kind)
        df.loc[idx, "overfill"] = bool(df.loc[idx, "type"] == "top_up" and df.loc[idx, "reached_target"] == "heatex_top")
    elif fam == "non_fill":
        df.loc[idx, "kind"] = new_kind
        df.loc[idx, "reason"] = _relabel_reason(old_kind, note)


def _relabel_reason(old_kind: str, note: str) -> str:
    return f"relabelled by review from {old_kind}" + (f": {note}" if note else "")


def _move(out: Tables, raw: Tables, fam: str, idx, new_kind: str, a, b, r, loads) -> None:
    """Add the event `idx` of family `fam` (from the raw tables) to `new_kind`'s table, as [a, b]."""
    src = _table(raw, fam).loc[idx]
    old_kind = r.kind
    get = lambda c, d=np.nan: src[c] if c in src.index and not (np.isscalar(src[c]) and pd.isna(src[c])) else d  # noqa: E731
    if fam == "mention":
        load = _load_of(a, loads) or r.load
        logbook = src.entry
        mode = ""   # filled in by `remeasure`
        out.mentions.loc[out.mentions.mention_id == r.id, ["match_kind", "matched_id"]] = ["reviewed_as_event", r.id]
    else:
        load, logbook = src.load, get("logbook_ids", "")
        mode = get("mode", "hold")
    common = dict(load=load, start=a, end=b, max_run_turns=get("max_run_turns"),
                  max_bypass_turns=get("max_bypass_turns"), logbook_ids=logbook, review="relabelled")
    to = _family(new_kind)
    flag = f"relabelled_from_{old_kind.replace(' ', '_').replace('(', '').replace(')', '')}"
    if to == "fill":
        typ, mode = _fill_kind(new_kind)
        row = common | dict(fill_id=r.id, type=typ, mode=mode, duration_min=_minutes(a, b),
                            nose_start_pct=get("nose_start_pct"), nose_end_pct=get("nose_end_pct"),
                            reached_target=get("reached_target", "none"), overfill=False, flags=flag,
                            confidence="reviewed")
        out.fills = pd.concat([out.fills, pd.DataFrame([row])], ignore_index=True)
    elif to == "non_fill":
        row = common | dict(non_fill_id=r.id, kind=new_kind, mode=mode, duration_min=_minutes(a, b),
                            nose_start_pct=get("nose_start_pct"), nose_end_pct=get("nose_end_pct"),
                            reason=_relabel_reason(old_kind, r.note))
        out.non_fills = pd.concat([out.non_fills, pd.DataFrame([row])], ignore_index=True)
    else:
        row = common | dict(boiloff_id=r.id, duration_h=round(_minutes(a, b) / 60, 2), flags=flag)
        out.boiloff = pd.concat([out.boiloff, pd.DataFrame([row])], ignore_index=True)


# --------------------------------------------------------------------------- re-measure (needs the frame)

def remeasure(t: Tables, frame: pd.DataFrame, p) -> Tables:
    """Re-read the measured columns (nose, valve turns, target, ...) of every corrected or relabelled event over its
    reviewed interval, the way detect.py does. The reviewed type, mode and kind are kept."""
    from .detect import _boiloff_table, _describe, valid_nose
    from .wet import bath_t, hx_bot_threshold
    f = frame.copy()
    if "pump" not in f:
        f["pump"] = "backing"
    f["hx_bot_wet_margin"] = f["hx_bot"] - hx_bot_threshold(bath_t(f), p.wet_ohm)
    nose = valid_nose(f, p)
    t = replace(t, fills=t.fills.copy(), non_fills=t.non_fills.copy(), boiloff=t.boiloff.copy())
    changed = CHANGED + ("trimmed",)

    for i in t.fills.index[t.fills.review.isin(changed)]:
        r = t.fills.loc[i]
        d = _describe(f, nose, r.start, r.end, p)
        flags = [x for x in d["flags"].split(";") if x and x != "production_mode"]
        if r["mode"] == "production":
            flags.append("production_mode")
        flags += [x for x in str(r["flags"]).split(";") if x.startswith("relabelled_from_")]
        for c in ("duration_min", "nose_start_pct", "nose_end_pct", "max_run_turns", "max_bypass_turns",
                  "reached_target"):
            t.fills.at[i, c] = d[c]
        t.fills.at[i, "overfill"] = bool(r.type == "top_up" and d["reached_target"] == "heatex_top")
        t.fills.at[i, "flags"] = ";".join(dict.fromkeys(flags))
    for i in t.non_fills.index[t.non_fills.review.isin(changed)]:
        r = t.non_fills.loc[i]
        d = _describe(f, nose, r.start, r.end, p)
        for c in ("duration_min", "nose_start_pct", "nose_end_pct", "max_run_turns", "max_bypass_turns"):
            t.non_fills.at[i, c] = d[c]
        if pd.isna(r["mode"]) or r["mode"] == "":
            t.non_fills.at[i, "mode"] = d["mode"]
    for i in t.boiloff.index[t.boiloff.review.isin(changed)]:
        r = t.boiloff.loc[i]
        d = _boiloff_table(f, nose, [(r.start, r.end)], t.fills, p).iloc[0]
        old = [x for x in str(r["flags"] if pd.notna(r["flags"]) else "").split(";") if x.startswith("relabelled_from_")]
        for c in d.index:
            if c not in ("start", "end"):
                t.boiloff.at[i, c] = d[c]
        t.boiloff.at[i, "flags"] = ";".join(filter(None, [d["flags"]] + old))
    return t


# --------------------------------------------------------------------------- outputs

def review_cases(log: pd.DataFrame) -> pd.DataFrame:
    """needs_confirmation rows for the events the reviewer left unsure, or marked wrong with no correction."""
    rows = []
    for r in log[log.action.isin(FLAGGED)].itertuples():
        why = "marked unsure" if r.action == "unsure" else "marked wrong, with no corrected time or kind"
        rows.append(dict(case_id=r.id, kind=f"review_{r.action}", subject=f"{r.id} {r.load} {r.start}-{r.end[-5:]}",
                         detail=f"{r.kind}: reviewer {why}" + (f" ({r.note})" if r.note else ""),
                         question=f"Reviewer {why} the {r.kind} label {r.id} ({r.start}-{r.end[-5:]}). "
                                  "What happened, and what should the label be?"))
    return pd.DataFrame(rows, columns=["case_id", "kind", "subject", "detail", "question"])
