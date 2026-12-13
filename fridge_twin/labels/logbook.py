"""Find fridge-fill mentions in the logbooks (ELOG + ECL) and match them to labelled events.

A **mention** is one line of an entry where a fill word (fill, filled, filling, refill, top-up) has a
fridge word near it (fridge, nose, Heat-Ex, run/bypass valve, fill procedure) and is not about the
magnet, purifier, shield, LN2 or a dewar, not "fill out [a form]", and not negated ("not filled").

Lines about plans ("need a fridge fill", "will fill", "until they start filling", "fill if the level drops")
are skipped; "if" marks a plan only when the fill word is not past tense ("filled ...; not sure if ..." is kept).

Clock times on the line are read relative to a **reference time**: the comment's own timestamp
(ECL "Comment by ... 06/08/2024 06:07:02:") or else the entry's. A one-digit hour (or 10-12) without
a.m./p.m. 1-12 may be 12-hour (zero-padded ones too: operators write "06:41 p.m"),
so both readings are tried. Of the readings on the reference day and the day before, the one nearest
the reference is used, no more than the log's lead after it:
`ECL_LEAD_MIN` for ECL (posted as things happen), `ELOG_LEAD_MIN` for ELOG (entries are edited later,
so their table rows can be hours after the posting time). So "18:28" in an ECL entry posted 01:53 is
the previous evening, and "8:39" posted 21:07 is 20:39.

ELOG entries are HTML (often a time | action table); they are flattened to one row per line first.
Explicit dates on a line ("06/18/2024 08:30 am", "June 15, 19:50") override the reference date.

Matching (see `match_mentions`):
- `stated_time`: the line's stated time falls in the event (within `tol_min`; a "start" line may
  also be up to `start_lead_min` early, for the separator raise before the valve opens).
- `reference_time`: no time on the line; the latest event that ended within `lookback_h` before the
  reference time (a weaker match, e.g. end-of-shift summaries).
- `none`: listed with the nearest event and its offset in minutes.
"""

from __future__ import annotations

import html
import re

import numpy as np
import pandas as pd

CENTRAL = "America/Chicago"
FILL_RE = re.compile(r"\b(?:re)?fill(?:ed|ing|s)?\b|\btop(?:ped)?[- ]?ups?\b", re.I)
FRIDGE_RE = re.compile(r"fridge|\bnose\b|heat[- ]?ex|run valve|bypass valve|fill(?:ing)? procedure|\bhx\b", re.I)
OTHER_RE = re.compile(r"magnet|purifier|shield|\bln2\b|dewar|liq ?[ab]\b|\blisa\b|liquefier|liquifier|"
                      r"\bqt\b|commercial|helium tank|\bout\b|\bin\b(?= (?:the|this) form)", re.I)
NEG_RE = re.compile(r"\b(?:not|n't|never|no)\b[^.]{0,15}$", re.I)
PLAN_RE = re.compile(r"\bneed(?:s|ed)?\b|\bplan|\bwill\b|\bshould\b|\bexpect|\bestimat|until they|"
                     r"from now|\bgoing to\b", re.I)
IF_RE = re.compile(r"\bif\b", re.I)   # a plan only when the fill word is not past tense ("fill if ...")
ECL_LEAD_MIN, ELOG_LEAD_MIN = 60, 12 * 60
MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
MONTH_RE = re.compile(r"\b(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|"
                      r"sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\.?\s+(\d{1,2})\b", re.I)
COMMENT_RE = re.compile(r"Comment by [^()]{1,60}\([^)]{1,30}\)\s+(\d{2}/\d{2}/\d{4} \d{2}:\d{2}:\d{2}):")
TIME_RE = re.compile(r"(?<![\d/.:])(\d{1,2}):(\d{2})(?::\d{2})?\s*([ap]\.?\s?m\b\.?)?(?![\d/])", re.I)

DATE_TIME_RE = re.compile(r"(?<![\d/])(\d{1,2})/(\d{1,2})(?:/(\d{4}))?\s*\|?\s*(?:at\s*)?(\d{1,2}):(\d{2})"
                          r"(?::\d{2})?\s*([ap]\.?\s?m\b\.?)?", re.I)
START_RE = re.compile(r"\bstart|\bbegin|\bbegan|prepar|\bopen(?:ed|ing)?\b|to 20 ?slm|separator flow to", re.I)
END_RE = re.compile(r"finish|\bstop|\bdone\b|\bclosed?\b|filled (?:up|to)|was filled|were filled|"
                    r"completed?|\bended\b", re.I)

MENTION_COLUMNS = ["entry", "log", "id", "entry_time", "ref_time", "stated_start", "stated_end", "phase",
                   "text"]


def plain(text: str) -> str:
    """HTML (ELOG export) -> text with one table row / paragraph per line."""
    t = re.sub(r"<br\s*/?>|</p>|</tr>|</li>|</h\d>|</div>", "\n", text or "", flags=re.I)
    t = re.sub(r"</td>\s*", " | ", t, flags=re.I)
    t = re.sub(r"<[^>]+>", " ", t)
    t = html.unescape(t).replace("\xa0", " ")
    t = re.sub(r"[ \t]+", " ", t)
    return re.sub(r"(?:\s*\|\s*)+\n", "\n", t)


def _phase(line: str) -> str:
    end, start = bool(END_RE.search(line)), bool(START_RE.search(line))
    return "end" if end and not start else "start" if start and not end else "any"


def _segments(text: str, entry_time: pd.Timestamp):
    """(reference time, text) pieces split at ECL comment headers."""
    pos, ref, out = 0, entry_time, []
    for m in COMMENT_RE.finditer(text):
        out.append((ref, text[pos:m.start()]))
        ref = pd.Timestamp(pd.to_datetime(m.group(1), format="%m/%d/%Y %H:%M:%S")).tz_localize(CENTRAL)
        pos = m.end()
    out.append((ref, text[pos:]))
    return out


def _resolve(hh: str, mi: str, ampm: str | None, ref: pd.Timestamp, lead_min: int,
             back_h: float = 20.0) -> pd.Timestamp | None:
    """The clock time `hh:mi` nearest `ref` (reference day or the day before), at most `lead_min`
    after it and `back_h` before it."""
    h, m = int(hh), int(mi)
    if h > 23 or m > 59:
        return None
    if ampm:
        hours = [(h % 12) + (12 if ampm.lower().startswith("p") else 0)]
    elif h >= 13 or h == 0:
        hours = [h]
    else:
        hours = [h % 12, h % 12 + 12]
    day = ref.normalize()
    cands = [day + pd.Timedelta(days=d, hours=x, minutes=m) for d in (0, -1) for x in hours]
    ok = [c for c in cands if ref - pd.Timedelta(hours=back_h) <= c <= ref + pd.Timedelta(minutes=lead_min)]
    return min(ok, key=lambda c: abs(c - ref)) if ok else None


def _month_day(md: re.Match, year: int) -> pd.Timestamp | None:
    """23:59 on the day a "June 15" match names, or None if that day does not exist ("July 45")."""
    month = MONTHS.index(md.group(1)[:3].lower()) + 1
    try:
        return pd.Timestamp(year=year, month=month, day=int(md.group(2)), hour=23, minute=59, tz=CENTRAL)
    except ValueError:
        return None


def _is_mention(line: str) -> bool:
    for m in FILL_RE.finditer(line):
        i, j = m.start(), m.end()
        if not FRIDGE_RE.search(line[max(0, i - 50):j + 60]):
            continue
        after = line[j:j + 35]
        if re.match(r"\s*(?:out|in)\b", after, re.I) or OTHER_RE.search(after):
            continue
        if NEG_RE.search(line[max(0, i - 25):i]) or PLAN_RE.search(line):
            continue
        past = re.search(r"ed$|^topped", m.group(), re.I)
        if IF_RE.search(line) and not past:
            continue
        return True
    return False


def extract_mentions(entries: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, e in entries.iterrows():
        lead_min = ELOG_LEAD_MIN if e.log == "ELOG" else ECL_LEAD_MIN
        text = f"{e.get('subject') or ''}\n{plain(e.text)}"
        text = re.sub(r"\b([ap])\.\s?m\.", r"\1m", text, flags=re.I)   # keep "5:05 a.m. Text" together
        for ref, seg in _segments(text, e.date):
            for line in re.split(r"\n+|(?<=[.!?])\s+(?=[A-Z0-9\[])", seg):
                line = line.strip()
                if not line or not _is_mention(line):
                    continue
                times = []
                for mo, dd, yy, h, mi, ap in DATE_TIME_RE.findall(line):   # explicit "06/18/2024 08:30"
                    day = pd.Timestamp(year=int(yy or ref.year), month=int(mo), day=int(dd), tz=CENTRAL)
                    t = _resolve(h, mi, ap, day + pd.Timedelta(hours=23, minutes=59), 0, back_h=24)
                    if t is not None:
                        times.append(t)
                rest = DATE_TIME_RE.sub(" ", line)
                line_ref, line_lead = ref, lead_min
                md = MONTH_RE.search(rest)
                day_ref = _month_day(md, ref.year) if md else None
                if day_ref is not None:   # "June 15, 19:50": the times on this line are on that day
                    line_ref, line_lead = day_ref, 0
                times += [t for t in (_resolve(h, mi, ap, line_ref, line_lead, 24 if day_ref is not None else 20.0)
                                      for h, mi, ap in TIME_RE.findall(rest)) if t is not None]
                rows.append(dict(entry=f"{e.log} #{e.id}", log=e.log, id=e.id, entry_time=e.date,
                                 ref_time=ref, stated_start=min(times) if times else pd.NaT,
                                 stated_end=max(times) if times else pd.NaT, phase=_phase(line),
                                 text=line[:240]))
    df = pd.DataFrame(rows, columns=MENTION_COLUMNS)
    return df.drop_duplicates(["entry", "text"]).reset_index(drop=True)


def match_mentions(mentions: pd.DataFrame, events: pd.DataFrame, tol_min: int = 20,
                   start_lead_min: int = 60, lookback_h: float = 8.0) -> pd.DataFrame:
    """Add match_kind, matched_id, nearest_id, nearest_offset_min. `events`: fill_id, start, end.

    A stated time matches when it falls in the event, within `tol_min`; a line about the start of a
    fill ("started", "separator to 20 slm") may also come up to `start_lead_min` before the valve
    opens (preparation). For unmatched lines the nearest-event offset (minutes, + = the event is
    later) is measured to the event's start for a start line, to its end for an end line, and to
    the nearer edge otherwise."""
    tol, lead = pd.Timedelta(minutes=tol_min), pd.Timedelta(minutes=start_lead_min)
    out = mentions.copy()
    kinds, ids, near_ids, offs = [], [], [], []
    for _, m in mentions.iterrows():
        kind, mid, nid, off = "none", "", "", np.nan
        if pd.notna(m.stated_start) and len(events):
            a, b = m.stated_start, m.stated_end
            phase = m.get("phase", "any")
            lo = events.start - (lead if phase == "start" else pd.Timedelta(0)) - tol
            hi = events.end + tol
            hit = events[(lo <= b) & (hi >= a)]
            if len(hit):
                kind, mid = "stated_time", ";".join(hit.fill_id)
            else:
                ref = events.end if phase == "end" else events.start
                gap = (ref - (b if phase != "end" else a)).dt.total_seconds() / 60
                if phase == "any":   # distance to the nearer edge of the event
                    gap = gap.where(gap > 0, -((a - events.end).dt.total_seconds() / 60).clip(lower=0))
                k = int(np.argmin(np.abs(gap.to_numpy())))
                nid, off = events.fill_id.iloc[k], round(float(gap.iloc[k]))
        elif len(events):
            r = m.ref_time
            hit = events[(events.end <= r + tol) & (events.end >= r - pd.Timedelta(hours=lookback_h))]
            if len(hit):
                kind, mid = "reference_time", hit.fill_id.iloc[-1]
            else:
                k = int(np.argmin(np.abs((events.end - r).dt.total_seconds().to_numpy())))
                nid, off = events.fill_id.iloc[k], round((events.end.iloc[k] - r).total_seconds() / 60)
        kinds.append(kind); ids.append(mid); near_ids.append(nid); offs.append(off)
    out["match_kind"], out["matched_id"] = kinds, ids
    out["nearest_id"], out["nearest_offset_min"] = near_ids, offs
    return out
