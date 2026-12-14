"""L08 labelled events and detector scoring (detection, time to detect, false alarms)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from DPCA.core import MINUTE

KINDS = ["stall", "no_response", "boiloff", "overfill", "nose_level_fault"]


def _runs(df: pd.DataFrame, flag: pd.Series) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Maximal stretches of consecutive 1-minute timestamps where flag is True."""
    idx = df.index
    brk = np.r_[True, np.asarray((idx[1:] - idx[:-1]) != MINUTE)] | np.r_[True, flag.to_numpy()[1:] != flag.to_numpy()[:-1]]
    run_no = np.cumsum(brk)
    out = []
    for _, g in pd.Series(idx, index=idx)[flag.to_numpy()].groupby(run_no[flag.to_numpy()]):
        out.append((g.iloc[0], g.iloc[-1]))
    return out


def events(df: pd.DataFrame, overfill_ids: set[str]) -> pd.DataFrame:
    """Event table (event_id, kind, start, end) sorted by start; end is the last minute, inclusive."""
    rows = []
    for kind in ("stall", "no_response"):
        for n, (s, e) in enumerate(_runs(df, df["lbl__non_fill_kind"].eq(kind)), 1):
            rows.append((f"{kind}_{n:02d}", kind, s, e))
    for kind, col, ids in (("boiloff", "lbl__boiloff_id", None), ("overfill", "lbl__fill_id", overfill_ids)):
        sel = df[col].notna() if ids is None else df[col].isin(ids)
        for eid, g in df.index.to_series()[sel].groupby(df.loc[sel, col]):
            rows.append((str(eid), kind, g.min(), g.max()))
    for n, (s, e) in enumerate(_runs(df, df["lbl__nose_level_fault"].eq(True)), 1):
        rows.append((f"nose_level_fault_{n:02d}", "nose_level_fault", s, e))
    ev = pd.DataFrame(rows, columns=["event_id", "kind", "start", "end"])
    return ev.sort_values("start", kind="stable").reset_index(drop=True)


def score_detector(df: pd.DataFrame, alarm: pd.Series, statistic_index: pd.Index, ev: pd.DataFrame,
                   normal: pd.Series, grace_min: int = 10) -> tuple[pd.DataFrame, dict]:
    """Per-event scorable / detected / time_to_detect_min and the summary dict.
    An event with no statistic minute is not scorable: detected and time_to_detect_min are NaN."""
    alarm = alarm.reindex(statistic_index, fill_value=False).astype(bool)
    grace = pd.Timedelta(minutes=grace_min)
    scorable, detected, ttd = [], [], []
    for r in ev.itertuples():
        sc = bool(((statistic_index >= r.start) & (statistic_index <= r.end)).any())
        scorable.append(sc)
        if not sc:
            detected.append(np.nan)
            ttd.append(np.nan)
            continue
        hit = alarm.index[alarm.to_numpy() & (alarm.index >= r.start) & (alarm.index <= r.end + grace)]
        detected.append(len(hit) > 0)
        ttd.append((hit[0] - r.start) / MINUTE if len(hit) else np.nan)
    res = ev.copy()
    res["scorable"] = scorable
    res["detected"] = pd.Series(detected, index=res.index, dtype=object)
    res["time_to_detect_min"] = pd.Series(ttd, index=res.index, dtype=float)

    ok = normal.reindex(statistic_index, fill_value=False).astype(bool)
    n_norm, n_fa = int(ok.sum()), int((ok & alarm).sum())
    per_kind = {}
    for k in KINDS:
        sub = res[res.kind == k]
        per_kind[k] = {"n": int(len(sub)), "scorable": int(sub.scorable.sum()),
                       "detected": int((sub.detected == True).sum())}  # noqa: E712
    mode = df["lbl__mode"].reindex(statistic_index)
    quench = df["lbl__excluded_reason"].reindex(statistic_index).eq("quench")
    sanity = {}
    for name, m in (("production", mode.eq("production")), ("pump_off", mode.eq("pump_off")), ("quench", quench)):
        n = int(m.sum())
        sanity[name] = float(alarm[m.to_numpy()].sum() / n) if n else None
    return res, {"false_alarm_rate": float(n_fa / n_norm) if n_norm else None,
                 "n_normal_scorable": n_norm, "n_false_alarm": n_fa,
                 "per_kind": per_kind, "sanity": sanity}
