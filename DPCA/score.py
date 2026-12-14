"""L08 labelled events and detector scoring (detection, time to detect, false alarms)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from DPCA.core import MINUTE, DPCAModel, fit_model, prepare, reconstruct
from DPCA.select import held_out
from fridge_twin.dataset.saturation import SATURATION, flag_column
from fridge_twin.labels.detect import Params
from fridge_twin.labels.wet import hx_bot_threshold

CROSSING_WINDOW_MIN = 10  # a reconstructed crossing this close (minutes) to a true one is a match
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


def alarm_window(alarm: pd.Series, start: pd.Timestamp, end: pd.Timestamp, grace_min: int = 10) -> pd.DatetimeIndex:
    """Alarm minutes inside the detection window [start, end + grace]; the one place that rule lives."""
    on = alarm.index[alarm.to_numpy()]
    return on[(on >= start) & (on <= end + pd.Timedelta(minutes=grace_min))]


def score_detector(df: pd.DataFrame, alarm: pd.Series, statistic_index: pd.Index, ev: pd.DataFrame,
                   normal: pd.Series, grace_min: int = 10) -> tuple[pd.DataFrame, dict]:
    """Per-event scorable / detected / time_to_detect_min and the summary dict.
    An event with no statistic minute is not scorable: detected and time_to_detect_min are NaN.
    Detected = an alarm minute in [start, end + grace], time to detect = first such minute - start. Two flags
    qualify that: alarm_active_at_start (the alarm run began before the event: already on at the first scorable
    minute and the minute before) and detected_in_grace (the first alarm minute is after the event end).
    Also per event: mode (most common lbl__mode) and episode_frac (share of minutes inside an episode)."""
    alarm = alarm.reindex(statistic_index, fill_value=False).astype(bool)
    scorable, detected, ttd, active, in_grace, modes, ep_frac = [], [], [], [], [], [], []
    for r in ev.itertuples():
        inside = (df.index >= r.start) & (df.index <= r.end)
        mode = df.loc[inside, "lbl__mode"].dropna()
        modes.append(mode.mode().iloc[0] if len(mode) else None)
        ep_frac.append(float(df.loc[inside, "lbl__episode_id"].notna().mean()) if inside.any() else np.nan)
        stat_in = statistic_index[(statistic_index >= r.start) & (statistic_index <= r.end)]
        scorable.append(len(stat_in) > 0)
        if not len(stat_in):
            detected.append(np.nan)
            ttd.append(np.nan)
            active.append(False)
            in_grace.append(False)
            continue
        hit = alarm_window(alarm, r.start, r.end, grace_min)
        detected.append(len(hit) > 0)
        ttd.append((hit[0] - r.start) / MINUTE if len(hit) else np.nan)
        active.append(bool(alarm.get(stat_in[0], False) and alarm.get(stat_in[0] - MINUTE, False)))
        in_grace.append(bool(len(hit) and hit[0] > r.end))
    res = ev.copy()
    res["scorable"] = scorable
    res["detected"] = pd.Series(detected, index=res.index, dtype=object)
    res["time_to_detect_min"] = pd.Series(ttd, index=res.index, dtype=float)
    res["alarm_active_at_start"] = active
    res["detected_in_grace"] = in_grace
    res["mode"] = modes
    res["episode_frac"] = ep_frac

    ok = normal.reindex(statistic_index, fill_value=False).astype(bool)
    n_norm, n_fa = int(ok.sum()), int((ok & alarm).sum())
    per_kind = {}
    for k in KINDS:
        sub = res[res.kind == k]
        per_kind[k] = {"n": int(len(sub)), "scorable": int(sub.scorable.sum()),
                       "detected": int((sub.detected == True).sum()),  # noqa: E712
                       "alarm_active_at_start": int(sub.alarm_active_at_start.sum()),
                       "detected_in_grace": int(sub.detected_in_grace.sum())}
    mode = df["lbl__mode"].reindex(statistic_index)
    quench = df["lbl__excluded_reason"].reindex(statistic_index).eq("quench")
    sanity, sanity_counts = {}, {}
    for name, m in (("production", mode.eq("production")), ("pump_off", mode.eq("pump_off")), ("quench", quench)):
        n, n_al = int(m.sum()), int(alarm[m.to_numpy()].sum())
        sanity[name] = float(n_al / n) if n else None
        sanity_counts[name] = {"n_alarm": n_al, "n_scorable": n}
    return res, {"false_alarm_rate": float(n_fa / n_norm) if n_norm else None,
                 "n_normal_scorable": n_norm, "n_false_alarm": n_fa,
                 "per_kind": per_kind, "sanity": sanity, "sanity_counts": sanity_counts}


# ---- twin basis: reconstruction quality of the obs__ channels -------------------------------------------

KEY_CHANNELS = ("obs__nose_lhe_pct", "obs__fridge_100_torr", "obs__fridge_1000_torr")
_LEVEL_SENSORS = ("obs__heat_ex_bottom_ohm", "obs__heat_ex_top_ohm", "obs__ann_plate_top_ohm")
_EPS_RANK = 1e-10


def wet(df: pd.DataFrame) -> pd.DataFrame:
    """Bool wet state per level resistor present in df (needs `der__fridge_t_k` for Heat-Ex Bottom)."""
    p = Params()
    out = pd.DataFrame(index=df.index)
    if "obs__heat_ex_bottom_ohm" in df:
        out["obs__heat_ex_bottom_ohm"] = df["obs__heat_ex_bottom_ohm"] >= hx_bot_threshold(df["der__fridge_t_k"], p.wet_ohm)
    if "obs__heat_ex_top_ohm" in df:
        out["obs__heat_ex_top_ohm"] = df["obs__heat_ex_top_ohm"] >= p.wet_ohm
    if "obs__ann_plate_top_ohm" in df:
        out["obs__ann_plate_top_ohm"] = df["obs__ann_plate_top_ohm"] >= p.nose_fault_ap_ohm
    return out


def _crossings(s: pd.Series) -> pd.DataFrame:
    """Changes of a bool series between consecutive 1-minute rows (a gap is not a crossing)."""
    v = s.to_numpy(bool)
    idx = s.index
    hit = np.zeros(len(s), bool)
    if len(s) > 1:
        hit[1:] = (v[1:] != v[:-1]) & np.asarray((idx[1:] - idx[:-1]) == MINUTE)
    return pd.DataFrame({"t": idx[hit], "direction": np.where(v[hit], "wet", "dry")})


def crossing_errors(true_wet: pd.Series, rec_wet: pd.Series, window_min: int = CROSSING_WINDOW_MIN) -> pd.DataFrame:
    """Per true crossing (t, direction): error_min = nearest same-direction reconstructed crossing within
    +-window_min minus the true one (signed, minutes); NaN when there is none (missed)."""
    tc, rc = _crossings(true_wet), _crossings(rec_wet)
    errs = []
    for r in tc.itertuples():
        d = (rc.t[rc.direction == r.direction] - r.t) / MINUTE
        d = d[d.abs() <= window_min]
        errs.append(float(d.iloc[d.abs().argmin()]) if len(d) else np.nan)
    return pd.DataFrame({"t": tc.t, "direction": tc.direction, "error_min": np.asarray(errs, float)})


def clip_saturated(rec: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Clip reconstructed channels to their sensor limits; bool flags (saturation.flag_column) where the
    reconstruction reached a limit, before clipping."""
    out = rec.copy()
    flags = pd.DataFrame(index=rec.index)
    for col, limits in SATURATION.items():
        if col not in rec:
            continue
        for side, limit in limits:
            flags[flag_column(col, side)] = (rec[col] >= limit) if side == "high" else (rec[col] <= limit)
            out[col] = out[col].clip(upper=limit) if side == "high" else out[col].clip(lower=limit)
    return out, flags


def _rec_rows(m: DPCAModel, df: pd.DataFrame, X: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(reconstruction, truth) on the rows of the lagged matrix X."""
    rec = clip_saturated(reconstruct(m, X))[0]  # the twin outputs the clipped reconstruction
    return rec, df.loc[rec.index, m.cols]


def _sensor_errors(df: pd.DataFrame, rec: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Crossing errors per level sensor in the reconstruction; truth wet from df, bath T always the true one."""
    sensors = [c for c in _LEVEL_SENSORS if c in rec]
    if not sensors:
        return {}
    t = df.loc[rec.index, sensors + (["der__fridge_t_k"] if "der__fridge_t_k" in df else [])]
    r = rec[sensors].assign(der__fridge_t_k=t["der__fridge_t_k"]) if "der__fridge_t_k" in t else rec[sensors]
    tw, rw = wet(t), wet(r)
    return {c: crossing_errors(tw[c], rw[c]) for c in sensors}


def _crossing_stats(e: pd.DataFrame) -> dict:
    ok = e.error_min.dropna().abs()
    return {"n_crossings": len(e), "n_missed": int(e.error_min.isna().sum()),
            "median_abs_error_min": float(ok.median()) if len(ok) else np.nan,
            # misses count as infinitely wrong, so a sensor that is mostly missed cannot pass
            "gating_median_min": float(e.error_min.abs().fillna(np.inf).median()) if len(e) else 0.0}


def twin_metrics(m: DPCAModel, df: pd.DataFrame, segments: pd.Series) -> pd.DataFrame:
    """Per channel (raw units): rmse of the reconstruction, rmse_persistence (true value one minute earlier
    as the guess, where that minute exists); per crossing sensor n_crossings, median_abs_error_min, n_missed."""
    rec, truth = _rec_rows(m, df, prepare(m, df, segments))
    prev = df[m.cols].reindex(rec.index - MINUTE)
    prev.index = rec.index
    ok = prev.notna().all(axis=1).to_numpy()  # one row set for both RMSEs
    rmse = np.sqrt(((rec[ok] - truth[ok]) ** 2).mean())
    pers = np.sqrt(((prev[ok] - truth[ok]) ** 2).mean())
    errs = _sensor_errors(df, rec)
    rows = {}
    for c in m.cols:
        s = _crossing_stats(errs[c]) if c in errs else {"n_crossings": 0, "n_missed": 0, "median_abs_error_min": np.nan}
        rows[c] = {"rmse": rmse[c], "rmse_persistence": pers[c], "n_crossings": s["n_crossings"],
                   "median_abs_error_min": s["median_abs_error_min"], "n_missed": s["n_missed"]}
    return pd.DataFrame.from_dict(rows, orient="index")


def choose_twin_k(df: pd.DataFrame, cols: list[str], L: int, segments: pd.Series, mask: pd.Series,
                  k_max: int = 40, rmse_z_max: float = 0.1, crossing_max_min: float = 1.0
                  ) -> tuple[int, bool, pd.DataFrame]:
    """Smallest k whose held-out (L06<->L07) reconstruction has every KEY_CHANNELS RMSE <= rmse_z_max (z
    units, i.e. after the model's scaler) and every crossing sensor's median |error| <= crossing_max_min
    minutes (missed crossings count as infinite), pooled over both folds. Sweeps k = 1..min(k_max, p,
    numerical rank). Returns (k, met, sweep table); when never met, the largest k tried and met=False."""
    missing = [c for c in KEY_CHANNELS if c not in cols]
    if missing:
        raise ValueError(f"key channels not in cols: {missing}")
    mask = mask.reindex(df.index, fill_value=False).astype(bool)
    folds = []
    for fit_load, val_load in (("L06", "L07"), ("L07", "L06")):
        model = fit_model(df, cols, L, 1, segments, mask & (df["ctx__load"] == fit_load))
        rank = int((model.eigvals > _EPS_RANK * model.eigvals[0]).sum())
        folds.append((model, held_out(model, df, segments, mask, val_load), rank))
    p = len(cols) * (L + 1)
    k_top = max(1, min(k_max, p, *(r for _, _, r in folds)))
    rows = []
    for k in range(1, k_top + 1):
        dz, errs = [], {}
        for model, X, _ in folds:
            mk = replace(model, k=k)
            rec, truth = _rec_rows(mk, df, X)
            dz.append((mk.scaler.transform(rec) - mk.scaler.transform(truth))[list(KEY_CHANNELS)])
            for c, e in _sensor_errors(df, rec).items():
                errs.setdefault(c, []).append(e)
        z = pd.concat(dz)
        row = {"k": k}
        for c in KEY_CHANNELS:
            row[f"rmse_z_{c}"] = float(np.sqrt((z[c] ** 2).mean()))
        ok = all(row[f"rmse_z_{c}"] <= rmse_z_max for c in KEY_CHANNELS)
        for c, es in errs.items():
            s = _crossing_stats(pd.concat(es))
            row[f"median_abs_error_min_{c}"] = s["median_abs_error_min"]
            row[f"n_missed_{c}"] = s["n_missed"]
            row[f"gating_median_min_{c}"] = s["gating_median_min"]  # misses = inf; this is what gates
            ok = ok and s["gating_median_min"] <= crossing_max_min
        row["met"] = bool(ok)
        rows.append(row)
    table = pd.DataFrame(rows)
    hit = table.index[table.met]
    return (int(table.k[hit[0]]), True, table) if len(hit) else (int(table.k.iloc[-1]), False, table)
