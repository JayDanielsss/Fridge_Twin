"""Evaluation of the black-box twin on held-out L06 + L07 episodes (#7).

Two protocols, both open-loop through `FillEnv` with the operator's recorded actions (`ReplayPolicy`) and context:
(a) whole episodes from minute 0, as an agent runs them; (b) horizon rollouts of up to 3 h, started cold every
60 min and 10 min before each fill opens. The horizon error is the error at exactly minute h. Every error is
reported beside persistence (each channel held at its value at the rollout's start). Rollouts continue past a
fail state: this is replay accuracy, and the minute a fail state would have ended the episode is traced.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..env.config import EnvConfig
from ..env.core import FillEnv
from ..env.episodes import OBS_CHANNELS, Episode
from ..env.replay import ReplayPolicy
from .data import MINUTE_TYPES, PREDICTED, episode_arrays

HORIZONS = (5, 30, 60, 180)
FILL_TYPES = ("top_up", "cold_fill")


def cut_episode(ep: Episode, start: int, length: int = 180) -> Episode:
    """The episode from minute `start`, at most `length` minutes after it: a fresh, cold start."""
    return Episode(ep.episode_id, ep.frame.iloc[start:start + length + 1], top_cup=ep.top_cup, load=ep.load)


def rollout_trace(episode: Episode, backend, cfg: EnvConfig) -> pd.DataFrame:
    """Twin vs recorded for every minute of the episode (row 0 = reset). Columns: each observation channel (twin),
    `rec__<channel>`, `minute_type`, `fill_id`, `lhe_drawn_l`, `operator_draw_l`, `fail_states`, `t`."""
    env = FillEnv(backend, config=cfg)
    env.reset(options={"episode": episode})
    policy = ReplayPolicy(episode)
    rows = [dict(env.obs) | {"lhe_drawn_l": 0.0, "fail_states": ""}]
    while env.t < len(episode) - 1:
        _, _, _, _, info = env.step(policy(env.t + 1))
        rows.append(dict(env.obs) | {"lhe_drawn_l": info["lhe_drawn"],
                                     "fail_states": ";".join(info["fault_labels"]["fail_states"])})
    f = episode.frame
    tr = pd.DataFrame(rows, index=f.index)
    tr = tr[[*OBS_CHANNELS, "lhe_drawn_l", "fail_states"]]
    for c in OBS_CHANNELS:
        tr[f"rec__{c}"] = f[c].to_numpy(float)
    tr["minute_type"] = episode_arrays(episode, None).minute_type
    tr["fill_id"] = f["lbl__fill_id"].to_numpy(object) if "lbl__fill_id" in f else None
    tr["operator_draw_l"] = episode.operator_draw_per_minute()[0]
    tr["t"] = np.arange(len(tr))
    return tr


def horizon_starts(ep_len: int, fill_starts: list[int], every: int = 60, before_fill: int = 10,
                   min_len: int = 6, fill_types: list[str] | None = None) -> list[tuple[int, str]]:
    """(start, kind) of the horizon rollouts: every `every` minutes ("grid") and `before_fill` minutes before each
    fill ("before_fill:<fill type>"); a start needs at least `min_len` minutes after it."""
    types = fill_types or ["fill"] * len(fill_starts)
    out = [(s, "grid") for s in range(0, ep_len, every)]
    out += [(max(0, s - before_fill), f"before_fill:{t}") for s, t in zip(fill_starts, types)]
    return sorted({(s, k) for s, k in out if ep_len - s - 1 >= min_len})


def horizon_errors(traces: list[tuple[str, str, int, pd.DataFrame]]) -> pd.DataFrame:
    """One row per rollout, predicted channel and minute h >= 1: twin and persistence errors at minute h."""
    parts = []
    for eid, kind, start, tr in traces:
        h = tr["t"].to_numpy()[1:]
        for c in PREDICTED:
            rec = tr[f"rec__{c}"].to_numpy(float)
            parts.append(pd.DataFrame({"episode": eid, "kind": kind, "start": start, "channel": c, "h": h,
                                       "twin_err": tr[c].to_numpy(float)[1:] - rec[1:],
                                       "persistence_err": rec[0] - rec[1:],
                                       "minute_type": tr["minute_type"].to_numpy(object)[1:]}))
    if not parts:
        return pd.DataFrame(columns=["episode", "kind", "start", "channel", "h", "twin_err", "persistence_err",
                                     "minute_type"])
    return pd.concat(parts, ignore_index=True)


def _err_row(tw: np.ndarray, pe: np.ndarray) -> dict:
    ok = np.isfinite(tw) & np.isfinite(pe)
    tw, pe = tw[ok], pe[ok]
    return {"rmse": float(np.sqrt(np.mean(tw ** 2))) if len(tw) else np.nan,
            "mae": float(np.mean(np.abs(tw))) if len(tw) else np.nan,
            "persistence_rmse": float(np.sqrt(np.mean(pe ** 2))) if len(pe) else np.nan,
            "persistence_mae": float(np.mean(np.abs(pe))) if len(pe) else np.nan, "n": int(ok.sum())}


def metrics_table(whole: dict[str, pd.DataFrame], horizon: pd.DataFrame, family: str) -> pd.DataFrame:
    """Per episode, channel, horizon (5/30/60/180 or "episode") and minute type ("all" or one of MINUTE_TYPES):
    twin and persistence RMSE / MAE. A fill type at a horizon is every rollout started before a fill of that type
    (a fill lasts ~15-20 min, so minute h is often past it); the other types are the minute's type at h on the grid
    starts. Rows with no scored minute are left out."""
    rows = []
    for eid, tr in whole.items():
        mt = tr["minute_type"].to_numpy(object)[1:]
        for c in PREDICTED:
            rec = tr[f"rec__{c}"].to_numpy(float)
            tw, pe = tr[c].to_numpy(float)[1:] - rec[1:], rec[0] - rec[1:]
            for t in ("all", *MINUTE_TYPES):
                m = np.ones(len(mt), bool) if t == "all" else mt == t
                rows.append({"family": family, "episode": eid, "channel": c, "horizon": "episode",
                             "minute_type": t, **_err_row(tw[m], pe[m])})
    if len(horizon):
        hz = horizon[horizon["h"].isin(HORIZONS)]
        for (eid, c, h), g in hz.groupby(["episode", "channel", "h"]):
            grid = g[g["kind"] == "grid"]
            for t in ("all", *MINUTE_TYPES):
                if t in FILL_TYPES:
                    s = g[g["kind"] == f"before_fill:{t}"]
                else:
                    s = grid if t == "all" else grid[grid["minute_type"] == t]
                rows.append({"family": family, "episode": eid, "channel": c, "horizon": str(h), "minute_type": t,
                             **_err_row(s["twin_err"].to_numpy(float), s["persistence_err"].to_numpy(float))})
    m = pd.DataFrame(rows)
    return m[m["n"] > 0].reset_index(drop=True) if len(m) else m


def mae_curve(horizon: pd.DataFrame, channel: str) -> pd.DataFrame:
    """Twin and persistence MAE against h, pooled over every horizon rollout."""
    g = horizon[horizon["channel"] == channel].dropna(subset=["twin_err", "persistence_err"])
    return g.groupby("h").agg(twin_mae=("twin_err", lambda v: np.abs(v).mean()),
                              persistence_mae=("persistence_err", lambda v: np.abs(v).mean()))


SUSTAIN_MIN = 15   # the twin must stay worse this many consecutive minutes to lose the horizon


def trustworthy_horizon(horizon: pd.DataFrame, channel: str, sustain: int = SUSTAIN_MIN) -> int | None:
    """On the grid starts only: the last minute h before the twin's MAE exceeds persistence's for `sustain`
    consecutive minutes (or to the end of the curve). 0: worse from the first minute; None: never lost."""
    c = mae_curve(horizon[horizon["kind"] == "grid"], channel)
    worse = (c["twin_mae"] > c["persistence_mae"] + 1e-12).to_numpy()
    hs = c.index.to_numpy()
    for i in range(len(worse)):
        if worse[i:i + sustain].all():
            return int(hs[i]) - 1
    return None


def lhe_per_fill(whole: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Each fill's LHe drawn: the twin's total over its minutes against the operator's estimate (NaN if none)."""
    rows = []
    for eid, tr in whole.items():
        fid = tr["fill_id"]
        for f in pd.unique(fid.dropna()):
            m = (fid == f).to_numpy(bool)
            op = tr.loc[m, "operator_draw_l"].sum()
            rows.append({"episode": eid, "fill_id": f, "fill_type": tr.loc[m, "minute_type"].iat[0],
                         "minutes": int(m.sum()), "twin_l": float(tr.loc[m, "lhe_drawn_l"].sum()),
                         "operator_l": float(op) if op > 0 else np.nan})
    return pd.DataFrame(rows, columns=["episode", "fill_id", "fill_type", "minutes", "twin_l", "operator_l"])


# --------------------------------------------------------------------------- one family, every fold


def one_step_errors(model, scaler, medians, arrays) -> pd.DataFrame:
    """Teacher-forced one-step error (physical units) per channel over a held-out episode."""
    import torch

    from .backend import clip_bounds_z
    from .models import rollout
    from .train import prepare
    p = prepare(arrays, scaler, medians)
    lo, hi = clip_bounds_z(scaler)
    z0 = torch.as_tensor(np.nan_to_num(p.z[0]), dtype=torch.float32)[None]
    x0 = torch.as_tensor(p.x[0], dtype=torch.float32)[None]
    x = torch.as_tensor(p.x[1:], dtype=torch.float32)[None]
    zt = torch.as_tensor(p.z[1:], dtype=torch.float32)[None]
    with torch.no_grad():
        z, _ = rollout(model, z0, x0, x, z_teacher=zt, lo_z=lo, hi_z=hi)
    z = z[0].numpy()
    rows = []
    for j, c in enumerate(PREDICTED):
        pred = scaler.from_z(c, z[:, j])
        rec = arrays.obs[1:, j]
        prev = arrays.obs[:-1, j]
        rows.append({"channel": c, **_err_row(pred - rec, prev - rec)})
    return pd.DataFrame(rows)


def evaluate_family(dataset_dir: Path, out_dir: Path, family: str, env_cfg: EnvConfig | None = None,
                    verbose: bool = False) -> pd.DataFrame:
    """Roll out every held-out episode of every fold model of `family`; write rollouts, horizon errors,
    `metrics.csv`, `lhe_fill.csv` and `horizons.csv` (rows of other families kept)."""
    import torch  # noqa: F401  (the backend needs it)

    from .backend import BlackBoxBackend, load_checkpoint
    from .data import load_train
    env_cfg = env_cfg or EnvConfig()
    out_dir = Path(out_dir)
    eps = load_train(dataset_dir)
    whole, traces, one_step = {}, [], []
    roll_dir = out_dir / "rollouts" / family
    roll_dir.mkdir(parents=True, exist_ok=True)
    fold_dirs = sorted((out_dir / family).glob("fold_*/model.pt"))
    if not fold_dirs:
        raise FileNotFoundError(f"no fold models in {out_dir / family}: run train first")
    for path in fold_dirs:
        model, cfg, scaler, med, meta = load_checkpoint(path)
        for eid in meta["held_out"]:
            ep = eps[eid]
            arr = episode_arrays(ep, None)
            tr = rollout_trace(ep, BlackBoxBackend(path), env_cfg)
            tr.to_parquet(roll_dir / f"{eid}.parquet")
            whole[eid] = tr
            for s, kind in horizon_starts(len(ep), arr.fill_start, fill_types=arr.fill_types):
                traces.append((eid, kind, s, rollout_trace(cut_episode(ep, s, max(HORIZONS)),
                                                           BlackBoxBackend(path), env_cfg)))
            one_step.append(one_step_errors(model, scaler, med, arr).assign(episode=eid))
            if verbose:
                print(f"{family} fold {meta['fold']}: {eid} done")
    hz = horizon_errors(traces)
    hz.to_parquet(out_dir / f"horizon_{family}.parquet")
    m = metrics_table(whole, hz, family)
    os_ = pd.concat(one_step).assign(family=family, horizon="one_step", minute_type="all")
    m = pd.concat([m, os_[m.columns]], ignore_index=True)
    _merge(out_dir / "metrics.csv", m, family)
    _merge(out_dir / "lhe_fill.csv", lhe_per_fill(whole).assign(family=family), family)
    th = pd.DataFrame([{"family": family, "channel": c, "trustworthy_h": trustworthy_horizon(hz, c)}
                       for c in PREDICTED])
    _merge(out_dir / "horizons.csv", th, family)
    return m


def _merge(path: Path, new: pd.DataFrame, family: str) -> None:
    if path.exists():
        old = pd.read_csv(path)
        new = pd.concat([old[old["family"] != family], new], ignore_index=True)
    new.to_csv(path, index=False)
