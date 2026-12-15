"""Data for the black-box twin (#7): the L08-guarded loader, the channel lists, transforms, per-episode arrays and
the grouped folds.

Only `train.parquet` (L06 + L07) is ever opened here; any L08 or non-train row raises. The per-minute inputs
("exo") are built the same way for training (`episode_arrays`) and for the twin (`exo_row` in backend.py), and a
test checks that they agree.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ..env.episodes import CTX_FEATURES, OBS_CHANNELS, PUMP_STATES, VALVE_CHANNELS, Episode

# Recorded minute, as in the grey-box twin (greybox.backend.REPLAYED_CHANNELS): context nothing in the fridge changes.
REPLAYED = ("obs__magnet_return_slm", "obs__magret_bypass_return_slm", "obs__ivc_torr")
PREDICTED = tuple(c for c in OBS_CHANNELS if c not in REPLAYED and c not in VALVE_CHANNELS.values())
VALVES = ("rv", "bv", "gvb")
EXO_FEATURES = (*(f"{v}_mean" for v in VALVES), *(f"{v}_end" for v in VALVES), "separator_slm",
                *CTX_FEATURES, *REPLAYED)
# ADR-0003's multi-decade channels that are kept (Roots dropped).
LOG10 = ("obs__fridge_1000_torr", "obs__fridge_100_torr", "obs__ivc_torr")
# Sensor limits the dataset marks as saturated; outputs are clipped to them.
# Fridge/1000 at its gauge's 1000 Torr full scale (an open-loop log channel otherwise runs away; #7 review).
CLIP = {"obs__nose_lhe_pct": (0.0, 100.0), "obs__fridge_100_torr": (-math.inf, 125.234),
        "obs__fridge_1000_torr": (-math.inf, 1000.0),
        "obs__separator_return_torr": (-math.inf, 824.9)}
SAT_COLUMNS = {"obs__nose_lhe_pct": ("lbl__sat_nose_lhe_pct_low", "lbl__sat_nose_lhe_pct_high"),
               "obs__fridge_100_torr": (None, "lbl__sat_fridge_100_torr_high"),
               "obs__separator_return_torr": (None, "lbl__sat_separator_return_torr_high")}
MINUTE_TYPES = ("top_up", "cold_fill", "boiloff", "hold")
Z_LIMIT = 10.0     # every standardised output and input is kept within ±10 training standard deviations


def load_train(dataset_dir: Path) -> dict[str, Episode]:
    """The L06 + L07 episodes of `train.parquet`, by id. Never opens `test.parquet`; L08 rows raise."""
    d = pd.read_parquet(Path(dataset_dir) / "train.parquet")
    if "ctx__load" in d and (d["ctx__load"] == "L08").any():
        raise ValueError("train.parquet holds L08 rows: L08 is the untouched test load (ADR-0002)")
    if "lbl__split" in d and (d["lbl__split"].dropna() != "train").any():
        raise ValueError("train.parquet holds rows whose lbl__split is not 'train'")
    d = d[d["lbl__episode_id"].notna()].sort_index()
    out = {}
    for eid, f in d.groupby("lbl__episode_id", sort=True):
        top = f["ctx__top_cup"].dropna() if "ctx__top_cup" in f else pd.Series([], dtype=object)
        load = f["ctx__load"].dropna() if "ctx__load" in f else pd.Series([], dtype=object)
        out[str(eid)] = Episode(str(eid), f, top_cup=str(top.iloc[0]) if len(top) else None,
                                load=str(load.iloc[0]) if len(load) else None)
    return out


@dataclass
class Scaler:
    """Per-channel standardisation, after log10 for the `LOG10` channels (values <= 0 become NaN)."""
    mean: dict[str, float]
    std: dict[str, float]

    @staticmethod
    def _t(name: str, x) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        if name in LOG10:
            with np.errstate(divide="ignore", invalid="ignore"):
                return np.where(x > 0, np.log10(np.where(x > 0, x, 1.0)), np.nan)
        return x

    @classmethod
    def fit(cls, frames: list[pd.DataFrame], columns: list[str]) -> "Scaler":
        mean, std = {}, {}
        for c in columns:
            v = np.concatenate([cls._t(c, f[c].to_numpy(dtype=float)) for f in frames])
            v = v[np.isfinite(v)]
            m = float(v.mean()) if len(v) else 0.0
            s = float(v.std()) if len(v) else 1.0
            mean[c], std[c] = m, (s if s >= 1e-6 else 1.0)   # a constant input (pump state) keeps unit scale
        return cls(mean, std)

    def to_z(self, name: str, x) -> np.ndarray:
        return (self._t(name, x) - self.mean[name]) / self.std[name]

    def from_z(self, name: str, z) -> np.ndarray:
        x = np.asarray(z, dtype=float) * self.std[name] + self.mean[name]
        return 10.0 ** x if name in LOG10 else x

    def to_dict(self) -> dict:
        return {"mean": dict(self.mean), "std": dict(self.std)}

    @classmethod
    def from_dict(cls, d: dict) -> "Scaler":
        return cls(dict(d["mean"]), dict(d["std"]))

    @classmethod
    def identity(cls, columns) -> "Scaler":
        return cls({c: 0.0 for c in columns}, {c: 1.0 for c in columns})


@dataclass
class ValveTrack:
    """Valve positions per minute as the environment moves them (rv, bv, gvb): time means and end positions."""
    mean: np.ndarray   # [T, 3]
    end: np.ndarray    # [T, 3]


@dataclass
class EpisodeArrays:
    episode_id: str
    obs: np.ndarray          # [T, 14] physical, PREDICTED order
    exo: np.ndarray          # [T, 18] physical, EXO_FEATURES order (NaNs not yet filled)
    sat_low: np.ndarray      # [T, 14] bool
    sat_high: np.ndarray     # [T, 14] bool
    draw: np.ndarray         # [T] operator LHe draw per minute (litres)
    draw_mask: np.ndarray    # [T] False on minutes of fills with no operator estimate
    minute_type: np.ndarray  # [T] one of MINUTE_TYPES
    fill_start: list[int] = field(default_factory=list)
    fill_types: list[str] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.obs)


def context_columns(frame: pd.DataFrame) -> np.ndarray:
    """`Episode.context_at` for every minute at once (no bookkeeping correction), CTX_FEATURES order."""
    n = len(frame)

    def col(c):
        return pd.to_numeric(frame[c], errors="coerce").to_numpy(float) if c in frame else np.full(n, np.nan)

    out = {"magnet_lhe_l_bookkept": col("ctx__magnet_lhe_l"), "magnet_return_torr": col("ctx__magnet_return_torr"),
           "magret_pct": col("ctx__magret_pct")}
    pump = frame["ctx__pump_state"] if "ctx__pump_state" in frame else pd.Series([None] * n)
    is_str = pump.map(lambda v: isinstance(v, str)).to_numpy(bool)
    for s in PUMP_STATES:
        out[f"pump_{s}"] = np.where(is_str, (pump == s).to_numpy(float), np.nan)
    out["gate_valve_open"] = col("ctx__gate_valve_open")
    out["magnet_fill"] = col("ctx__magnet_fill")
    return np.column_stack([out[k] for k in CTX_FEATURES])


def separator_track(frame: pd.DataFrame) -> np.ndarray:
    """Separator set point per minute as `ReplayPolicy` commands it: forward-filled, snapped to the allowed set
    points, the first set point (0 slm) before any reading."""
    from ..env.config import SEPARATOR_SETPOINTS_SLM
    if "act__sep_setpoint_slm" not in frame:
        return np.full(len(frame), SEPARATOR_SETPOINTS_SLM[0])
    v = pd.to_numeric(frame["act__sep_setpoint_slm"], errors="coerce").ffill().to_numpy(float)
    sp = np.asarray(SEPARATOR_SETPOINTS_SLM, float)
    out = sp[np.argmin(np.abs(np.nan_to_num(v, nan=sp[0])[:, None] - sp[None, :]), axis=1)]
    return out


def episode_arrays(ep: Episode, valves: ValveTrack | None) -> EpisodeArrays:
    """Arrays of one episode. Valves: the environment's motion if given (stage 2), else the recorded pots as both
    the minute mean and the end position (stage 1)."""
    f, n = ep.frame, len(ep.frame)
    obs = f[list(PREDICTED)].to_numpy(float)
    if valves is None:
        pots = f[[VALVE_CHANNELS[v] for v in VALVES]].to_numpy(float)
        vmean = vend = pots
    else:
        vmean, vend = valves.mean, valves.end
    replayed = np.column_stack([pd.to_numeric(f[c], errors="coerce").to_numpy(float) if c in f else np.full(n, np.nan)
                                for c in REPLAYED])
    exo = np.column_stack([vmean, vend, separator_track(f), context_columns(f), replayed])
    sat_low, sat_high = np.zeros((n, len(PREDICTED)), bool), np.zeros((n, len(PREDICTED)), bool)
    for j, c in enumerate(PREDICTED):
        lo, hi = SAT_COLUMNS.get(c, (None, None))
        if lo and lo in f:
            sat_low[:, j] = f[lo].fillna(False).to_numpy(bool)
        if hi and hi in f:
            sat_high[:, j] = f[hi].fillna(False).to_numpy(bool)
    draw, unknown = ep.operator_draw_per_minute()
    fid = f["lbl__fill_id"] if "lbl__fill_id" in f else pd.Series([None] * n, index=f.index)
    draw_mask = ~fid.isin(unknown).to_numpy(bool)
    mtype = np.full(n, "hold", dtype=object)
    if "lbl__mode" in f:
        mtype[(f["lbl__mode"] == "boiloff").to_numpy(bool)] = "boiloff"
    ftype = f["lbl__fill_type"] if "lbl__fill_type" in f else pd.Series([None] * n, index=f.index)
    infill = fid.notna().to_numpy(bool)
    for t in ("top_up", "cold_fill"):
        mtype[infill & (ftype == t).to_numpy(bool)] = t
    starts, types = [], []
    for v in pd.unique(fid.dropna()):
        idx = np.flatnonzero((fid == v).to_numpy(bool))
        starts.append(int(idx[0]))
        types.append(str(ftype.iloc[idx[0]]))
    order = np.argsort(starts)
    return EpisodeArrays(ep.episode_id, obs, exo, sat_low, sat_high, draw, draw_mask, mtype,
                         [starts[i] for i in order], [types[i] for i in order])


def simulate_valves(ep: Episode, cfg) -> ValveTrack:
    """Valve motion as the environment produces it when replaying the operator (`ReplayPolicy` through `FillEnv`,
    interlocks and drive speeds included), so training inputs match evaluation. Row 0 is the recorded minute 0.
    If the environment ends the episode early (a fail state), the rest is the recorded pots."""
    from ..env.core import FillEnv
    from ..env.replay import ReplayBackend, ReplayPolicy

    n = len(ep)
    pots = ep.frame[[VALVE_CHANNELS[v] for v in VALVES]].to_numpy(float)
    mean, end = pots.copy(), pots.copy()
    env = FillEnv(ReplayBackend(), config=cfg)
    env.reset(options={"episode": ep})
    mean[0] = end[0] = [env.valves[v] for v in VALVES]
    policy = ReplayPolicy(ep)
    done = False
    while not done:
        _, _, term, trunc, info = env.step(policy(env.t + 1))
        mean[env.t] = [info["valves_mean"][v] for v in VALVES]
        end[env.t] = [env.valves[v] for v in VALVES]
        done = term or trunc
    return ValveTrack(mean, end)


def fill_exo_nans(exo: np.ndarray, medians: np.ndarray) -> np.ndarray:
    """NaNs in the inputs: the last valid value of the column, else the train median."""
    out = pd.DataFrame(exo).ffill().to_numpy(float, copy=True)
    bad = np.isnan(out)
    out[bad] = np.broadcast_to(medians, out.shape)[bad]
    return out


def assign_folds(episodes: dict[str, EpisodeArrays], k: int) -> dict[str, int]:
    """Grouped folds by episode, deterministic and greedy. Boil-off episodes are placed first, then episodes with
    cold fills, then the rest, longest first. Each goes to the fold that has the fewest of what it carries: boil-off
    episodes, then cold fills, then episodes, then minutes (ties to the lowest fold). So the boil-off episodes
    land in different folds, cold fills spread, and the folds stay even in episodes and minutes."""
    def stats(a: EpisodeArrays):
        return (int((a.minute_type == "boiloff").any()), sum(t == "cold_fill" for t in a.fill_types), len(a))

    order = sorted(episodes, key=lambda e: (*(-s for s in stats(episodes[e])), e))
    load = [{"boil": 0, "cold": 0, "eps": 0, "min": 0} for _ in range(k)]
    out = {}
    for e in order:
        boil, cold, n = stats(episodes[e])

        def key(i):
            f = load[i]
            if boil:
                return (f["boil"], f["cold"], f["eps"], f["min"], i)
            if cold:
                return (f["cold"], f["eps"], f["min"], i)
            return (f["eps"], f["min"], i)

        j = min(range(k), key=key)
        out[e] = j
        load[j]["boil"] += boil
        load[j]["cold"] += cold
        load[j]["eps"] += 1
        load[j]["min"] += n
    return out
