"""Episodes for the environment, behind a small adapter: the env core takes an `Episode`, never a file.

`DatasetEpisodes` builds them from the #2 dataset (`train.parquet`, `test.parquet`). Tests and a future data source
(#25, the UVA test loop) build an `Episode` from any frame with the same columns.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

# The ADR-0003 observation list (20 channels; amendment: Main Return #2 dropped). Order is the observation vector's.
OBS_CHANNELS = (
    "act__rv_pos_turns", "act__bv_pos_turns", "act__gvb_pos_turns",
    "obs__nose_lhe_pct", "obs__ann_plate_top_ohm", "obs__heat_ex_bottom_ohm", "obs__heat_ex_top_ohm",
    "obs__separator_bottom_ohm", "obs__separator_top_ohm", "obs__baffle_top_ohm",
    "obs__fridge_1000_torr", "obs__fridge_100_torr",
    "obs__separator_return_slm", "obs__main_return_slm", "obs__magnet_return_slm", "obs__magret_bypass_return_slm",
    "obs__separator_return_torr", "obs__return_manifold_psi", "obs__main_return_1_psi", "obs__ivc_torr",
)
VALVE_CHANNELS = {"rv": "act__rv_pos_turns", "bv": "act__bv_pos_turns", "gvb": "act__gvb_pos_turns"}
PUMP_STATES = ("backing", "boosters", "off")
CTX_FEATURES = ("magnet_lhe_l_bookkept", "magnet_return_torr", "magret_pct",
                *(f"pump_{s}" for s in PUMP_STATES), "gate_valve_open", "magnet_fill")
# Context replayed unchanged (except bookkeeping). The non-causal set-point columns (#19) are never among them.
CTX_COLUMNS = ("ctx__magnet_lhe_l", "ctx__magnet_return_torr", "ctx__magret_pct", "ctx__pump_state",
               "ctx__gate_valve_open", "ctx__magnet_fill")
NON_CAUSAL = ("ctx__temp_setpoint_k", "ctx__temp_setpoint_conf", "act__gvb_p_setpoint_torr")


@dataclass
class Episode:
    episode_id: str
    frame: pd.DataFrame           # one row per minute (1-min grid), dataset columns
    top_cup: str | None = None    # loaded top cup (NH3 / empty), for target warm
    load: str | None = None

    def __post_init__(self):
        if len(self.frame) < 2:
            raise ValueError(f"{self.episode_id}: an episode needs at least 2 minutes")
        missing = [c for c in OBS_CHANNELS if c not in self.frame]
        if missing:
            raise ValueError(f"{self.episode_id}: missing observation columns {missing}")

    def __len__(self) -> int:
        return len(self.frame)

    def obs_at(self, i: int) -> dict[str, float]:
        row = self.frame.iloc[i]
        return {c: float(row[c]) for c in OBS_CHANNELS}

    def context_at(self, i: int, magnet_correction_l: float = 0.0) -> dict[str, float]:
        """The replayed context of minute `i`, the magnet level corrected by bookkeeping (litres)."""
        row = self.frame.iloc[i]
        pump = row.get("ctx__pump_state")
        out = {"magnet_lhe_l_bookkept": _f(row.get("ctx__magnet_lhe_l")) - magnet_correction_l,
               "magnet_return_torr": _f(row.get("ctx__magnet_return_torr")),
               "magret_pct": _f(row.get("ctx__magret_pct"))}
        for s in PUMP_STATES:
            out[f"pump_{s}"] = float(pump == s) if isinstance(pump, str) else float("nan")
        out["gate_valve_open"] = _f(row.get("ctx__gate_valve_open"))
        out["magnet_fill"] = _f(row.get("ctx__magnet_fill"))
        return out

    def operator_draw_per_minute(self) -> tuple[np.ndarray, list[str]]:
        """The operator's LHe draw per minute (litres): each fill's `lbl__fill_lhe_drawn_l` spread evenly over its
        minutes. Fills without an estimate count 0 and are returned in the list."""
        f = self.frame
        draw = np.zeros(len(f))
        if "lbl__fill_id" not in f:
            return draw, []
        unknown = []
        ids = f["lbl__fill_id"]
        for fid in pd.unique(ids.dropna()):
            m = (ids == fid).to_numpy()
            total = f.loc[m, "lbl__fill_lhe_drawn_l"].dropna() if "lbl__fill_lhe_drawn_l" in f else pd.Series([], dtype=float)
            if len(total):
                draw[m] = float(total.iloc[0]) / m.sum()
            else:
                unknown.append(str(fid))
        return draw, unknown

    def default_setpoint_k(self, fallback: float = 1.8) -> float:
        """Episode-level setpoint for replay and evaluation: the median inferred setpoint (#2) over its high and
        medium confidence minutes. A goal given once per episode, never a per-minute observation."""
        f = self.frame
        if {"ctx__temp_setpoint_k", "ctx__temp_setpoint_conf"} <= set(f):
            v = f.loc[f["ctx__temp_setpoint_conf"].isin(["high", "medium"]), "ctx__temp_setpoint_k"].dropna()
            if len(v):
                return float(v.median())
        return fallback


def _f(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


class DatasetEpisodes:
    """Episodes from the #2 dataset folder (`train.parquet`, `test.parquet`)."""

    def __init__(self, dataset_dir: Path, splits: tuple[str, ...] = ("train", "test")):
        frames = [pd.read_parquet(Path(dataset_dir) / f"{s}.parquet") for s in splits
                  if (Path(dataset_dir) / f"{s}.parquet").exists()]
        if not frames:
            raise FileNotFoundError(f"no {' / '.join(splits)} parquet in {dataset_dir}: build it with python -m fridge_twin.dataset")
        self.data = pd.concat(frames).sort_index()

    def ids(self, split: str | None = None) -> list[str]:
        d = self.data if split is None else self.data[self.data["lbl__split"] == split]
        return sorted(d["lbl__episode_id"].dropna().unique())

    def get(self, episode_id: str) -> Episode:
        f = self.data[self.data["lbl__episode_id"] == episode_id]
        if f.empty:
            raise KeyError(f"no episode {episode_id!r}")
        top = f["ctx__top_cup"].dropna() if "ctx__top_cup" in f else pd.Series([], dtype=object)
        load = f["ctx__load"].dropna() if "ctx__load" in f else pd.Series([], dtype=object)
        return Episode(episode_id, f, top_cup=str(top.iloc[0]) if len(top) else None,
                       load=str(load.iloc[0]) if len(load) else None)
