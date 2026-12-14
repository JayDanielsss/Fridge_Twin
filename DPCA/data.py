"""Loading the dataset split, the selected channels, and the row masks for the DPCA fits."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import pandas as pd

Fit = Literal["detector", "twin_basis"]


def load_split(dataset_dir: Path, split: str) -> pd.DataFrame:
    df = pd.read_parquet(Path(dataset_dir) / f"{split}.parquet")
    bad = set(df["lbl__split"].dropna().unique()) - {split}
    if bad:
        raise ValueError(f"{split}.parquet holds rows of split {sorted(bad)}")
    return df


def channels(selection_csv: Path, fit: Fit) -> list[str]:
    """Kept channels in file order; the twin basis takes only the observations (`obs__`)."""
    sel = pd.read_csv(selection_csv)
    kept = sel.loc[sel["kept"].astype(bool), "channel"].tolist()
    return kept if fit == "detector" else [c for c in kept if c.startswith("obs__")]


def segment_id(df: pd.DataFrame) -> pd.Series:
    """Episode id where set, else `mode:run_no` for each run of equal mode."""
    mode = df["lbl__mode"]
    run_no = (mode != mode.shift()).cumsum() - 1
    seg = mode.astype(str) + ":" + run_no.astype(str)
    ep = df["lbl__episode_id"]
    return ep.where(ep.notna(), seg).astype(str)


def overfill_fill_ids(labels_dir: Path) -> set[str]:
    fills = pd.read_csv(Path(labels_dir) / "fills.csv")
    return set(fills.loc[fills["overfill"].astype(bool), "fill_id"])


def abnormal_mask(df: pd.DataFrame, overfill_ids: set[str]) -> pd.Series:
    """Boil-off, stalled or unanswered fills, overfills and nose-level faults."""
    return (df["lbl__boiloff_id"].notna() | (df["lbl__mode"] == "boiloff")
            | df["lbl__non_fill_kind"].isin(["stall", "no_response"])
            | df["lbl__fill_id"].isin(overfill_ids)
            | df["lbl__nose_level_fault"].fillna(False).astype(bool))


def fit_mask(df: pd.DataFrame, fit: Fit, overfill_ids: set[str]) -> pd.Series:
    """Episode minutes; the detector also drops the abnormal ones."""
    m = df["lbl__episode_id"].notna()
    return m & ~abnormal_mask(df, overfill_ids) if fit == "detector" else m
