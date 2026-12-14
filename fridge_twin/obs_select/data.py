"""The fit data for observation selection: train split only, hold-mode episode and fill minutes."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

MUST_KEEP: tuple[str, ...] = (
    "obs__nose_lhe_pct",
    "obs__ann_plate_top_ohm",
    "obs__heat_ex_bottom_ohm",
    "obs__heat_ex_top_ohm",
    "obs__fridge_100_torr",
    "obs__fridge_1000_torr",       # Jay 2026-12-13: Fridge/100 saturates at ~125 Torr; both give the full range
    "obs__separator_return_slm",
    "act__rv_pos_turns",
    "act__bv_pos_turns",
    "act__gvb_pos_turns",
)

from ..dataset.adapter import INSERT_CHANNELS  # noqa: E402  (re-exported)

# Fitted so the redundancy checks can see them, never kept. Derived (`der__`) columns are never kept either.
DERIVED_PREFIX = "der__"
DERIVED_REASON = "derived, not a DAQ channel"
NEVER_KEEP: dict[str, str] = {
    "act__rv_cmd_turns": "command, pot position kept",
    "act__bv_cmd_turns": "command, pot position kept",
}

ACT_CANDIDATES: tuple[str, ...] = (
    "act__rv_pos_turns", "act__bv_pos_turns", "act__gvb_pos_turns", "act__rv_cmd_turns", "act__bv_cmd_turns",
)

# Fridge resistors from the top of the fridge down (notes/003).
RESISTORS_BY_HEIGHT: tuple[str, ...] = tuple(f"obs__{n}_ohm" for n in (
    "baffle_top", "baffle_bottom", "separator_top", "separator_bottom",
    "heat_ex_top", "heat_ex_bottom", "ann_plate_top", "ann_plate_bar",
))


# Only positive scales that span more than a decade get a log; valve positions and flows stay linear. Narrower
# than the design spec's "log10 for every resistor and pressure, clipped to > 0" (ADR-0003): a channel spanning
# less than a decade gains nothing from a log, and clipping a gauge that reads <= 0 (offset at vacuum) would make
# huge negative outliers that dominate the z-scores. Spearman is unaffected; only Pearson and the PCA see it.
LOG_UNITS: tuple[str, ...] = ("_torr", "_psi", "_ohm")


@dataclass
class FitData:
    X: pd.DataFrame                # standardized, fit rows without NaN
    raw: pd.DataFrame              # same rows and columns, untransformed
    logged: list[str]
    n_rows_selected: int
    n_rows_dropped_nan: int
    constant: list[str] = field(default_factory=list)


def load_train(dataset_dir: Path) -> pd.DataFrame:
    """Read train.parquet only. The test split is never opened."""
    df = pd.read_parquet(Path(dataset_dir) / "train.parquet")
    bad = df["lbl__split"] != "train"
    if bad.any():
        raise ValueError(f"{int(bad.sum())} rows in train.parquet are not lbl__split == 'train'")
    return df


def fit_rows(df: pd.DataFrame) -> pd.Series:
    hold = (df["lbl__mode"] == "hold") & df["lbl__episode_id"].notna()
    fill = df["lbl__fill_id"].notna()
    fault = df["lbl__nose_level_fault"].fillna(False).astype(bool)
    return (hold | fill) & ~fault


def never_keep_reason(c: str) -> str | None:
    """Why a fitted channel can never be an observation, or None."""
    return DERIVED_REASON if c.startswith(DERIVED_PREFIX) else NEVER_KEEP.get(c)


def candidates(df: pd.DataFrame) -> list[str]:
    """obs__ channels (no inserts), the act__ valve channels, and der__ columns (fitted for the checks only)."""
    obs = [c for c in df.columns if c.startswith("obs__") and c not in INSERT_CHANNELS]
    der = [c for c in df.columns if c.startswith(DERIVED_PREFIX)]
    return obs + [c for c in ACT_CANDIDATES if c in df.columns] + der


def log_channels(raw: pd.DataFrame) -> list[str]:
    """Channels that are log10-transformed: a log unit, positive, and spanning more than a decade."""
    lo, hi = raw.min(), raw.max()
    return [c for c in raw.columns if c.endswith(LOG_UNITS) and lo[c] > 0 and hi[c] / lo[c] > 10]


def build_fit_data(df: pd.DataFrame) -> FitData:
    missing = [c for c in MUST_KEEP if c not in df.columns]
    if missing:
        raise ValueError(f"must-keep channels missing from the dataset: {', '.join(missing)}")
    sel = df.loc[fit_rows(df), candidates(df)].astype(float)
    if sel.empty:
        raise ValueError("no fit rows")
    raw = sel.dropna()
    if raw.empty:
        raise ValueError("no fit rows (all have a missing candidate)")
    # Relative tolerance: a pegged reading can differ only in float rounding (5051.699999999999 vs ...0003).
    spread = raw.max() - raw.min()
    constant = [c for c in raw.columns if spread[c] <= 1e-9 * max(raw[c].abs().max(), 1.0)]
    raw = raw.drop(columns=constant)
    logged = log_channels(raw)
    t = raw.copy()
    t[logged] = np.log10(t[logged])
    X = (t - t.mean()) / t.std(ddof=0)
    return FitData(X=X, raw=raw, logged=logged, n_rows_selected=len(sel),
                   n_rows_dropped_nan=len(sel) - len(raw), constant=constant)
