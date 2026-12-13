"""Helpers shared by the labels, dataset and obs_select subsystems: time, runs, intervals, tables, column names."""

from __future__ import annotations

import numpy as np
import pandas as pd

CENTRAL = "America/Chicago"          # the clock of the logbooks and the sibling's tables
MIN = pd.Timedelta(minutes=1)


def central(ts) -> pd.Timestamp:
    """A naive time string or timestamp, read as US Central."""
    return pd.Timestamp(ts).tz_localize(CENTRAL)


# --------------------------------------------------------------------------- runs

def run_bounds(change: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(starts, stops) positions of runs; `change[i]` True means a new run starts at i (stop is exclusive)."""
    change = np.asarray(change, bool).copy()
    if not len(change):
        return np.array([], int), np.array([], int)
    change[0] = True
    starts = np.flatnonzero(change)
    return starts, np.r_[starts[1:], len(change)]


def equal_runs(values) -> list[tuple[int, int, object]]:
    """(start, stop, value) for runs of equal values; stop exclusive."""
    v = np.asarray(values, dtype=object)
    starts, stops = run_bounds(np.r_[True, v[1:] != v[:-1]] if len(v) else np.array([], bool))
    return [(int(a), int(b), v[a]) for a, b in zip(starts, stops)]


def true_runs(mask) -> list[tuple[int, int]]:
    """(start, stop) positions of each run of True; stop exclusive."""
    m = np.asarray(mask, bool)
    return [(a, b) for a, b, v in equal_runs(m) if v]


def runs(mask: pd.Series) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """(first, last) timestamps of each run of True."""
    m = mask.fillna(False).astype(bool).to_numpy()
    idx = mask.index
    return [(idx[a], idx[b - 1]) for a, b in true_runs(m)]


def run_lengths(change: np.ndarray) -> np.ndarray:
    """For each position, the length of the run it is in (`change` as in `run_bounds`)."""
    starts, stops = run_bounds(change)
    return np.repeat(stops - starts, stops - starts)


# --------------------------------------------------------------------------- intervals

def in_intervals(index: pd.DatetimeIndex, starts, ends, margin: pd.Timedelta = pd.Timedelta(0)) -> np.ndarray:
    """True for the minutes of `index` inside any closed interval [start - margin, end + margin]."""
    hit = np.zeros(len(index), bool)
    for s, e in zip(starts, ends):
        hit |= (index >= s - margin) & (index <= e + margin)
    return hit


# --------------------------------------------------------------------------- tables and names

def md_table(df: pd.DataFrame, empty: str = "_none_\n") -> str:
    """A Markdown table. A named index becomes columns; tz-aware times print as 'YYYY-MM-DD HH:MM';
    NaN prints empty; '|' inside a cell is escaped as '\\|' and newlines become spaces."""
    if df.empty:
        return empty
    df = df.reset_index() if any(n is not None for n in df.index.names) else df.copy()
    for c in df.columns:
        if isinstance(df[c].dtype, pd.DatetimeTZDtype):
            df[c] = df[c].dt.strftime("%Y-%m-%d %H:%M")
    cell = lambda v: "" if (not isinstance(v, (list, tuple, dict)) and pd.isna(v)) else \
        str(v).replace("|", "\\|").replace("\n", " ")
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    rows = ["| " + " | ".join(cell(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join([head, "|" + "---|" * len(df.columns), *rows]) + "\n"


def short_name(column: str) -> str:
    """'obs__fridge_100_torr' -> 'fridge_100_torr' (the name without its group prefix)."""
    return column.split("__", 1)[1] if "__" in column else column
