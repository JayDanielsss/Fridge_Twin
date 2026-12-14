"""The `constants.csv` contract (#5 reads it): one row per constant, each with its evidence and status."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

COLUMNS = ["name", "value", "unit", "n_events", "spread", "method", "status"]
STATUSES = ("measured", "verdict", "procedure_fallback", "not_enough_data", "default")
MIN_EVENTS = 3                    # below this a constant is `not_enough_data`, never `measured`


@dataclass
class Constant:
    name: str
    value: float | str            # a number, or a verdict word (`enabled` / `disabled` / `unknown`)
    unit: str
    n_events: int
    spread: float                 # IQR of the per-event values; NaN where it does not apply
    method: str
    status: str

    def __post_init__(self):
        if self.status not in STATUSES:
            raise ValueError(f"{self.name}: status {self.status!r} is not one of {STATUSES}")


def write_constants(rows: list[Constant], path: Path) -> None:
    for r in rows:                # re-validate: a row may have been edited after construction
        r.__post_init__()
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([vars(r) for r in rows], columns=COLUMNS).to_csv(path, index=False)
