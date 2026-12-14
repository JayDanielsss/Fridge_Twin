"""Actuator characterization (#4): what the fridge's valves, interlocks and controllers do, measured from train data.

    python -m fridge_twin.actuators            # outputs/dataset + raw cryo_control days -> outputs/actuators/

Only the L06 and L07 loads are used (train split); L08 and `test.parquet` are never read.
Modules: `speeds` (valve speeds), `constants` (constants.csv rows), `report` (report.md, plots).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .. import sources as S

TRAIN_LOADS = ("L06", "L07")


def train_windows(root: Path) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """(start, end) of each train load, from `target_loads`, in time order."""
    loads = S.target_loads(root, list(TRAIN_LOADS)).sort_values("start")
    return list(zip(loads.start, loads.end))


@dataclass
class Context:
    """What every characterization step needs; `__main__` builds it once and passes it to each step."""
    root: Path                      # Data_Analaysis (read-only)
    dataset: Path                   # folder with train.parquet (#2)
    labels: Path                    # folder with the #3 labels
    out: Path                       # where this tool writes
    windows: list[tuple[pd.Timestamp, pd.Timestamp]]
