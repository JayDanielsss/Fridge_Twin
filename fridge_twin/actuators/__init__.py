"""Actuator characterization (#4): what the fridge's valves, interlocks and controllers do, measured from train data.

    python -m fridge_twin.actuators            # outputs/dataset + raw cryo_control days -> outputs/actuators/

Only the L06 and L07 loads are used (train split); L08 and `test.parquet` are never read.
Modules: `speeds` (valve speeds), `interlocks`, `lags` (events, lag matrix, milestones), `constants` (constants.csv rows), `report` (joins sections).
Each step module owns a `*_section(ctx) -> Section`; `__main__.STEPS` lists them and `report` stays generic.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from .. import sources as S
from ..util import in_intervals
from .constants import Constant

TRAIN_LOADS = ("L06", "L07")


def train_windows(root: Path) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """(start, end) of each train load, from `target_loads`, in time order."""
    loads = S.target_loads(root, list(TRAIN_LOADS)).sort_values("start")
    return list(zip(loads.start, loads.end))


def skip_warning(step: str, missing: list[Path]) -> None:
    """A step that cannot run because an input file is missing says so on stderr (the CLI still exits 0)."""
    print(f"warning: {step} step skipped, missing input file(s): {', '.join(str(p) for p in missing)}", file=sys.stderr)


@dataclass
class Context:
    """What every characterization step needs; `__main__` builds it once and passes it to each step."""
    root: Path                      # Data_Analaysis (read-only)
    dataset: Path                   # folder with train.parquet (#2)
    labels: Path                    # folder with the #3 labels
    out: Path                       # where this tool writes
    windows: list[tuple[pd.Timestamp, pd.Timestamp]]

    def raw(self, subsystem: str) -> pd.DataFrame:
        """Raw frames of the train windows only, joined (a day shared by two windows is read once).

        Whole days are read, then rows outside every window are dropped: the gap rules of the steps then treat
        a window edge as a gap, so no close, opening or run is built from data outside L06 / L07."""
        df = pd.concat([S.raw_cryo(self.root, subsystem, a, b) for a, b in self.windows])
        df = df[~df.index.duplicated()].sort_index()
        return df[in_intervals(df.index, [a for a, _ in self.windows], [b for _, b in self.windows])]


@dataclass
class Section:
    """One step's contribution: a titled Markdown body and its rows of constants.csv."""
    title: str
    body: str                                   # Markdown below the title
    constants: list[Constant] = field(default_factory=list)
    confirm: list[str] = field(default_factory=list)   # one-line items for the maintainer to confirm (report summary)
