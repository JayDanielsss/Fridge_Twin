"""The disturbance hook (ADR-0004). Phase 1 replays the disturbances recorded in the episode; phase 2 injects
synthetic ones (and, later, faults from the UVA test loop) through the same schedule.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..util import true_runs
from .episodes import Episode

KINDS = ("magnet_fill", "pump_off", "magnet_lhe_low", "quench", "sensor_stuck", "sensor_open")


@dataclass(frozen=True)
class Disturbance:
    kind: str
    start: int          # first step (episode minute index) it is active
    end: int            # last step, inclusive
    source: str = "recorded"
    params: dict = field(default_factory=dict, hash=False, compare=False)

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"unknown disturbance {self.kind!r}; one of {KINDS}")


class DisturbanceSchedule:
    def __init__(self, events: list[Disturbance] | None = None):
        self.events = sorted(events or [], key=lambda d: (d.start, d.kind))

    @classmethod
    def from_episode(cls, episode: Episode) -> "DisturbanceSchedule":
        """The recorded magnet fills and pump-off runs of the episode."""
        f = episode.frame
        ev = []
        if "ctx__magnet_fill" in f:
            ev += [Disturbance("magnet_fill", a, b - 1) for a, b in true_runs(f["ctx__magnet_fill"].fillna(False).to_numpy(bool))]
        if "ctx__pump_state" in f:
            ev += [Disturbance("pump_off", a, b - 1) for a, b in true_runs((f["ctx__pump_state"] == "off").to_numpy(bool))]
        return cls(ev)

    def inject(self, disturbance: Disturbance) -> None:
        raise NotImplementedError("synthetic disturbance injection is phase 2 (ADR-0004); phase 1 replays recorded ones")

    def active(self, step: int) -> list[str]:
        return sorted({d.kind for d in self.events if d.start <= step <= d.end})

    def as_records(self) -> list[dict]:
        return [{"kind": d.kind, "start": d.start, "end": d.end, "source": d.source} for d in self.events]
