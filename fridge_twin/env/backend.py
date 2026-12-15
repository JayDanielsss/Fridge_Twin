"""The contract every twin implements (#5): given the valve motion, separator set point and replayed context of a
step, return the next observations and the LHe drawn from the magnet in that step.

The grey-box twin (#6) gets `lhe_drawn` from its flow model; the black-box twin (#7) predicts it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from .episodes import Episode


@dataclass(frozen=True)
class StepInput:
    step: int                        # index (minute) of the episode row being produced, 1 .. len - 1
    valves_end: dict[str, float]     # rv, bv, gvb positions at the end of the step (turns)
    valves_mean: dict[str, float]    # their time means over the step (the dataset's pots are 1-minute means)
    separator_slm: float             # separator flow set point
    gv_mode: str                     # "pid" or "manual" (the GV position is already in the valves)
    gv_setpoint_torr: float | None   # the PID's pressure set point, None in manual
    context: dict[str, float]        # replayed context of this minute (magnet level bookkept)


@dataclass
class StepOutput:
    obs: dict[str, float]            # every channel of episodes.OBS_CHANNELS
    lhe_drawn: float                 # litres taken from the magnet in this step
    extras: dict[str, float] = field(default_factory=dict)   # anything else a twin wants traced


class TwinBackend(Protocol):
    name: str

    def reset(self, episode: Episode) -> dict[str, float]:
        """Start an episode; return the observation of its first minute."""
        ...

    def step(self, inp: StepInput) -> StepOutput:
        ...
