"""Replay: the recorded minutes, step by step, whatever the agent does. Used to test the interface before any twin
exists, and as the operator baseline. The replay policy commands what the operator commanded.
"""

from __future__ import annotations

import math

import numpy as np

from .backend import StepInput, StepOutput
from .config import GVB_MANUAL_MAX_TURNS, SEPARATOR_SETPOINTS_SLM, VALVE_MAX_TURNS
from .episodes import Episode


class ReplayBackend:
    name = "replay"

    def __init__(self):
        self.episode: Episode | None = None
        self.draw = np.zeros(0)

    def reset(self, episode: Episode) -> dict[str, float]:
        self.episode = episode
        self.draw, _ = episode.operator_draw_per_minute()
        return episode.obs_at(0)

    def step(self, inp: StepInput) -> StepOutput:
        if self.episode is None:
            raise RuntimeError("reset() first")
        return StepOutput(obs=self.episode.obs_at(inp.step), lhe_drawn=float(self.draw[inp.step]))


def nearest_separator_index(slm: float) -> int:
    if slm is None or math.isnan(slm):
        return 0
    return int(np.argmin([abs(s - slm) for s in SEPARATOR_SETPOINTS_SLM]))


class ReplayPolicy:
    """The operator's actions of the recorded minute being stepped: the run and bypass valve commands, the separator
    set point snapped to the allowed set, and the GV bypass in manual mode at its recorded position (the inferred
    PID set point is not causal, #19). Gaps repeat the last action."""

    def __init__(self, episode: Episode):
        self.f = episode.frame
        self.last = {"run_valve": 0.0, "bypass_valve": 0.0, "separator": 0, "gv_mode": 1, "gv_value": 0.0}

    def __call__(self, step: int) -> dict:
        row = self.f.iloc[step]
        a = dict(self.last)
        for key, col, hi in (("run_valve", "act__rv_cmd_turns", VALVE_MAX_TURNS),
                             ("bypass_valve", "act__bv_cmd_turns", VALVE_MAX_TURNS),
                             ("gv_value", "act__gvb_pos_turns", GVB_MANUAL_MAX_TURNS)):
            v = row.get(col)
            if v is not None and not math.isnan(v):
                a[key] = float(min(max(v, 0.0), hi))
        sep = row.get("act__sep_setpoint_slm")
        if sep is not None and not math.isnan(sep):
            a["separator"] = nearest_separator_index(sep)
        a["gv_mode"] = 1
        self.last = a
        return {k: (np.array([v], dtype=np.float32) if k in ("run_valve", "bypass_valve", "gv_value") else v)
                for k, v in a.items()}
