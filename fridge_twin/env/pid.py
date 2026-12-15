"""The emulated GV-bypass pressure PID (Jay, 2026-12-14: a PID loop inside the environment, ADR-0004).

Velocity form, so the valve limits give no integral windup: each step the valve target moves by
kp * (e - e_prev) + ki * e * dt + kd * (e - 2 e_prev + e_prev2) / dt, with e = fridge pressure - set point
(pressure above the set point opens the valve: more pumping, lower pressure). Gains are provisional.
"""

from __future__ import annotations

import math

from .config import PIDConfig


class GVBypassPID:
    def __init__(self, cfg: PIDConfig, lo: float, hi: float):
        self.cfg, self.lo, self.hi = cfg, lo, hi
        self.reset(lo)

    def reset(self, position: float) -> None:
        self.u = min(max(position, self.lo), self.hi)
        self.e1: float | None = None      # previous error
        self.e2: float | None = None      # error before that

    def update(self, pressure_torr: float, setpoint_torr: float, dt_min: float) -> float:
        """The new valve target (turns). A NaN pressure leaves the target where it is."""
        if math.isnan(pressure_torr) or math.isnan(setpoint_torr):
            return self.u
        e = pressure_torr - setpoint_torr
        e1 = e if self.e1 is None else self.e1
        e2 = e1 if self.e2 is None else self.e2
        du = (self.cfg.kp_turns_per_torr * (e - e1) + self.cfg.ki_turns_per_torr_min * e * dt_min
              + self.cfg.kd_turns_min_per_torr * (e - 2 * e1 + e2) / dt_min)
        self.u = min(max(self.u + du, self.lo), self.hi)
        self.e2, self.e1 = e1, e
        return self.u
