"""Interlocks, fills and fail states, step by step.

Rules and their sources are in config.py and CLAUDE_DOCs/specs/2026-12-14-fill-env-design.md. The monitor reads only
what the agent could read (observed channels and the valve positions the environment set), never a label.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

from .config import FailConfig, InterlockConfig

NOSE = "obs__nose_lhe_pct"
HX_TOP = "obs__heat_ex_top_ohm"
AP_TOP = "obs__ann_plate_top_ohm"


def _ge(x: float | None, thr: float) -> bool:
    return x is not None and not math.isnan(x) and x >= thr


def _le(x: float | None, thr: float) -> bool:
    return x is not None and not math.isnan(x) and x <= thr


# --------------------------------------------------------------------------- interlocks

def apply_interlocks(rv: float, bv: float, obs: dict[str, float], fill_open_min: float,
                     cfg: InterlockConfig) -> tuple[float, float, list[str]]:
    """Valve targets after the interlocks, from the latest observation. Returns (rv, bv, trips)."""
    trips = []
    if cfg.heatex_top_enabled and _ge(obs.get(HX_TOP), cfg.heatex_top_ohm) and bv > cfg.trip_position_turns:
        bv = cfg.trip_position_turns
        trips.append("heatex_top")
    if cfg.fill_timer_enabled and fill_open_min >= cfg.fill_timer_limit_min and (rv > 0 or bv > 0):
        rv = bv = 0.0
        trips.append("fill_timer")
    return rv, bv, trips


# --------------------------------------------------------------------------- fills and fail states

@dataclass
class Fill:
    type: str                              # top_up / cold_fill
    minutes_open: int = 0
    hx_top_wet_at_start: bool = False
    hx_top_wet_min: int = 0                # minutes with Heat-Ex Top wet and a valve open (cold fill overfill)
    ap_top_reached: bool = False
    stall_flagged: bool = False


@dataclass
class StepEvents:
    fill_open: bool = False
    fill_type: str | None = None
    fill_minutes: int = 0
    boiloff_cooling: bool = False
    nose_dry: bool = False
    nose_dry_entered: bool = False
    overfill: bool = False
    target_warm: bool = False
    fill_stall: bool = False               # True on the step a stall is detected (once per fill)
    notes: list[str] = field(default_factory=list)

    def fail_states(self) -> list[str]:
        out = [k for k in ("overfill", "target_warm", "nose_dry", "fill_stall") if getattr(self, k)]
        return out + (["boiloff_cooling"] if self.boiloff_cooling else [])


class FillMonitor:
    def __init__(self, cfg: FailConfig):
        self.cfg = cfg
        self.reset({})

    def reset(self, obs: dict[str, float]) -> None:
        self.fill: Fill | None = None
        self.settle_left = 0                   # minutes left to look for a top-up's overfill after it closed
        self.settle_hx_wet_at_start = False
        self.nose_dry = _le(obs.get(NOSE), self.cfg.nose_dry_pct)
        self.nose_hist: deque[float] = deque([obs.get(NOSE, math.nan)], maxlen=self.cfg.cold_fill_lookback_min + 1)
        self.seen_not_warm = not self._sensors_warm(obs)   # target warm counts only once it was cold in the episode

    def _sensors_warm(self, obs: dict[str, float]) -> bool:
        c = self.cfg
        return _le(obs.get(NOSE), c.nose_dry_pct) and _le(obs.get(AP_TOP), c.warm_ap_top_ohm)

    @property
    def fill_open_min(self) -> int:
        return self.fill.minutes_open if self.fill else 0

    def update(self, rv: float, bv: float, sep_slm: float, obs: dict[str, float], top_cup: str | None,
               prev_obs: dict[str, float]) -> StepEvents:
        """Advance one step. `rv`, `bv`: valve positions at the end of the step; `obs`: the new observation;
        `prev_obs`: the one before the step (what the fridge looked like when the valve opened)."""
        c, ev = self.cfg, StepEvents()
        valve = max(rv, bv)
        ev.boiloff_cooling = sep_slm <= 0 and valve >= c.boiloff_valve_turns
        is_open = valve > c.open_turns and not ev.boiloff_cooling
        hx_wet = _ge(obs.get(HX_TOP), c.heatex_top_wet_ohm)

        if is_open and self.fill is None:                         # a fill opens
            cold = any(_le(v, c.cold_fill_nose_pct) for v in (*self.nose_hist, obs.get(NOSE)))
            self.fill = Fill(type="cold_fill" if cold else "top_up",
                             hx_top_wet_at_start=_ge(prev_obs.get(HX_TOP), c.heatex_top_wet_ohm))
            self.settle_left = 0
        if self.fill is not None and not is_open:                 # it closes
            if self.fill.type == "top_up":
                self.settle_left, self.settle_hx_wet_at_start = c.top_up_overfill_settle_min, self.fill.hx_top_wet_at_start
            self.fill = None

        f = self.fill
        if f is not None:
            f.minutes_open += 1
            if f.type == "top_up" and f.minutes_open <= 1 + c.cold_fill_lookahead_min and \
                    _le(obs.get(NOSE), c.cold_fill_nose_pct):
                f.type = "cold_fill"                              # the nose dropped below the cold-fill level just after opening
            f.ap_top_reached |= _ge(obs.get(AP_TOP), c.ap_top_wet_ohm)
            ev.fill_open, ev.fill_type, ev.fill_minutes = True, f.type, f.minutes_open
            if f.type == "top_up":
                if hx_wet and not f.hx_top_wet_at_start:
                    ev.overfill = True
                elif hx_wet:
                    ev.notes.append("heatex_top_wet_at_fill_start")
            else:
                f.hx_top_wet_min = f.hx_top_wet_min + 1 if (hx_wet or f.hx_top_wet_min) else 0
                if f.hx_top_wet_min > c.cold_fill_overfill_min:
                    ev.overfill = True
            if not f.ap_top_reached and f.minutes_open >= c.stall_min and not f.stall_flagged:
                ev.fill_stall = f.stall_flagged = True
        elif self.settle_left > 0:
            self.settle_left -= 1
            if hx_wet and not self.settle_hx_wet_at_start:
                ev.overfill = True

        dry = _le(obs.get(NOSE), c.nose_dry_pct)
        ev.nose_dry, ev.nose_dry_entered = dry, dry and not self.nose_dry
        self.nose_dry = dry
        warm = self._sensors_warm(obs)
        ev.target_warm = warm and self.seen_not_warm and top_cup is not None and top_cup in c.warm_top_cups
        self.seen_not_warm |= not warm
        self.nose_hist.append(obs.get(NOSE, math.nan))
        return ev
