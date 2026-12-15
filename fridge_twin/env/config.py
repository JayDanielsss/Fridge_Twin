"""Environment settings: actuator constants from #4 (`constants.csv`), fail-state thresholds and reward weights.

Every threshold says where it comes from. Spec: CLAUDE_DOCs/specs/2026-12-14-fill-env-design.md.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

from ..actuators.constants import read_constants

SEPARATOR_SETPOINTS_SLM = (0.0, 7.0, 10.0, 15.0, 20.0, 25.0, 30.0, 40.0)
VALVE_MAX_TURNS = 3.0              # run and bypass valve set points are kept inside 0-3 turns (Fridge Valve panel)
GVB_MANUAL_MAX_TURNS = 0.28        # GV-bypass manual position range in the action space (fully open by hand ~0.237)


@dataclass(frozen=True)
class InterlockConfig:
    heatex_top_enabled: bool = True          # #4: default on, overfilling is a failure mode (Jay, 2026-12-14)
    heatex_top_ohm: float = 1400.0           # Heat-Ex Top wet (labels Params.wet_ohm)
    trip_position_turns: float = 0.5         # a trip sets the bypass to 0.5 turns (Fridge Fill Procedure)
    fill_timer_enabled: bool = False         # #4: no fill timer in 2024, default off
    fill_timer_limit_min: float = 10.0       # used only when enabled (ADR-0001: the 10-min fill timeout)


@dataclass(frozen=True)
class FailConfig:
    open_turns: float = 0.1                  # a valve above this is open (labels Params.open_turns)
    cold_fill_nose_pct: float = 5.0          # a fill is cold if the nose reads at or below this ... (labels dry_nose_pct)
    cold_fill_lookback_min: int = 3          # ... from this many minutes before the opening ...
    cold_fill_lookahead_min: int = 1         # ... to this many after it (as labels.detect: min over [a - 3, a + 1])
    heatex_top_wet_ohm: float = 1400.0       # Heat-Ex Top wet (labels Params.wet_ohm)
    top_up_overfill_settle_min: int = 10     # a top-up's overfill is looked for up to this long after it closes (settle_min)
    cold_fill_overfill_min: float = 15.0     # cold fill: Heat-Ex Top wet with a valve still open longer than this (Jay, 2026-12-14)
    nose_dry_pct: float = 1.0                # the nose is dry at or below this (labels boiloff_dry_pct)
    boiloff_valve_turns: float = 0.9         # boil-off cooling: a valve at least this open ... (labels boiloff_valve_turns)
    stall_min: float = 45.0                  # fill stall: no Ann-Plate Top wet within this long of opening (issue #5:
                                             # ~40 min; 45 so F042, a 42-min cold fill during a magnet fill, is not one)
    ap_top_wet_ohm: float = 1400.0           # Ann-Plate Top wet ("~1400 ohm", issue #5)
    warm_ap_top_ohm: float = 1022.0          # target warm: Ann-Plate Top at or below this with the nose dry (Jay, 2026-12-14);
                                             # 1022, not 1024: 2024 boil-off recoveries reach 1023.4 ohm at Cernox 71 K
    warm_top_cups: tuple[str, ...] = ("NH3",)  # target warm only counts with these top cups loaded


@dataclass(frozen=True)
class RewardConfig:
    w_temp_per_k: float = 1.0                # per step, per K of |bath T - setpoint|
    w_lhe_per_l: float = 1.0                 # per litre drawn from the magnet
    overfill: float = 1000.0
    target_warm: float = 1000.0
    nose_dry_entry: float = 200.0
    nose_dry_per_step: float = 5.0           # while dry and not in boil-off cooling
    fill_stall: float = 200.0


@dataclass(frozen=True)
class PIDConfig:
    # provisional (Jay, 2026-12-14: a PID loop in the environment); tune against #6 to the 4 min rise of #4
    kp_turns_per_torr: float = 0.002
    ki_turns_per_torr_min: float = 0.0005
    kd_turns_min_per_torr: float = 0.0


@dataclass(frozen=True)
class EnvConfig:
    step_s: float = 60.0                     # 1-minute steps (ADR-0001); see #5 on testing a finer step
    rv_speed: float = 0.08                   # turns/s, both directions (#4 measures 0.0798)
    bv_speed: float = 0.08
    gvb_speed: float = 0.08                  # assumed: same drive as RV/BV (#4)
    gvb_min_turns: float = 0.0               # PID range (#4: observed extremes in pid segments)
    gvb_max_turns: float = 0.239
    interlocks: InterlockConfig = field(default_factory=InterlockConfig)
    fail: FailConfig = field(default_factory=FailConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    pid: PIDConfig = field(default_factory=PIDConfig)

    @classmethod
    def from_constants(cls, path: Path, **overrides) -> "EnvConfig":
        """Speeds, GV-bypass limits and interlock defaults from #4's constants.csv; `overrides` replace fields."""
        c = read_constants(Path(path))
        il = InterlockConfig()
        timer_limit = c.get("interlock_fill_timer_limit_min")
        il = replace(il,
                     heatex_top_enabled=c.get("interlock_heatex_top_default", "on") == "on",
                     fill_timer_enabled=c.get("interlock_fill_timer_default", "off") == "on",
                     trip_position_turns=float(c.get("interlock_trip_position_turns") or il.trip_position_turns),
                     fill_timer_limit_min=float(timer_limit) if timer_limit is not None else il.fill_timer_limit_min)
        cfg = cls(rv_speed=float(c["rv_speed_open"]), bv_speed=float(c["bv_speed_open"]),
                  gvb_speed=float(c["gvb_speed_max"]),
                  gvb_min_turns=float(c["gvb_min_turns"]), gvb_max_turns=float(c["gvb_max_turns"]),
                  interlocks=il)
        return replace(cfg, **overrides)
