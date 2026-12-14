"""The `constants.csv` contract (#5 reads it with `read_constants`): one row per constant, each with its evidence and status.

Columns: name, value, unit, n_events, spread, method, status.

**value** depends on the status:
  - `measured`, `procedure_fallback`: a finite number (the procedure value for a fallback);
  - `assumed`: a finite number the data cannot measure, set by a maintainer assumption the method states;
  - `not_enough_data`: blank (read back as None); the row exists so a consumer sees the gap, never a number;
  - `verdict`: a word, `enabled` / `disabled` / `unknown` for an interlock, or `yes` / `no` / `unknown` for
    `interlock_fill_timer_resets_on_command` (a yes/no question; it is a `verdict` row when the timer is
    enabled and the data answers it, `unknown` when the data cannot tell, and `not_enough_data` when there is no timer);
  - `default`: `on` or `off`.
**unit** is one of `UNITS`: turns, turns/s, s, min, or empty for words. **spread** is the IQR of the per-event
values, blank where it does not apply. **method** says how the row was measured and why.

**n_events** is what the number was measured from, row by row:
  - `rv_speed_open|close`, `bv_speed_open|close`: moves of that valve and direction (0.2 turns or more). When open and close share one speed
    the value is pooled but `n_events` still counts that direction only.
  - `gvb_speed_p95`, `gvb_speed_median`: GV-bypass runs kept (at least 5 s long, not in a dry fridge).
  - `gvb_speed_max`: assumed equal to the RV speed (same drive); `n_events` is that of `rv_speed_open`.
  - `valve_cmd_delay`: moves, of both valves and both directions, with a measured delay.
  - `interlock_heatex_top_verdict`, `interlock_heatex_top_default`: distinct fills of unlogged closes right after 1400 ohm
    (`enabled`), else wet-and-open runs (`disabled`), else the larger of the two counts (`unknown`).
  - `interlock_fill_timer_verdict`, `interlock_fill_timer_default`: closes in the winning cluster (`enabled`), fill openings
    that outlast the limit (`disabled`), else the largest cluster of unlogged closes (`unknown`).
  - `interlock_fill_timer_limit_min`, `interlock_fill_timer_resets_on_command`: closes in the cluster, 0 without an enabled timer.
  - `interlock_trip_position_turns`: closes attributed to an interlock.
  - `obs_history_min`: median event count of the (action, observation) cells that set each must-keep observation's longest lag.
  - `pid_rise_time_min*`, `pid_settling_time_min*`: unsaturated set-point steps with a value.
  - `gvb_min_turns`, `gvb_max_turns`: PID segments the extremes were taken from.
  - `prime_minutes_top_up`, `prime_minutes_cold_fill`: fills in the fit with a measured dead time. Reference only.
  - `priming_required`: the same count summed over both fill types.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

COLUMNS = ["name", "value", "unit", "n_events", "spread", "method", "status"]
STATUSES = ("measured", "assumed", "verdict", "procedure_fallback", "not_enough_data", "default")
NUMERIC_STATUSES = ("measured", "assumed", "procedure_fallback")
VERDICTS = ("enabled", "disabled", "unknown")           # an interlock
YES_NO = ("yes", "no", "unknown")                      # `interlock_fill_timer_resets_on_command`
DEFAULTS = ("on", "off")
UNITS = ("", "turns", "turns/s", "s", "min")
MIN_EVENTS = 3                    # below this a constant is `not_enough_data`, never `measured`


def _blank(v) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v))


@dataclass
class Constant:
    name: str
    value: float | str | None     # see the module docstring; NaN / None where there is no value
    unit: str
    n_events: int
    spread: float                 # IQR of the per-event values; NaN where it does not apply
    method: str
    status: str

    def __post_init__(self):
        if self.status not in STATUSES:
            raise ValueError(f"{self.name}: status {self.status!r} is not one of {STATUSES}")
        if self.unit not in UNITS:
            raise ValueError(f"{self.name}: unit {self.unit!r} is not one of {UNITS}")
        v = self.value
        if self.status in NUMERIC_STATUSES:
            if isinstance(v, str) or _blank(v) or not math.isfinite(v):
                raise ValueError(f"{self.name}: a {self.status} row needs a finite number, got {v!r}")
        elif self.status == "not_enough_data":
            if not _blank(v):
                raise ValueError(f"{self.name}: a not_enough_data row has a blank value, got {v!r}")
            self.value = float("nan")
        elif self.status == "verdict":
            if v not in VERDICTS + YES_NO:
                raise ValueError(f"{self.name}: verdict {v!r} is not one of {sorted(set(VERDICTS + YES_NO))}")
        elif v not in DEFAULTS:                       # default
            raise ValueError(f"{self.name}: default {v!r} is not one of {DEFAULTS}")


def write_constants(rows: list[Constant], path: Path) -> None:
    for r in rows:                # re-validate: a row may have been edited after construction
        r.__post_init__()
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([vars(r) for r in rows], columns=COLUMNS).to_csv(path, index=False)


def read_constants(path: Path) -> dict[str, float | str | None]:
    """name -> value of a constants.csv: a float for `measured`, `assumed` and `procedure_fallback`, None for
    `not_enough_data` (the blank), a word (str) for `verdict` and `default`. Raises ValueError for a
    row that breaks the contract (an unknown status, a value outside its closed set, a duplicate name)."""
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    out: dict[str, float | str | None] = {}
    for r in df.itertuples():
        if r.name in out:
            raise ValueError(f"{path}: duplicate constant {r.name!r}")
        if r.status in NUMERIC_STATUSES:
            value: float | str | None = float(r.value)
        elif r.status == "not_enough_data":
            value = None
        else:
            value = r.value
        Constant(r.name, float("nan") if value is None else value, r.unit, int(r.n_events), float("nan"), r.method, r.status)
        out[r.name] = value
    return out
