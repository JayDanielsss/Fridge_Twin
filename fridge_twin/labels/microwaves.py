"""Microwaves on, from the microwave splitter temperature, and what counts as production.

Microwaves on is production mode, even while the pumps are still in hold configuration (Jay, 2026-12-13;
CONTEXT.md): polarizing starts before the boosters come on (Jun 28 2024: "Microwave turned on to 140.15 GHz"
at 19:04, ECL #5935; boosters ~20:04). No channel logs the microwave state, and the EIP frequency reads 0 at
times while the target is polarizing, so the state is read from `pol/Splitter Temperature`: ~27 C off,
~89-98 C on (L07 + L08).

The splitter stays hot for ~20-30 min after the microwaves go off (operators switch them off a few minutes
before the boosters stop: Jun 28 15:39 vs 15:43, ECL #5924), so a level threshold alone would call that
cooling tail "on". A small state machine instead:

    switch on    above `on_c` and rising faster than `rise_c_per_min`, or above `hot_c` and not falling
                 (the second covers a hot plateau seen right after a data gap)
    switch off   below `on_c`, or falling faster than `fall_c_per_min` (the start of the cooling tail)
    missing      off

Slopes are over `lag_min` minutes. On the hot plateau the 5-min slope stays within -2.3..+1.4 C/min
(0.1-99 % quantiles, L07 + L08); the tail starts at about -3 C/min. Checked against the booster state on
L06-L08: 98 % of microwave-on minutes have the boosters on; the rest are Jun 28 11:37 (36 min), Jun 28 19:05
(62 min, the logged polarizing start), Jun 13 17:29 (3 min) and Jul 4 00:06 (3 min).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class MicrowaveParams:
    on_c: float = 35.0             # splitter temperature (C) above which the microwaves can be on
    hot_c: float = 80.0            # a reading this hot and not falling is on, even without a rise
    rise_c_per_min: float = 0.5    # rising faster than this switches on
    fall_c_per_min: float = -2.0   # falling faster than this switches off (cooling tail)
    lag_min: int = 5               # slope window


def microwaves_on(splitter: pd.Series, p: MicrowaveParams = MicrowaveParams()) -> pd.Series:
    """True for minutes with the microwaves on, from the 1-minute splitter temperature (C)."""
    v = splitter.to_numpy(float)
    slope = (splitter.diff(p.lag_min) / p.lag_min).to_numpy(float)
    out = np.zeros(len(v), bool)
    on = False
    for i, (t, d) in enumerate(zip(v, slope)):
        if np.isnan(t):
            on = False
            continue
        if not on:
            rising = not np.isnan(d) and d > p.rise_c_per_min
            settled = np.isnan(d) or d >= -p.rise_c_per_min        # no slope yet, or not falling
            on = (t >= p.on_c and rising) or (t >= p.hot_c and settled)
        elif t < p.on_c or d < p.fall_c_per_min:
            on = False
        out[i] = on
    return pd.Series(out, index=splitter.index)


def in_production(pump: pd.Series, microwaves: pd.Series | None = None) -> pd.Series:
    """Production: boosters on, or microwaves on (which beats the pump-stack state)."""
    prod = pump.eq("boosters")
    if microwaves is not None:
        prod |= microwaves.reindex(pump.index, fill_value=False).fillna(False).astype(bool)
    return prod
