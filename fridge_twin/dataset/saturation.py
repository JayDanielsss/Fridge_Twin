"""Saturated readings: a channel at its sensor's limit, where the true value is at or beyond it (CONTEXT.md).

One bool column per channel and side, `lbl__sat_<channel>_<side>`. The dataset only marks them; each twin
decides how to treat them (censored loss, masking, the Fridge/1000 hand-over), Jay, 2026-12-13.

Limits, measured on L06-L08 1-minute means (1-minute means just below a limit are partly-saturated minutes,
so each limit sits a little under the pinned value):

    obs__nose_lhe_pct            >= 100 %        top of the probe (56 % of train fit minutes)
                                 <= 0 %          at or below the probe's bottom (floor -5.005 %)
    obs__fridge_100_torr         >= 125.0 Torr   MKS 670 100 Torr head pins at 125.234 (38 %)
    obs__separator_return_torr   >= 824.9 Torr   MaxiGauge pins at 825.068 (12 %)
    obs__magret_bypass_return_slm >= 443.6 slm   flowmeter full scale 443.74 (2.5 %)
    ctx__magnet_return_torr      >= 824.9 Torr   MaxiGauge pins at 825.068 (13 %; replayed context)
"""

from __future__ import annotations

import pandas as pd

from .adapter import FRIDGE_100_SATURATION_TORR

# column -> [(side, limit)]; "high" means at or above the limit, "low" at or below it
SATURATION: dict[str, list[tuple[str, float]]] = {
    "obs__nose_lhe_pct": [("high", 100.0), ("low", 0.0)],
    "obs__fridge_100_torr": [("high", FRIDGE_100_SATURATION_TORR)],
    "obs__separator_return_torr": [("high", 824.9)],
    "obs__magret_bypass_return_slm": [("high", 443.6)],
    "ctx__magnet_return_torr": [("high", 824.9)],
}


def flag_column(column: str, side: str) -> str:
    return f"lbl__sat_{column.split('__', 1)[1]}_{side}"


def saturated(frame: pd.DataFrame) -> pd.DataFrame:
    """Bool flags per channel and side; False where the reading is missing or the channel is absent."""
    out = pd.DataFrame(index=frame.index)
    for column, limits in SATURATION.items():
        v = frame[column] if column in frame else pd.Series(float("nan"), index=frame.index)
        for side, limit in limits:
            hit = v >= limit if side == "high" else v <= limit
            out[flag_column(column, side)] = hit.fillna(False).astype(bool)
    return out
