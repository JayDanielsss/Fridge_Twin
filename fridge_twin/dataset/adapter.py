"""Data-source adapter for the episode dataset.

The dataset builder only talks to a `Source`: a channel catalogue (`ChannelSpec`) plus loaders for the
raw 1-minute frame of a load, the context tables and the #1 labels. `SpinQuest2024` reads the sibling Data_Analaysis
store (read-only). A second facility (the UVA test loop) gets its own `Source` with the same columns.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import pandas as pd

from .. import sources as S

# Fridge/100 (MKS 670, 100 Torr head) pins at 125.23 Torr in L06-L08: at or above this it is saturated.
FRIDGE_100_SATURATION_TORR = 125.0
# Fridge pressure is read from Fridge/100 below this (finer resolution, well inside its range), else Fridge/1000.
FRIDGE_100_SWITCH_TORR = 100.0

GROUPS = ("act", "ctx", "obs", "der", "phys", "lbl")   # der: derived from obs channels, never an observation


@dataclass(frozen=True)
class ChannelSpec:
    column: str
    group: str
    unit: str
    source: str  # store channel id, or "derived:...", "study:...", "labels:..."
    description: str


def _c(column: str, unit: str, source: str, description: str) -> ChannelSpec:
    return ChannelSpec(column, column.split("__")[0], unit, source, description)


LS1, LS2 = "lakeshore218/01:", "lakeshore218/02:"
RAW_CHANNELS: list[ChannelSpec] = [
    # actions (measured positions and commands)
    _c("act__rv_pos_turns", "turn", "fridge_valve/record:RV Pot", "run valve position (pot)"),
    _c("act__bv_pos_turns", "turn", "fridge_valve/record:BV Pot", "bypass valve position (pot)"),
    _c("act__rv_cmd_turns", "turn", "fridge_valve/record:Run Valve", "run valve commanded position"),
    _c("act__bv_cmd_turns", "turn", "fridge_valve/record:Bypass Valve", "bypass valve commanded position"),
    _c("act__gvb_pos_turns", "turn", "GVBypass/record:GVBypass Opening", "GV bypass opening"),
    # replayed context
    _c("ctx__magnet_lhe_l", "L", "MagnetPS/level:Magnet LHe Liter", "magnet LHe volume"),
    _c("ctx__magnet_lhe_pct", "%", "MagnetPS/level:Magnet LHe Level", "magnet LHe level"),
    _c("ctx__magnet_return_torr", "Torr", "MaxiGauge/record:Magnet Return",
       "magnet return pressure (stands in for magnet pressure)"),
    _c("ctx__magret_pct", "%", "MagRetBypass/record:MagRetBypass Opening", "MagRet bypass opening"),
    # candidate observations: fridge pressures and level
    _c("obs__fridge_1000_torr", "Torr", "mks670/p1000:Fridge/1000", "fridge pressure, 1000 Torr gauge"),
    _c("obs__fridge_100_torr", "Torr", "mks670/p0100:Fridge/100", f"fridge pressure, 100 Torr gauge (saturates at {FRIDGE_100_SATURATION_TORR:g})"),
    _c("obs__he3_probe_torr", "Torr", "mks670/he3:He3 Probe", "He3 probe pressure"),
    _c("obs__nose_lhe_pct", "%", "fridge_valve/record:Nose LHe Level", "nose LHe level probe"),
    *[_c(f"obs__{n.lower().replace('-', '_').replace(' ', '_')}_ohm", "ohm", LS1 + n, f"{n} resistor")
      for n in ("Baffle Top", "Baffle Bottom", "Separator Top", "Separator Bottom", "Heat-Ex Top",
                "Heat-Ex Bottom", "Ann-Plate Bar", "Ann-Plate Top")],
    *[_c(f"obs__insert_{i}_ohm", "ohm", f"{LS2}Insert {i}", f"insert resistor {i}") for i in range(1, 9)],
    # flows and return pressures
    _c("obs__magnet_return_slm", "slm", "thcd400/record:Magnet Return", "magnet return flow"),
    _c("obs__separator_return_slm", "slm", "thcd400/record:Separator Return", "separator return flow"),
    _c("obs__main_return_slm", "slm", "thcd400/record:Main Return", "main return flow"),
    _c("obs__magret_bypass_return_slm", "slm", "thcd400/record:MagRetBypass Return", "MagRet bypass return flow"),
    _c("obs__return_manifold_psi", "psi", "MKS946/record:Return Manifold", "return manifold pressure"),
    _c("obs__main_return_1_psi", "psi", "MKS946/record:Main Return #1", "main return #1 pressure"),
    _c("obs__main_return_2_psi", "psi", "MaxiGauge/record:Main Return #2", "main return #2 pressure"),
    _c("obs__roots_top_torr", "Torr", "MaxiGauge/record:Roots-Pump Top", "roots pump top pressure"),
    _c("obs__roots_middle_torr", "Torr", "MaxiGauge/record:Roots-Pump Middle", "roots pump middle pressure"),
    _c("obs__separator_return_torr", "Torr", "MaxiGauge/record:Separator Return", "separator return pressure"),
    _c("obs__ivc_torr", "Torr", "TPG361/record:IVC", "IVC vacuum"),
    # physics observables (not agent observations in phase 1)
    _c("phys__cernox7_k", "K", "lakeshore218/02cernox:Cernox 7", "target temperature, Cernox 7"),
    _c("phys__cernox8_k", "K", "lakeshore218/02cernox:Cernox 8", "target temperature, Cernox 8"),
    _c("phys__polarization_pct", "%", "pol/Polarization", "NMR polarization"),
    _c("phys__accumulated_dose", "a.u.", "pol/Accumulated Dose", "accumulated dose counter (units not recorded)"),
    _c("phys__splitter_temp", "?", "pol/Splitter Temperature", "microwave splitter temperature"),
    _c("phys__waveguide_temp", "?", "pol/Waveguide Temperature", "microwave waveguide temperature"),
    _c("phys__eio_body_temp", "?", "pol/EIO Body Temperature", "EIO body temperature"),
]

# sensors that exist only on the production insert: NaN when the calibration insert is in
INSERT_CHANNELS: tuple[str, ...] = tuple(f"obs__insert_{i}_ohm" for i in range(1, 9))
PRODUCTION_INSERT_ONLY = ["phys__cernox7_k", "phys__cernox8_k", *INSERT_CHANNELS]


# The span te_periods.csv was checked over against the logbook RAG: L06 start to L08 end
# (timeline/target_loads.csv). Outside it, TE periods come from the sibling timeline.
CONFIRMED_TE_SPAN = (S.central("2024-06-05 15:21"), S.central("2024-07-08 14:04"))


def confirmed_te_periods() -> pd.DataFrame:
    df = pd.read_csv(Path(__file__).with_name("te_periods.csv"))
    df["start"], df["end"] = df.start.map(S.central), df.end.map(S.central)
    return df


class Source(Protocol):
    def loads(self, ids: list[str]) -> pd.DataFrame: ...          # load_id, start, end, insert, top_cup
    def raw(self, load: pd.Series) -> pd.DataFrame: ...           # RAW_CHANNELS columns, load minutes
    def pump_states(self) -> pd.Series: ...
    def separator_setpoints(self) -> pd.Series: ...
    def magnet_fills(self) -> pd.DataFrame: ...
    def te_periods(self) -> pd.DataFrame: ...
    def labels(self, ids: list[str]): ...                        # #1 labels (labels.pipeline.Labels) for loads


class SpinQuest2024:
    """The 2024 SpinQuest fridge, from the sibling Data_Analaysis store."""

    def __init__(self, root: Path, cache_dir: Path | None = None, review: pd.DataFrame | None = None):
        self.root = root
        self.cache_dir = cache_dir   # logbook export cache for the labels
        self.review = review         # the human label review (review.csv, apply_review.load_review), or None for raw labels

    def labels(self, ids: list[str]):
        from ..labels.pipeline import build
        return build(self.root, loads=list(ids), cache_dir=self.cache_dir, review=self.review)

    def loads(self, ids: list[str]) -> pd.DataFrame:
        ld = S.target_loads(self.root, list(ids))
        return ld.set_index("load_id").loc[list(ids)].reset_index()

    def raw(self, load: pd.Series) -> pd.DataFrame:
        parts = []
        for kind in ("cryo", "pol"):
            chans = {c.source: c.column for c in RAW_CHANNELS if (c.source.split("/")[0] == "pol") == (kind == "pol")}
            parts.append(S.minute_frame(self.root, load.start, load.end, chans, kind=kind, missing_ok=kind != "cryo"))
        f = pd.concat(parts, axis=1)[[c.column for c in RAW_CHANNELS]]
        if str(load.get("insert", "")).startswith("calibration"):
            f[PRODUCTION_INSERT_ONLY] = float("nan")
        return f

    def pump_states(self) -> pd.Series:
        return S.pump_states(self.root)

    def separator_setpoints(self) -> pd.Series:
        return S.separator_setpoints(self.root)

    def magnet_fills(self) -> pd.DataFrame:
        return S.magnet_fills(self.root)

    def te_periods(self) -> pd.DataFrame:
        """TE holds: the logbook-confirmed list (`te_periods.csv`, checked against the ELOG RAG) inside its
        span, the sibling timeline outside it. The timeline's 'inferred' TE windows assume 1 h and some are
        hours off (Jun 12, Jul 1, Jul 2); its Jun 26 window was a T1/hold at 100 Torr, and the Jun 26 TE
        could not be placed, so it is left out."""
        cur = confirmed_te_periods()
        tl = S.te_periods(self.root)
        outside = (tl.end < CONFIRMED_TE_SPAN[0]) | (tl.start > CONFIRMED_TE_SPAN[1])
        return pd.concat([tl[outside], cur], ignore_index=True).sort_values("start").reset_index(drop=True)
