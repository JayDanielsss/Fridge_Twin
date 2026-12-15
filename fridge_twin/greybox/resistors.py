"""The six level resistors as thermometers (#38, spec *Level resistors and nose probe*).

The resistors are Vishay RCWP ruthenium-oxide thick-film chips, 1 kOhm at room temperature; the datasheet has no
cryogenic curve. Each sensor reads `R = f(T_local)` with the RuOx (variable-range hopping) form

    ln R = a + b T^(-1/4),     anchored at 1000 Ohm at 300 K:  a = ln 1000 - b 300^(-1/4),

so one slope `b` per sensor, fitted on L06 + L07 wet minutes against the bath temperature (`fit_resistors.py`).
The anchored form fits Heat-Ex Bottom as well as a free (a, b) fit or a quadratic in ln T (residuals in
outputs/greybox/resistor_curves.csv), and it inverts in closed form. Separator Bottom is a faulty channel that reads
64-70 Ohm (ADR-0003 amendment): it gets its own (a, b), fitted against Separator Top's temperature on the same wall.

`T_local` of a sensor:
- submerged (the column at or above the sensor's mark): the bath temperature, at once;
- dry: a first-order lag (time constant `tau_s`) toward a nearby node, a gas-cooled node (baffle.py) per sensor:
  - Ann-Plate Top, Heat-Ex Bottom, Heat-Ex Top: `wall_temperature`, the wall node `T_wall` (#39) mixed with the
    nose-exhaust temperature, `(G T_wall + c_p w m_exhaust T_exhaust) / (G + c_p w m_exhaust)`: the sensor sits on
    the wall and the exhaust streams past it. The exhaust leaves the bath at T_bath while the column is wet, the wall
    at T_wall when dry. (#38 fitted G against a 300 K source standing in for the wall; with T_wall as the source,
    G, the weight and the 2-3 h lags are #41's to refit: the wall's heat capacity now carries most of that lag.)
  - Separator Top, Separator Bottom (on the separator's outside wall): conduction from the top flange, cooled with a
    fitted weight by the separator gas at the separator temperature (2.5 K) and by the nose exhaust: "separator
    mixed with the nose exhaust".
  - Baffle Top: the baffle node `T_baf` itself (its heat capacity is the lag).

`T_local` and `T_baf` live in `Thermometers`, beside the liquid physics state: nothing in the bath or pressure
balance depends on them, so the physics core is unchanged. The model's parameters load from
outputs/greybox/resistor_curves.csv when it exists, else `DEFAULT_MODEL` (the same fit, rounded, from 2026-12-14).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from pathlib import Path

from . import baffle, column
from .baffle import BaffleNode, equilibrium_of

T_ANCHOR_K = 300.0
R_ANCHOR_OHM = 1000.0
X_ANCHOR = T_ANCHOR_K ** -0.25
T_LOCAL_RANGE_K = (1.0, 400.0)       # inverted readings are clipped to this (a reading under 1000 Ohm is > 300 K)


@dataclass(frozen=True)
class Sensor:
    name: str
    node: str                        # "wall", "separator" or "baffle": what a dry sensor relaxes toward

    @property
    def channel(self) -> str:
        return f"obs__{self.name}_ohm"

    @property
    def mark_l(self) -> float:
        return column.MARK_VOLUME_L[self.name]


SENSORS = (Sensor("ann_plate_top", "wall"), Sensor("heat_ex_bottom", "wall"), Sensor("heat_ex_top", "wall"),
           Sensor("separator_bottom", "separator"), Sensor("separator_top", "separator"),
           Sensor("baffle_top", "baffle"))
SENSOR = {s.name: s for s in SENSORS}


def anchored_a(b: float) -> float:
    """The intercept that puts the curve through 1000 Ohm at 300 K."""
    return math.log(R_ANCHOR_OHM) - b * X_ANCHOR


@dataclass(frozen=True)
class SensorCurve:
    """One sensor: its thermometer curve and its dry node (unused for Baffle Top, which follows the baffle node)."""
    a: float
    b: float
    g_w_per_k: float = 0.01          # dry node: conduction from the top flange (W/K)
    w_sep: float = 0.0               # dry node: separator-gas weight in [0, 1]
    w_exhaust: float = 1.0           # dry node: nose-exhaust weight in [0, 1]
    tau_s: float = 300.0             # sensor lag toward its dry node (s); 0 = follows it at once

    def r_ohm(self, t_k: float) -> float:
        return math.exp(self.a + self.b * t_k ** -0.25)

    def t_k(self, r_ohm: float) -> float:
        """The inverse: NaN for a missing or non-positive reading, inf below the curve's high-T limit."""
        if not r_ohm > 0.0:
            return math.nan
        u = (math.log(r_ohm) - self.a) / self.b
        return u ** -4 if u > 0.0 else math.inf


@dataclass(frozen=True)
class ResistorModel:
    curves: dict = field(default_factory=dict)          # sensor name -> SensorCurve
    baffle: BaffleNode = BaffleNode()


# Fitted on train (L06 + L07) by `python -m fridge_twin.greybox resistors` on 2026-12-14, rounded. The fit writes
# outputs/greybox/resistor_curves.csv (with residuals), which the backend prefers when present;
# tests/test_greybox_resistors.py re-fits and requires a match. Per sensor: slope b, then the dry node's G (W/K),
# separator-gas weight, exhaust weight and lag (s). Separator Top and Baffle Top use the median wet slope; Separator
# Bottom has its own (a, b). The baffle node's G is ~4000x the paper's 0.1 W at 30 K prior: Baffle Top reads
# 1006-1044 Ohm, which this curve puts at ~150-250 K.
_B = {"ann_plate_top": 0.57703, "heat_ex_bottom": 0.53520, "heat_ex_top": 0.56976}
_B_POOLED = 0.56976
DEFAULT_MODEL = ResistorModel(
    curves={
        "ann_plate_top": SensorCurve(anchored_a(_B["ann_plate_top"]), _B["ann_plate_top"], 0.009611, 0.0, 1.0,
                                     10800.0),
        "heat_ex_bottom": SensorCurve(anchored_a(_B["heat_ex_bottom"]), _B["heat_ex_bottom"], 0.009234, 0.0, 1.0,
                                      7200.0),
        "heat_ex_top": SensorCurve(anchored_a(_B["heat_ex_top"]), _B["heat_ex_top"], 0.009512, 0.0, 1.0, 1800.0),
        "separator_bottom": SensorCurve(4.12626, 0.182953, 0.09020, 0.7165, 1.0, 10800.0),
        "separator_top": SensorCurve(anchored_a(_B_POOLED), _B_POOLED, 0.03726, 0.0, 1.0, 300.0),
        "baffle_top": SensorCurve(anchored_a(_B_POOLED), _B_POOLED),          # its dry node is `baffle` below
    },
    baffle=BaffleNode(g_w_per_k=1.438, w_exhaust=0.2872, c_j_per_k=1000.0))


# ------------------------------------------------------------------ thermometer state


@dataclass
class Thermometers:
    t_local: dict                    # sensor name -> K
    t_baf: float                     # baffle node (K), state 5 of the spec


def wall_temperature(t_wall: float, t_exhaust: float, exhaust_kg_s: float, c: SensorCurve) -> float:
    """A dry wall sensor's node (#39): the wall node T_wall mixed with the nose exhaust streaming past (weight G
    against c_p w m_exhaust)."""
    return equilibrium_of(c.g_w_per_k, t_wall, ((c.w_exhaust * exhaust_kg_s, t_exhaust),))[0]


def dry_node_temperature(s: Sensor, m: ResistorModel, t_bath: float, exhaust_kg_s: float, sep_kg_s: float,
                         t_baf: float, t_wall: float | None = None, t_exhaust: float | None = None) -> float:
    """The temperature a dry sensor relaxes toward (K). `t_wall` defaults to the bath (a wall in equilibrium with
    it), `t_exhaust` to the bath (the exhaust leaves a wet column at T_bath)."""
    c = m.curves[s.name]
    t_wall = t_bath if t_wall is None else t_wall
    t_exhaust = t_bath if t_exhaust is None else t_exhaust
    if s.node == "baffle":
        return t_baf
    if s.node == "wall":
        return wall_temperature(t_wall, t_exhaust, exhaust_kg_s, c)
    return equilibrium_of(c.g_w_per_k, m.baffle.t_top_k,
                          ((c.w_sep * sep_kg_s, m.baffle.t_sep_k), (c.w_exhaust * exhaust_kg_s, t_exhaust)))[0]


def _clip_t(t: float) -> float:
    return min(max(t, T_LOCAL_RANGE_K[0]), T_LOCAL_RANGE_K[1])


def reset_thermometers(obs: dict, t_bath: float, v_col_l: float, exhaust_kg_s: float, sep_kg_s: float,
                       m: ResistorModel, t_wall: float | None = None, t_exhaust: float | None = None) -> Thermometers:
    """From the first minute (spec *Reset*): submerged sensors at the bath temperature; dry ones inverted from their
    reading; T_baf inverted from Baffle Top. A missing or unusable reading starts at its dry node's equilibrium."""
    def inverted(s: Sensor) -> float:
        t = m.curves[s.name].t_k(obs.get(s.channel, math.nan))
        return _clip_t(t) if not math.isnan(t) else math.nan

    bt = SENSOR["baffle_top"]
    t_baf = t_bath if v_col_l >= bt.mark_l else inverted(bt)
    if math.isnan(t_baf):
        t_baf = baffle.equilibrium(sep_kg_s, exhaust_kg_s, t_bath, m.baffle)
    t_local = {}
    for s in SENSORS:
        if v_col_l >= s.mark_l:
            t = t_bath
        elif s.node == "baffle":
            t = t_baf
        else:
            t = inverted(s)
            if math.isnan(t):
                t = dry_node_temperature(s, m, t_bath, exhaust_kg_s, sep_kg_s, t_baf, t_wall, t_exhaust)
        t_local[s.name] = t
    return Thermometers(t_local=t_local, t_baf=t_baf)


def advance(th: Thermometers, v_sub_l: list, t_bath: float, exhaust_kg_s: float, sep_kg_s: float, dt: float,
            model: ResistorModel, t_wall: float | None = None, t_exhaust: float | None = None
            ) -> tuple[Thermometers, dict]:
    """Advance the thermometers over one minute of sub-steps (column volume per sub-step, flows, bath and wall
    temperatures for the minute); return the new state and the minute-mean reading of every sensor channel (Ohm)."""
    m, curves = model, model.curves
    t_local, t_baf = dict(th.t_local), th.t_baf
    t_exh = t_bath if t_exhaust is None else t_exhaust
    dry = {s.name: dry_node_temperature(s, m, t_bath, exhaust_kg_s, sep_kg_s, t_baf, t_wall, t_exh)
           for s in SENSORS if s.node != "baffle"}
    decay = {n: (math.exp(-dt / curves[n].tau_s) if curves[n].tau_s > 0 else 0.0) for n in dry}
    baf_mark = SENSOR["baffle_top"].mark_l
    sums = dict.fromkeys(t_local, 0.0)
    for v in v_sub_l:
        t_baf = t_bath if v >= baf_mark else baffle.step(t_baf, sep_kg_s, exhaust_kg_s, t_exh, dt, m.baffle)
        for s in SENSORS:
            n = s.name
            if v >= s.mark_l:
                t = t_bath
            elif s.node == "baffle":
                t = t_baf
            else:
                t = dry[n] + (t_local[n] - dry[n]) * decay[n]
            t_local[n] = t
            sums[n] += curves[n].r_ohm(t)
    k = len(v_sub_l)
    return Thermometers(t_local=t_local, t_baf=t_baf), {SENSOR[n].channel: x / k for n, x in sums.items()}


# ------------------------------------------------------------------ file


DEFAULT_PATH = Path(__file__).resolve().parents[2] / "outputs" / "greybox" / "resistor_curves.csv"
_COLS = ("a", "b", "g_w_per_k", "w_sep", "w_exhaust", "tau_s")


def model_rows(m: ResistorModel) -> list[dict]:
    """One row per sensor; the baffle node's G, exhaust weight and heat capacity sit on the Baffle Top row."""
    rows = []
    for s in SENSORS:
        c = m.curves[s.name]
        r = {"sensor": s.name, "channel": s.channel, "node": s.node, "form": "ln R = a + b T^-1/4"}
        r.update({k: getattr(c, k) for k in _COLS})
        if s.node == "baffle":
            r.update(g_w_per_k=m.baffle.g_w_per_k, w_sep=1.0, w_exhaust=m.baffle.w_exhaust,
                     c_j_per_k=m.baffle.c_j_per_k, tau_s=0.0)
        rows.append(r)
    return rows


def save_model(m: ResistorModel, path: Path, stats: list[dict] | None = None) -> None:
    """Write the model (plus optional per-sensor fit statistics, merged by sensor) as CSV."""
    import pandas as pd
    t = pd.DataFrame(model_rows(m))
    if stats:
        t = t.merge(pd.DataFrame(stats), on="sensor", how="left")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(path, index=False)


def load_model(path: Path | None = None) -> ResistorModel:
    """The model in `path` (default outputs/greybox/resistor_curves.csv) if it exists, else `DEFAULT_MODEL`."""
    path = Path(path) if path is not None else DEFAULT_PATH
    if not path.exists():
        return DEFAULT_MODEL
    import pandas as pd
    t = pd.read_csv(path).set_index("sensor")
    missing = sorted({s.name for s in SENSORS} - set(t.index))
    if missing:
        raise ValueError(f"{path}: no curve for {missing}")
    curves = {}
    for s in SENSORS:
        r = t.loc[s.name]
        keys = ("a", "b") if s.node == "baffle" else _COLS          # Baffle Top's node columns are the baffle's
        curves[s.name] = SensorCurve(**{k: float(r[k]) for k in keys})
    bt = t.loc["baffle_top"]
    node = replace(DEFAULT_MODEL.baffle, g_w_per_k=float(bt.g_w_per_k), w_exhaust=float(bt.w_exhaust),
                   c_j_per_k=float(bt.c_j_per_k))
    return ResistorModel(curves=curves, baffle=node)
