"""`GreyBoxBackend`: the grey-box twin behind the environment's `TwinBackend` interface (#37 tracer).

`reset(episode)` sets the physics state from the first recorded minute (Reset rules of the #6 design) and returns
that minute's observations; `step` advances the physics one minute and returns 1-min means. Channels the physics
does not model yet return the recorded minute (`PLACEHOLDER_CHANNELS`, emptied by #38-#40); `REPLAYED_CHANNELS`
are context nothing in the fridge changes in phase 1 and stay recorded.
"""

from __future__ import annotations

import math
from pathlib import Path

from ..dataset.vapour import T_MAX, T_MIN, its90_t
from ..env.backend import StepInput, StepOutput
from ..dataset.adapter import FRIDGE_100_SWITCH_TORR
from ..env.core import fridge_pressure_torr as recorded_fridge_pressure
from ..env.episodes import OBS_CHANNELS, Episode
from ..labels.wet import HX_BOT_THRESHOLD
from . import column, helium, wall
from .manifold import ReturnSide, magnet_side_flow_slm
from .params import GreyBoxParams, load_params
from .physics import Drive, State, advance_minute, column_volume_l, nose_pct
from .resistors import SENSORS, ResistorModel, advance as advance_thermometers, load_model, reset_thermometers

# What the physics computes now.
PHYSICS_CHANNELS = (
    "act__rv_pos_turns", "act__bv_pos_turns", "act__gvb_pos_turns",       # minute means of the commanded motion
    "obs__nose_lhe_pct", "obs__fridge_1000_torr", "obs__fridge_100_torr",
    "obs__separator_return_slm", "obs__main_return_slm",
    "obs__separator_return_torr", "obs__return_manifold_psi", "obs__main_return_1_psi",   # #40 return side
    *(s.channel for s in SENSORS),                                      # #38 level resistors (resistors.py)
)
# Recorded value of the minute until a later sub-issue models them: none left after #38 and #40.
PLACEHOLDER_CHANNELS: tuple[str, ...] = ()
# Replayed context: nothing the fridge does changes them in phase 1 (design: *Replayed context channels*).
REPLAYED_CHANNELS = ("obs__magnet_return_slm", "obs__magret_bypass_return_slm", "obs__ivc_torr")

FRIDGE_100_PIN_TORR = 125.234      # the value Fridge/100 pins at in L06-L08 (dataset.adapter marks >= 125 saturated)
HEATEX_TOP_WET_OHM = 1400.0        # labels Params.wet_ohm (Heat-Ex Top has no temperature table, ADR-0006)
MAGNET_RETURN_FALLBACK_TORR = 781.6  # train median of ctx__magnet_return_torr, for gaps before any reading
DEFAULT_T_BATH_K = 1.6             # when the first minute's fridge pressure is missing
SLM_KG_S = helium.RHO_STP_G_L / 60.0 / 1000.0   # kg/s per slm


def wet_threshold_ohm(t_bath: float) -> float:
    """ADR-0006 wet threshold (Heat-Ex Bottom table, linear in T, flat beyond), used for Ann-Plate Top too."""
    ts, rs = HX_BOT_THRESHOLD.index.to_numpy(float), HX_BOT_THRESHOLD.to_numpy(float)
    if t_bath <= ts[0]:
        return float(rs[0])
    if t_bath >= ts[-1]:
        return float(rs[-1])
    for i in range(len(ts) - 1):
        if t_bath <= ts[i + 1]:
            return float(rs[i] + (t_bath - ts[i]) / (ts[i + 1] - ts[i]) * (rs[i + 1] - rs[i]))
    return float(rs[-1])


def reset_column_l(obs: dict[str, float], t_bath: float, p: GreyBoxParams) -> float:
    """Column volume from the first minute: from the nose % below 100 %; at 100 % the Confluence volume of the
    highest wet resistor (Ann-Plate Top, Heat-Ex Bottom, Heat-Ex Top), at least the probe top. The column is one
    connected liquid, so a resistor only counts while every one below it is wet too: a lone Heat-Ex Top reading over
    its threshold (E012 starts at 1401.6 ohm with Heat-Ex Bottom dry) is a warm spike, not liquid. Separator and Baffle
    sensors are not used: they cool on every cold fill without liquid (#5)."""
    nose = obs.get("obs__nose_lhe_pct", math.nan)
    if not math.isnan(nose) and nose < 100.0:
        return p.probe_bottom_l + max(nose, 0.0) / 100.0 * (p.probe_top_l - p.probe_bottom_l)
    v = p.probe_top_l
    thr = wet_threshold_ohm(t_bath)
    for name, ch, limit in (("ann_plate_top", "obs__ann_plate_top_ohm", thr),
                            ("heat_ex_bottom", "obs__heat_ex_bottom_ohm", thr),
                            ("heat_ex_top", "obs__heat_ex_top_ohm", HEATEX_TOP_WET_OHM)):
        r = obs.get(ch, math.nan)
        if math.isnan(r) or r < limit:
            break
        v = max(v, column.MARK_VOLUME_L[name])
    return v


def true_pressure_torr(obs: dict[str, float], p: GreyBoxParams) -> float:
    """The recorded fridge pressure with Fridge/100's zero offset taken off (the twin adds it back to that channel)."""
    p100 = obs.get("obs__fridge_100_torr", math.nan)
    if not math.isnan(p100) and p100 < FRIDGE_100_SWITCH_TORR:
        return max(p100 - p.fridge_100_offset_torr, 0.0)
    return recorded_fridge_pressure(obs)


def _nan0(v) -> float:
    return 0.0 if v is None or math.isnan(v) else float(v)


class GreyBoxBackend:
    name = "greybox"

    def __init__(self, params: GreyBoxParams | None = None, params_path: Path | None = None,
                 resistors: ResistorModel | None = None, resistors_path: Path | None = None):
        """`params` wins; else `params_path` (default outputs/greybox/params.json) if it exists; else the priors.
        Likewise `resistors`, else `resistors_path` (default outputs/greybox/resistor_curves.csv), else the
        built-in curves."""
        self.params = params if params is not None else load_params(params_path)
        self.resistors = resistors if resistors is not None else load_model(resistors_path)
        self.thermometers = None
        self.episode: Episode | None = None
        self.state: State | None = None
        self.valves: dict[str, float] = {}
        self.last_magnet_torr = MAGNET_RETURN_FALLBACK_TORR
        self.returns = ReturnSide(self.params)

    @property
    def v_col_l(self) -> float:
        return column_volume_l(self.state)

    def reset(self, episode: Episode) -> dict[str, float]:
        p = self.params
        self.episode = episode
        obs = episode.obs_at(0)
        pf = true_pressure_torr(obs, p)
        t = float(its90_t(pf))
        if math.isnan(t):
            t = DEFAULT_T_BATH_K if math.isnan(pf) else (T_MAX if pf > 100.0 else T_MIN)
        v = reset_column_l(obs, t, p)
        m_col = v * 1e-3 * helium.rho_l(t)
        t_wall = t                                        # wet: the wall sits in the bath (#39)
        m_gas = wall.holdup_kg(helium.p_sat_torr(t), t, p)  # the vapour above it
        if m_col <= p.wet_threshold_kg:                   # dry nose: the wall from Ann-Plate Top's dry curve, the
            m_col = 0.0                                   # fridge gas at the recorded pressure and T_wall
            t_apt = wall.ann_plate_top_dry_t_k(obs.get("obs__ann_plate_top_ohm", math.nan))
            t_wall = t if math.isnan(t_apt) else t_apt
            m_gas = wall.holdup_kg(_nan0(pf), t_wall, p)
        self.state = State(m_sep=p.sep_max_kg, m_col=m_col, t_bath=t, m_gas=m_gas,
                           f_sep=_nan0(obs.get("obs__separator_return_slm")), t_wall=t_wall)
        self.valves = {"rv": _nan0(obs.get("act__rv_pos_turns")), "bv": _nan0(obs.get("act__bv_pos_turns")),
                       "gvb": _nan0(obs.get("act__gvb_pos_turns"))}
        self.thermometers = reset_thermometers(obs, t, v, _nan0(obs.get("obs__main_return_slm")) * SLM_KG_S,
                                               self.state.f_sep * SLM_KG_S, self.resistors, t_wall=t_wall,
                                               t_exhaust=t if m_col > p.wet_threshold_kg else t_wall)   # #39
        mag = episode.context_at(0)["magnet_return_torr"]
        self.last_magnet_torr = MAGNET_RETURN_FALLBACK_TORR if math.isnan(mag) else mag
        self.returns.reset(obs, magnet_side_flow_slm(episode.frame, p))     # flow above the bypass meter's scale
        return obs

    def step(self, inp: StepInput) -> StepOutput:
        if self.episode is None:
            raise RuntimeError("reset() first")
        p, ctx, v0, v1 = self.params, inp.context, self.valves, inp.valves_end
        mag = ctx.get("magnet_return_torr", math.nan)
        if math.isnan(mag):                               # gap: hold the last known magnet pressure
            mag = self.last_magnet_torr
        self.last_magnet_torr = mag
        pump_off = ctx.get("pump_off", 0.0)
        d = Drive(rv0=v0["rv"], rv1=v1["rv"], bv0=v0["bv"], bv1=v1["bv"], gvb0=v0["gvb"], gvb1=v1["gvb"],
                  separator_slm=float(inp.separator_slm), magnet_return_torr=mag,
                  pump_on=not (pump_off == 1.0))
        r = advance_minute(self.state, d, p)
        self.state, self.valves = r.state, dict(v1)

        recorded = self.episode.obs_at(inp.step)
        obs = {c: recorded[c] for c in PLACEHOLDER_CHANNELS + REPLAYED_CHANNELS}
        n = len(r.p_sub_torr)
        obs.update({
            "act__rv_pos_turns": inp.valves_mean["rv"], "act__bv_pos_turns": inp.valves_mean["bv"],
            "act__gvb_pos_turns": inp.valves_mean["gvb"],
            "obs__nose_lhe_pct": sum(nose_pct(v, p) for v in r.v_sub_l) / n,
            "obs__fridge_1000_torr": r.p_mean_torr,
            "obs__fridge_100_torr": sum(min(x + p.fridge_100_offset_torr, FRIDGE_100_PIN_TORR)
                                        for x in r.p_sub_torr) / n,
            "obs__separator_return_slm": r.separator_return_slm,
            "obs__main_return_slm": r.main_return_slm + (p.main_return_offset_slm if d.pump_on else 0.0),
        })
        obs.update(self.returns.step(r.main_return_slm, r.separator_return_slm, recorded, mag, inp.step))
        s = r.state
        t_exh = s.t_bath if s.m_col > p.wet_threshold_kg else s.t_wall    # exhaust leaves the bath, or the wall
        self.thermometers, ohm = advance_thermometers(self.thermometers, r.v_sub_l, s.t_bath, r.main_pumped_kg / 60.0,
                                                      r.separator_gas_kg / 60.0, 60.0 / n, self.resistors,
                                                      t_wall=s.t_wall, t_exhaust=t_exh)   # #39
        obs.update(ohm)
        extras = {"m_sep_kg": s.m_sep, "m_col_kg": s.m_col, "v_col_l": r.v_col_l, "t_bath_k": s.t_bath,
                  "m_gas_kg": s.m_gas, "f_sep_slm": s.f_sep, "p_end_torr": r.p_end_torr,
                  "magnet_out_kg": r.magnet_out_kg, "main_pumped_kg": r.main_pumped_kg,
                  "separator_gas_kg": r.separator_gas_kg, "run_kg": r.run_kg, "bypass_kg": r.bypass_kg,
                  "q_leak_w": r.q_leak_w, "s_eff_lmin": r.s_eff_lmin, "valve_dp_torr": r.valve_dp_torr,
                  "column_height_in": column.height_in(r.v_col_l),
                  "t_wall_k": s.t_wall, "wall_boil_kg": r.wall_boil_kg, "relief_kg": r.relief_kg}   # #39
        extras.update(self.returns.extras)
        extras.update({f"t_{k}_k": v for k, v in self.thermometers.t_local.items()}, t_baf_k=self.thermometers.t_baf,
                      sat_nose_lhe_pct_high=float(obs["obs__nose_lhe_pct"] >= 100.0),     # flagged as the dataset
                      sat_nose_lhe_pct_low=float(obs["obs__nose_lhe_pct"] <= 0.0))        # does (saturation.py)
        lhe = r.magnet_out_kg / helium.RHO_DRAW_KG_M3 * 1000.0
        return StepOutput(obs={c: float(obs[c]) for c in OBS_CHANNELS}, lhe_drawn=lhe, extras=extras)
