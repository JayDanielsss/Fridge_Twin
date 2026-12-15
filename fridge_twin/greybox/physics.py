"""The grey-box physics core (#37): separator supply, valve flow, bath energy and pumping, per 5 s sub-step.

    magnet -U-tube-> separator -> lower HX -> run valve (NV3) -> nose
                         \\-----> bypass valve (NV2) ----------> nose     (skips the HX)

States (spec *States* 1-4; the baffle and wall nodes come with #38/#39):
- `m_sep`: separator liquid (kg), in [0, sep_max_kg]. Fed continuously from the magnet (regulated supply: inflow =
  pump-flow mass / x, of which 1 - x stays liquid; cut back at the cap so the separator only replaces what boils and
  drains), drained by the two valves.
- `m_col`: fridge column liquid (kg). The volume V_col = m_col / rho_l(T_bath) is derived, so the liquid expands as the
  bath warms (He I is ~14 % lighter at 4.2 K than He II); mass is the conserved quantity.
- `t_bath`: bath temperature (K). Wet: P_fridge = P_sat(T_bath) (quasi-static), with
  C dT/dt = Q_leak + sum m_in (h_in - h_l) - L m_pumped (enthalpy balance; vapour holdup neglected).
- `m_gas`: fridge gas (kg), only while the column is dry: an ideal gas pumped out of the gas volume. Its temperature
  is the last bath temperature until the wall node (#39) supplies T_wall.
- `f_sep`: the separator pump flow (slm), a first-order lag on the set point.

All flows are >= 0 by construction; every kilogram is booked (magnet out = separator + column + dry gas changes +
gas pumped through Main Return and Separator Return), which tests/test_greybox_physics.py checks.

Each subsystem is a small function so later sub-issues (#38-#42) can replace or wrap one piece.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

from . import column, helium
from .params import VALVE_KNOTS_TURNS, GreyBoxParams

G = 9.80665
IN_M = 0.0254
PA = helium.PA_PER_TORR


@dataclass
class State:
    m_sep: float          # kg
    m_col: float          # kg
    t_bath: float         # K
    m_gas: float          # kg (dry column only)
    f_sep: float          # slm


@dataclass(frozen=True)
class Drive:
    """What drives one minute: valve positions at its start and end (turns; linear in between), the separator set
    point (slm), the replayed magnet-return pressure (Torr) and whether the pump stack runs."""
    rv0: float
    rv1: float
    bv0: float
    bv1: float
    gvb0: float
    gvb1: float
    separator_slm: float
    magnet_return_torr: float
    pump_on: bool = True


@dataclass
class MinuteResult:
    state: State
    p_sub_torr: list           # fridge pressure at the end of each sub-step
    v_sub_l: list              # column volume at the end of each sub-step
    main_return_slm: float     # minute means
    separator_return_slm: float
    q_leak_w: float
    s_eff_lmin: float
    valve_dp_torr: float
    magnet_out_kg: float       # minute totals
    main_pumped_kg: float
    separator_gas_kg: float
    run_kg: float
    bypass_kg: float

    @property
    def p_end_torr(self) -> float:
        return self.p_sub_torr[-1]

    @property
    def p_mean_torr(self) -> float:
        return sum(self.p_sub_torr) / len(self.p_sub_torr)

    @property
    def v_col_l(self) -> float:
        return self.v_sub_l[-1]


# ------------------------------------------------------------------ small pieces


def is_wet(s: State, p: GreyBoxParams) -> bool:
    return s.m_col > p.wet_threshold_kg


def column_volume_l(s: State) -> float:
    return s.m_col / helium.rho_l(s.t_bath) * 1000.0


def dry_pressure_torr(m_gas: float, t_gas: float, p: GreyBoxParams) -> float:
    return m_gas * helium.R_GAS * t_gas / (helium.M_HE * p.fridge_gas_volume_l * 1e-3) / PA


def fridge_pressure_torr(s: State, p: GreyBoxParams) -> float:
    """P_sat(T_bath) when wet, the dry gas pressure otherwise."""
    return helium.p_sat_torr(s.t_bath) if is_wet(s, p) else dry_pressure_torr(s.m_gas, s.t_bath, p)


def nose_pct(v_col_l: float, p: GreyBoxParams) -> float:
    """Nose level probe: linear in V_col between the probe's bottom and top, clipped to 0-100 %."""
    f = (v_col_l - p.probe_bottom_l) / (p.probe_top_l - p.probe_bottom_l)
    return 100.0 * min(max(f, 0.0), 1.0)


def valve_cv_m2(theta: float, curve: tuple) -> float:
    """C_v(theta), piecewise linear on the fixed knots (monotone, zero below the crack)."""
    k = VALVE_KNOTS_TURNS
    if theta <= k[0]:
        return curve[0]
    if theta >= k[-1]:
        return curve[-1]
    i = int(theta / (k[1] - k[0]))                       # uniform knots
    f = (theta - k[i]) / (k[i + 1] - k[i])
    return curve[i] + f * (curve[i + 1] - curve[i])


def gvb_conductance_lmin(theta: float, p_torr: float, p: GreyBoxParams) -> float:
    """GV-bypass conductance (L/min at pump temperature): log-interpolated in theta, times (1 + P/p_visc)."""
    k, c = p.gvb_knots_turns, p.gvb_cond_lmin
    if theta <= k[0]:
        c0 = c[0]
    elif theta >= k[-1]:
        c0 = c[-1]
    else:
        i = 0
        while k[i + 1] < theta:
            i += 1
        f = (theta - k[i]) / (k[i + 1] - k[i])
        c0 = math.exp(math.log(c[i]) + f * (math.log(c[i + 1]) - math.log(c[i])))
    return c0 * (1.0 + max(p_torr, 0.0) / p.gvb_p_visc_torr)


def pumping_speed_m3s(theta: float, p_torr: float, pump_on: bool, p: GreyBoxParams) -> float:
    """S_eff = 1 / (1/C_gvb + 1/S_backing) (boosters off, gate valve closed); 0 with the pump stack off."""
    if not pump_on:
        return 0.0
    c = gvb_conductance_lmin(theta, p_torr, p) / 60000.0
    s_b = p.s_backing_m3h / 3600.0
    return 1.0 / (1.0 / c + 1.0 / s_b)


def pumped_kg_s(p_torr: float, theta: float, pump_on: bool, p: GreyBoxParams) -> float:
    return pumping_speed_m3s(theta, p_torr, pump_on, p) * helium.gas_density_kg_m3(p_torr, p.pump_gas_temp_k)


def slm(kg_s: float) -> float:
    return kg_s * 1000.0 * 60.0 / helium.RHO_STP_G_L


def separator_pump_flow(f_sep: float, setpoint_slm: float, dt: float, p: GreyBoxParams) -> float:
    """First-order lag toward the set point (plus the flowmeter offset when running)."""
    target = setpoint_slm + p.sep_flow_offset_slm if setpoint_slm > 0 else 0.0
    return target + (f_sep - target) * math.exp(-dt / p.sep_lag_s)


def valve_drop_pa(p_magnet_torr: float, p_fridge_torr: float, v_col_l: float, p: GreyBoxParams) -> float:
    """dP across the valves: separator liquid side (magnet return - delta_U) - fridge + liquid head (clipped >= 0)."""
    rho = helium.rho_l(p.sep_temp_k)
    head = rho * G * (p.sep_liquid_height_in - column.height_in(v_col_l)) * IN_M
    return max((p_magnet_torr - p.du_torr - p_fridge_torr) * PA + head, 0.0)


def arriving_enthalpy_j_kg(t_arr: float, p_liquid_pa: float) -> float:
    """Enthalpy of the (subcooled, compressed) liquid reaching the valve; throttling keeps it. h_sat(T) + v (P - P_sat)."""
    over = max(p_liquid_pa - helium.p_sat_torr(t_arr) * PA, 0.0)
    return helium.h_l(t_arr) * 1000.0 + over / helium.rho_l(t_arr)


def heat_leak_w(v_col_l: float, p: GreyBoxParams) -> float:
    return p.q0_w + p.q1_w * max(0.0, 1.0 - v_col_l / p.v_full_l)


# ------------------------------------------------------------------ the sub-step


@dataclass
class _Acc:
    magnet: float = 0.0
    main: float = 0.0
    sep_gas: float = 0.0
    run: float = 0.0
    byp: float = 0.0
    q: float = 0.0
    s_eff: float = 0.0
    dp: float = 0.0
    f_sep: float = 0.0


def substep(s: State, th_rv: float, th_bv: float, th_gvb: float, d: Drive, dt: float, p: GreyBoxParams,
            acc: _Acc) -> float:
    """Advance `s` in place by `dt` seconds; returns the fridge pressure (Torr) at the end."""
    # separator pump: the gas it pumps leaves through Separator Return
    s.f_sep = separator_pump_flow(s.f_sep, d.separator_slm, dt, p)
    gas = s.f_sep * helium.RHO_STP_G_L / 60.0 / 1000.0                   # kg/s
    x = p.vapour_fraction
    liquid_nominal = gas * (1.0 - x) / x

    wet = is_wet(s, p)
    p_fridge = fridge_pressure_torr(s, p)
    rho_c = helium.rho_l(s.t_bath)
    v_col = s.m_col / rho_c * 1000.0

    # valves: desired flows, then limited by the separator's liquid and the room left in the shell
    dp = valve_drop_pa(d.magnet_return_torr, p_fridge, v_col, p)
    m_rv = m_bv = 0.0
    if dp > 0.0:
        q = math.sqrt(helium.rho_l(p.sep_temp_k) * dp)
        m_rv, m_bv = valve_cv_m2(th_rv, p.rv_cv_m2) * q, valve_cv_m2(th_bv, p.bv_cv_m2) * q
    out = m_rv + m_bv
    limit = min(s.m_sep / dt + liquid_nominal, max((column.V_MAX_L * 1e-3 * rho_c - s.m_col) / dt, 0.0))
    if out > limit:
        k = limit / out
        m_rv, m_bv, out = m_rv * k, m_bv * k, limit

    # separator: regulated supply, cut back at the cap
    m_sep = s.m_sep + (liquid_nominal - out) * dt
    if m_sep > p.sep_max_kg:
        liquid_in = (p.sep_max_kg - s.m_sep) / dt + out
        m_sep = p.sep_max_kg
    else:
        liquid_in = liquid_nominal
    s.m_sep = max(m_sep, 0.0)
    magnet = gas + liquid_in

    # column and bath
    pumped = _column(s, m_rv, m_bv, th_gvb, d, dt, p, wet, v_col)

    acc.magnet += magnet * dt
    acc.sep_gas += gas * dt
    acc.main += pumped
    acc.run += m_rv * dt
    acc.byp += m_bv * dt
    acc.q += heat_leak_w(v_col, p) * dt
    acc.dp += dp * dt
    acc.f_sep += s.f_sep * dt
    p_end = fridge_pressure_torr(s, p)
    acc.s_eff += pumping_speed_m3s(th_gvb, p_end, d.pump_on, p) * 60000.0 * dt
    return p_end


def _column(s: State, m_rv: float, m_bv: float, th_gvb: float, d: Drive, dt: float, p: GreyBoxParams,
            wet: bool, v_col: float) -> float:
    """Update the column liquid, bath temperature and dry gas; return the mass pumped (kg) in the sub-step."""
    arriving = (m_rv + m_bv) * dt
    if not wet:
        if arriving > 0.0:                                 # liquid lands: the gas condenses into it, wet again
            s.m_col += arriving + s.m_gas
            s.m_gas = 0.0
            return 0.0
        t_gas = s.t_bath                                   # placeholder for T_wall (#39)
        p_gas = dry_pressure_torr(s.m_gas, t_gas, p)
        rate = pumping_speed_m3s(th_gvb, p_gas, d.pump_on, p) * t_gas / (p.fridge_gas_volume_l * 1e-3 *
                                                                        p.pump_gas_temp_k)
        m_new = s.m_gas * math.exp(-rate * dt)
        pumped = s.m_gas - m_new
        s.m_gas = m_new
        return pumped

    t = s.t_bath
    p_liq = (d.magnet_return_torr - p.du_torr) * PA
    t_rv = p.sep_temp_k - p.hx_effectiveness * (p.sep_temp_k - t)
    h_rv = arriving_enthalpy_j_kg(t_rv, p_liq) if m_rv > 0 else 0.0
    h_bv = arriving_enthalpy_j_kg(p.sep_temp_k, p_liq) if m_bv > 0 else 0.0

    def mp(tk: float) -> float:
        return pumped_kg_s(helium.p_sat_torr(tk), th_gvb, d.pump_on, p)

    hl = helium.h_l(t) * 1000.0
    lat = helium.latent(t) * 1000.0
    c = s.m_col * helium.c_l(t) * 1000.0 + p.bath_c_min_j_per_k
    m0 = mp(t)
    f = (heat_leak_w(v_col, p) + m_rv * (h_rv - hl) + m_bv * (h_bv - hl) - m0 * lat) / c
    dmp = (mp(t + 1e-3) - m0) / 1e-3
    fprime = -(dmp * lat + (m_rv + m_bv) * helium.c_l(t) * 1000.0) / c
    t_new = t + dt * f / (1.0 - dt * fprime)              # linearly implicit Euler: stable for the stiff pumping
    s.t_bath = min(max(t_new, 1.0), 5.0)

    pumped = mp(s.t_bath) * dt
    m_col = s.m_col + arriving - pumped
    if m_col > p.wet_threshold_kg:
        s.m_col = m_col
        return pumped
    # the column runs dry: what is left boils off; the vapour holdup at this moment is the last liquid's
    available = s.m_col + arriving
    p_sat = helium.p_sat_torr(s.t_bath)
    holdup = min(p_sat * PA * p.fridge_gas_volume_l * 1e-3 * helium.M_HE / (helium.R_GAS * s.t_bath), available)
    s.m_col = 0.0
    s.m_gas += holdup
    return available - holdup


def advance_minute(state: State, d: Drive, p: GreyBoxParams) -> MinuteResult:
    """One environment step: 60 s of sub-steps with the valves moving linearly from start to end positions."""
    s = replace(state)
    n = int(round(60.0 / p.substep_s))
    dt = 60.0 / n
    acc = _Acc()
    p_sub, v_sub = [], []
    for k in range(n):
        f = (k + 0.5) / n
        p_sub.append(substep(s, d.rv0 + f * (d.rv1 - d.rv0), d.bv0 + f * (d.bv1 - d.bv0),
                             d.gvb0 + f * (d.gvb1 - d.gvb0), d, dt, p, acc))
        v_sub.append(column_volume_l(s))
    return MinuteResult(state=s, p_sub_torr=p_sub, v_sub_l=v_sub, main_return_slm=slm(acc.main / 60.0),
                        separator_return_slm=acc.f_sep / 60.0, q_leak_w=acc.q / 60.0, s_eff_lmin=acc.s_eff / 60.0,
                        valve_dp_torr=acc.dp / 60.0 / PA, magnet_out_kg=acc.magnet, main_pumped_kg=acc.main,
                        separator_gas_kg=acc.sep_gas, run_kg=acc.run, bypass_kg=acc.byp)
