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
- `m_gas`: fridge gas (kg). Dry: an ideal gas at `t_wall`, fed by wall boil-off and run-valve vapour, pumped out
  (`wall.dry_gas_step`). Wet: the saturated vapour above the bath at `t_wall` (#39), so it carries over at both
  handovers and the pressure does not jump.
- `f_sep`: the separator pump flow (slm), a first-order lag on the set point.
- `t_wall`: the wall node (#39, `wall.py`): nose, HX tubing and lower shell. Cools by boiling arriving liquid and,
  weakly, by the run valve's vapour; warms by the dry-wall leak; sits in the bath when wet.

All flows are >= 0 by construction; every kilogram is booked (magnet out = separator + column + fridge gas changes +
gas pumped through Main Return and Separator Return + gas vented by the fridge relief), which
tests/test_greybox_physics.py and tests/test_greybox_wall.py check.

Each subsystem is a small function so later sub-issues (#38-#42) can replace or wrap one piece.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

from . import column, helium, wall
from ..dataset.vapour import T_MAX, T_MIN, its90_t
from .params import VALVE_KNOTS_TURNS, GreyBoxParams

G = 9.80665
IN_M = 0.0254
PA = helium.PA_PER_TORR


@dataclass
class State:
    m_sep: float          # kg
    m_col: float          # kg
    t_bath: float         # K
    m_gas: float          # kg (dry: the fridge gas; wet: the vapour above the bath)
    f_sep: float          # slm
    t_wall: float | None = None   # K (#39); None: start in equilibrium with the bath

    def __post_init__(self):
        if self.t_wall is None:
            self.t_wall = self.t_bath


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
    relief_kg: float = 0.0     # gas vented by the fridge relief (#39)
    wall_boil_kg: float = 0.0  # liquid boiled off the warm wall (#39; part of main_pumped_kg or the fridge gas)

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
    return wall.gas_pressure_torr(m_gas, t_gas, p)


def fridge_pressure_torr(s: State, p: GreyBoxParams) -> float:
    """P_sat(T_bath) when wet, the dry gas pressure (ideal gas at T_wall) otherwise."""
    return helium.p_sat_torr(s.t_bath) if is_wet(s, p) else dry_pressure_torr(s.m_gas, s.t_wall, p)


def saturation_t_k(p_torr: float) -> float:
    """its90_t clipped to the table (1.0-5.0 K)."""
    lo, hi = helium.p_sat_torr(T_MIN), helium.p_sat_torr(T_MAX)
    return float(its90_t(min(max(p_torr, lo), hi)))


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
    relief: float = 0.0
    wall_boil: float = 0.0
    leak: float = 0.0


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
    run_f, w_gas = (1.0, 0.0) if wet else wall.run_density_factor(s.t_wall, d.magnet_return_torr - p.du_torr, p)
                                                           # vapour lock on a dry, warm coil (#39)
    m_rv = m_bv = 0.0
    if dp > 0.0:
        q = math.sqrt(helium.rho_l(p.sep_temp_k) * dp)
        m_rv, m_bv = valve_cv_m2(th_rv, p.rv_cv_m2) * q * run_f, valve_cv_m2(th_bv, p.bv_cv_m2) * q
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
    pumped = _column(s, m_rv, m_bv, th_gvb, d, dt, p, wet, v_col, w_gas, acc)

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
            wet: bool, v_col: float, w_gas: float = 0.0, acc: _Acc | None = None) -> float:
    """Update the column liquid, bath temperature, wall and fridge gas; return the mass pumped (kg) in the sub-step.
    `w_gas` is the gas fraction of the run-valve flow (vapour lock, #39)."""
    acc = acc if acc is not None else _Acc()
    m_vap = m_rv * w_gas                                   # run-valve vapour (kg/s); the rest arrives as liquid
    m_rl = m_rv - m_vap
    if not wet:
        return _dry_column(s, m_rl + m_bv, m_vap, th_gvb, d, dt, p, acc)

    t = s.t_bath
    arriving = (m_rv + m_bv) * dt                          # (no run-valve vapour when wet: m_vap = 0)
    p_liq = (d.magnet_return_torr - p.du_torr) * PA
    t_rv = p.sep_temp_k - p.hx_effectiveness * (p.sep_temp_k - t)
    h_rv = arriving_enthalpy_j_kg(t_rv, p_liq) if m_rl > 0 else 0.0
    h_bv = arriving_enthalpy_j_kg(p.sep_temp_k, p_liq) if m_bv > 0 else 0.0

    def mp(tk: float) -> float:
        return pumped_kg_s(helium.p_sat_torr(tk), th_gvb, d.pump_on, p)

    hl = helium.h_l(t) * 1000.0
    lat = helium.latent(t) * 1000.0
    m0 = mp(t)
    # the wall (#39): the environmental load lands on it; the wetted share f goes straight into the liquid, the dry
    # share heats the wall node, which gives it to the liquid at the meniscus (g_bath) and to the exhaust leaving the
    # bath (a weak gas exchange). Arriving liquid boils on a wall warmer than itself; that boil-off enters the bath
    # as latent heat, so it leaves through the pumps.
    f_wet = min(column.height_in(v_col) / p.wall_wet_height_in, 1.0)
    q_env = heat_leak_w(v_col, p)
    g_exh = p.wall_gas_effectiveness * m0 * wall.CP_GAS_J_KG_K if s.t_wall > t else 0.0
    g = p.wall_g_bath_w_k + g_exh
    t_arr = t_rv if m_rl >= m_bv else p.sep_temp_k
    s.t_wall, boiled, q_g = wall.exchange(s.t_wall, t_arr, (1.0 - f_wet) * q_env, (m_rl + m_bv) * dt, dt, p, g, t)
    acc.wall_boil += boiled
    q_wall = q_g * p.wall_g_bath_w_k / g if g > 0.0 else 0.0
    # heat capacity: liquid, a floor, and the vapour holdup (warming the bath evaporates liquid into the gas volume)
    dhold = wall.holdup_kg(helium.dpsat_dt_torr(t), s.t_wall, p)
    c = s.m_col * helium.c_l(t) * 1000.0 + p.bath_c_min_j_per_k + lat * dhold
    q = (f_wet * q_env + q_wall + m_rl * (h_rv - hl) + m_bv * (h_bv - hl)
         + m_vap * wall.boil_energy_j_kg(s.t_wall, t) + boiled * lat / dt)
    f = (q - m0 * lat) / c
    dmp = (mp(t + 1e-3) - m0) / 1e-3
    fprime = -(dmp * lat + (m_rv + m_bv) * helium.c_l(t) * 1000.0) / c
    t_new = t + dt * f / (1.0 - dt * fprime)              # linearly implicit Euler: stable for the stiff pumping
    vent = 0.0
    t_rel = wall.relief_t_k(p.relief_torr)
    if t_new > t_rel:                                      # the relief holds the pressure: the excess heat boils
        vent = c * (t_new - t_rel) / lat                   # liquid out through it
        t_new = t_rel
    s.t_bath = min(max(t_new, 1.0), 5.0)

    pumped = mp(s.t_bath) * dt
    gas = wall.holdup_kg(helium.p_sat_torr(s.t_bath), s.t_wall, p)
    if d.pump_on and gas < s.m_gas:                        # vapour the space no longer holds goes to the pumps, not
        pumped += s.m_gas - gas                            # back into the liquid: no rise with the valves shut
    total = s.m_col + arriving + s.m_gas                   # what the column and the gas hold before the outflows
    m_col = total - pumped - vent - gas
    if m_col > p.wet_threshold_kg:
        s.m_col, s.m_gas = m_col, gas
        acc.relief += vent
        return pumped
    # the column runs dry: the vapour above it becomes the dry gas (same mass, so the same pressure); a remainder
    # boils off through the pumps (into the gas with them off), a deficit (pumped more than there was) comes off the
    # outflows, then the gas
    s.m_col = 0.0
    if m_col >= 0.0:
        if d.pump_on:
            pumped += m_col
        else:
            gas += m_col
    else:
        short = -m_col
        cut = min(pumped, short)
        pumped, short = pumped - cut, short - cut
        cut = min(vent, short)
        vent, short = vent - cut, short - cut
        gas = max(gas - short, 0.0)
    s.m_gas = gas
    acc.relief += vent
    return pumped


def _dry_column(s: State, m_liq: float, m_vap: float, th_gvb: float, d: Drive, dt: float, p: GreyBoxParams,
                acc: _Acc) -> float:
    """Dry column: arriving liquid (`m_liq`, kg/s) first boils on the warm wall; only what is left collects. The
    boiled gas and the run valve's vapour (`m_vap`) feed the fridge gas at T_wall, which the pumps take."""
    liquid = s.m_col + m_liq * dt                          # a sub-threshold remainder still sits on the wall
    q_in = heat_leak_w(0.0, p) - wall.gas_cooling_w(m_vap, s.t_wall, p)   # the whole environmental load
    s.t_wall, boiled, _ = wall.exchange(s.t_wall, p.sep_temp_k, q_in, liquid, dt, p)
    acc.wall_boil += boiled
    s_eff = pumping_speed_m3s(th_gvb, dry_pressure_torr(s.m_gas, s.t_wall, p), d.pump_on, p)
    leak = p.gas_leak_slm * helium.RHO_STP_G_L / 60.0 / 1000.0             # kg/s, a small source (#41)
    acc.leak += leak * dt
    gas, pumped = wall.dry_gas_step(s.m_gas, m_vap + boiled / dt + leak, s.t_wall, s_eff, dt, p)
    gas_max = wall.holdup_kg(p.relief_torr, s.t_wall, p)
    if gas > gas_max:                                      # the relief vents what the pumps cannot take
        acc.relief += gas - gas_max
        gas = gas_max
    s.m_gas = gas
    s.m_col = liquid - boiled
    if s.m_col > p.wet_threshold_kg:                       # wet from the next sub-step: the bath starts at the
        s.t_bath = saturation_t_k(dry_pressure_torr(gas, s.t_wall, p))  # saturation temperature of the gas
    return pumped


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
                        valve_dp_torr=acc.dp / 60.0 / PA, magnet_out_kg=acc.magnet + acc.leak, main_pumped_kg=acc.main,
                        separator_gas_kg=acc.sep_gas, run_kg=acc.run, bypass_kg=acc.byp, relief_kg=acc.relief,
                        wall_boil_kg=acc.wall_boil)
