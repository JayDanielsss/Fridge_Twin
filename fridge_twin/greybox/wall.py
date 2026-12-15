"""The wall node and the dry fridge gas (#39): what makes cold fills, vapour cooling, warm-up and pump-down physical.

The wall is one lumped node: the nose, the lower heat-exchanger (HX) tubing and the lower shell, at `T_wall`.

- Heat capacity `C(T) = k3 T^3 + k1 T` (Debye regime, plus an optional linear term for warm starts), so the
  enthalpy `H(T) = k3 T^4 / 4 + k1 T^2 / 2` inverts in closed form.
- Heat in: a constant dry-wall leak while the column is dry. While it is wet the leak is the bath's
  (`physics.heat_leak_w`), and the wall sits in the bath.
- Heat out: liquid touching a wall warmer than itself boils (film boiling, `h_wall (T_wall - T_liq)`), at most
  as fast as the liquid present can absorb it: each kg takes the latent heat plus the heat that warms its vapour to
  the wall (`boil_energy_j_kg`). The boiled gas goes to the pumps (Main Return). Only the liquid left joins the column.
- Vapour lock: while the wall (and so the HX coil, part of it) is warm, the separator liquid boils in the coil and
  the run valve passes gas. Its mass flow follows the gas density at the wall temperature, so a cracked run valve
  on a warm fridge passes a few slm of vapour (vapour cooling, ADR-0007) and opening it wide breaks through. The
  bypass skips the coil and always passes liquid. The vapour exchanges heat with the wall poorly: it takes only
  `wall_gas_effectiveness` of the heat it could absorb.

The dry fridge gas: an ideal gas at `T_wall` in the fridge gas volume, fed by boil-off and the run valve's vapour,
pumped through the GV bypass (exactly integrated over a sub-step: linear in the gas mass at the start-of-step pump
speed). In the wet regime the gas is the saturated vapour above the bath (`holdup_kg`), so the gas mass is
continuous at both wet/dry handovers and the pressure does not jump.

Pumps off with nowhere to go: the fridge relief (CV-104-He, 0.5 psig to atmosphere, P&ID) caps the pressure; what it
vents is booked as relief gas.

Everything here is a pure function of scalars, so `physics.py` stays the one place that orders the sub-step.
"""

from __future__ import annotations

import math
from functools import lru_cache

from ..dataset.vapour import its90_t
from . import helium
from .params import GreyBoxParams

CP_GAS_J_KG_K = 5193.0       # He-4 ideal-gas c_p = 5/2 R / M (J/(kg K))
PA = helium.PA_PER_TORR

# Ann-Plate Top dry curve (temperature K, resistance ohm), for the reset only (spec *Reset*: T_wall "inverted from
# Ann-Plate Top's dry curve"). Hand-read on 2026-12-14 from train.parquet: medians of Ann-Plate Top over minutes with
# a dry nose (< 1 %) binned by the target Cernox (median of Cernox 7 and 8, which sits in the nose and reads the wall
# when it is dry): 8.5 K 1143, 12.5 K 1119, 17.5 K 1085, 25 K 1059, 40 K 1037, 60 K 1026 ohm. 4.2 K: the wet median
# at 4.0-4.5 K (1283 ohm). 300 K: the RCWP datasheet's 1000 ohm. Interpolated linearly in (log T, log R); this puts
# 1022 ohm at ~76 K, matching the environment's target-warm rule (1022 ohm ~ 71-77 K, ADR-0009).
# #38 fits the resistor curves; when it lands, its Ann-Plate Top curve should replace this table.
APT_DRY_CURVE = ((4.2, 1283.0), (8.5, 1143.0), (12.5, 1119.0), (17.5, 1085.0), (25.0, 1059.0), (40.0, 1037.0),
                 (60.0, 1026.0), (300.0, 1000.0))


# ------------------------------------------------------------------ wall enthalpy


def heat_capacity_j_k(t: float, p: GreyBoxParams) -> float:
    return p.wall_k3_j_k4 * t ** 3 + p.wall_k1_j_k2 * t


def enthalpy_j(t: float, p: GreyBoxParams) -> float:
    """Wall enthalpy above 0 K (J)."""
    return 0.25 * p.wall_k3_j_k4 * t ** 4 + 0.5 * p.wall_k1_j_k2 * t * t


def temperature_k(h: float, p: GreyBoxParams) -> float:
    """Inverse of `enthalpy_j` (closed form: a quadratic in T^2)."""
    a, b = 0.25 * p.wall_k3_j_k4, 0.5 * p.wall_k1_j_k2
    h = max(h, 0.0)
    if a <= 0.0:
        return math.sqrt(h / b) if b > 0 else 0.0
    u = (-b + math.sqrt(b * b + 4.0 * a * h)) / (2.0 * a)
    return math.sqrt(max(u, 0.0))


def boil_energy_j_kg(t_wall: float, t_liq: float) -> float:
    """Heat one kg of liquid at `t_liq` takes from a wall at `t_wall`: boiling, then its vapour warmed to the wall."""
    return helium.latent(t_liq) * 1000.0 + CP_GAS_J_KG_K * max(t_wall - t_liq, 0.0)


def _implicit(h0: float, rhs_q: float, links: tuple, dt: float, p: GreyBoxParams, t0: float) -> float:
    """Solve H(T') = h0 + dt (rhs_q - sum g (T' - t_ref)) for T' (Newton on a convex, increasing function)."""
    g_sum = sum(g for g, _ in links)
    rhs = h0 + dt * (rhs_q + sum(g * t for g, t in links))
    if g_sum <= 0.0:
        return temperature_k(rhs, p)
    c_dt, t = dt * g_sum, max(t0, 1e-3)
    for _ in range(40):
        t_new = t - (enthalpy_j(t, p) + c_dt * t - rhs) / (heat_capacity_j_k(t, p) + c_dt)
        if abs(t_new - t) < 1e-9 * max(t, 1.0):
            return t_new
        t = max(t_new, 1e-3)
    return t


def exchange(t_wall: float, t_liq: float, q_in_w: float, liquid_kg: float, dt: float, p: GreyBoxParams,
             g_w_k: float = 0.0, t_ref: float = 0.0) -> tuple[float, float, float]:
    """Advance the wall by `dt`; returns (new T_wall, liquid boiled in kg, heat out through `g_w_k` in W).

    Heat balance `H(T') = H(T) + dt (q_in - h_wall (T' - T_liq) - g (T' - T_ref))`, implicit in T' (the wall's heat
    capacity is tiny when cold, so explicit steps would ring). `h_wall` acts on the liquid arriving on the wall
    (`liquid_kg` in the step), only while the wall is warmer than it; `g` is a plain conductance (to the bath, or the
    exhaust gas leaving it). The boiling is capped by the liquid present: if the step would boil more, the wall gives
    up only what that liquid can take."""
    h0 = enthalpy_j(t_wall, p)
    e = boil_energy_j_kg(t_wall, t_liq)
    links = ((g_w_k, t_ref),) if g_w_k > 0.0 else ()
    boil = liquid_kg > 0.0 and t_wall > t_liq and p.wall_h_w_k > 0.0
    if boil:
        t = _implicit(h0, q_in_w, links + ((p.wall_h_w_k, t_liq),), dt, p, max(t_wall, t_liq))
        boiled = p.wall_h_w_k * max(t - t_liq, 0.0) * dt / e
        if boiled > liquid_kg:                           # not enough liquid: the wall gives only what it can take
            boiled = liquid_kg
            t = _implicit(h0, q_in_w - boiled * e / dt, links, dt, p, t_wall)
    else:
        boiled = 0.0
        t = _implicit(h0, q_in_w, links, dt, p, t_wall)
    t = max(t, 1.0)
    return t, boiled, g_w_k * (t - t_ref)


# ------------------------------------------------------------------ vapour lock (run path through the HX coil)


def vapour_lock(t_wall: float, p: GreyBoxParams) -> float:
    """Gas fraction of the run-valve flow: 0 with the HX coil (wall) cold, 1 when warm; smoothstep in between."""
    lo, hi = p.wall_lock_lo_k, p.wall_lock_hi_k
    if t_wall <= lo:
        return 0.0
    if t_wall >= hi:
        return 1.0
    x = (t_wall - lo) / (hi - lo)
    return x * x * (3.0 - 2.0 * x)


def run_density_factor(t_wall: float, p_liquid_torr: float, p: GreyBoxParams) -> tuple[float, float]:
    """(sqrt(rho_run / rho_liquid), gas fraction w): the run valve's flow relative to all-liquid flow. rho_run blends
    the separator liquid and the gas at the liquid-side pressure and the wall temperature, geometrically in w."""
    w = vapour_lock(t_wall, p)
    if w <= 0.0:
        return 1.0, 0.0
    rho_l = helium.rho_l(p.sep_temp_k)
    rho_g = max(p_liquid_torr, 1.0) * PA * helium.M_HE / (helium.R_GAS * max(t_wall, 1.0))
    return math.exp(0.5 * w * (math.log(rho_g) - math.log(rho_l))), w


def gas_cooling_w(m_gas_kg_s: float, t_wall: float, p: GreyBoxParams) -> float:
    """Heat the run valve's vapour takes from the wall (W): a fraction of boiling separator liquid and warming its
    vapour to the wall."""
    return p.wall_gas_effectiveness * m_gas_kg_s * boil_energy_j_kg(t_wall, p.sep_temp_k)


# ------------------------------------------------------------------ fridge gas


def gas_pressure_torr(m_gas: float, t_gas: float, p: GreyBoxParams) -> float:
    return m_gas * helium.R_GAS * t_gas / (helium.M_HE * p.fridge_gas_volume_l * 1e-3) / PA


def holdup_kg(p_torr: float, t_gas: float, p: GreyBoxParams) -> float:
    """Gas mass in the fridge gas volume at a pressure and temperature (ideal gas)."""
    return p_torr * PA * p.fridge_gas_volume_l * 1e-3 * helium.M_HE / (helium.R_GAS * t_gas)


def dry_gas_step(m_gas: float, inflow_kg_s: float, t_gas: float, s_eff_m3s: float, dt: float,
                 p: GreyBoxParams) -> tuple[float, float]:
    """dm/dt = inflow - r m with r = S_eff (T_gas / T_pump) / V (pumped gas is counted at the pump temperature);
    exact over `dt` for the start-of-step pump speed. Returns (new gas mass, mass pumped)."""
    r = s_eff_m3s * t_gas / (p.fridge_gas_volume_l * 1e-3 * p.pump_gas_temp_k)
    if r * dt < 1e-12:
        m_new = m_gas + inflow_kg_s * dt
    else:
        decay = math.exp(-r * dt)
        m_new = m_gas * decay + inflow_kg_s / r * (1.0 - decay)
    return m_new, m_gas + inflow_kg_s * dt - m_new


@lru_cache(maxsize=8)
def relief_t_k(relief_torr: float) -> float:
    """Bath temperature at which the saturation pressure reaches the relief pressure."""
    return float(its90_t(relief_torr))


# ------------------------------------------------------------------ reset


def ann_plate_top_dry_t_k(ohm: float) -> float:
    """Wall temperature from a dry Ann-Plate Top reading (APT_DRY_CURVE; clipped to its ends). NaN in, NaN out."""
    if ohm is None or math.isnan(ohm):
        return math.nan
    ts = [math.log(t) for t, _ in APT_DRY_CURVE]
    rs = [math.log(r) for _, r in APT_DRY_CURVE]   # decreasing in T
    x = math.log(ohm)
    if x >= rs[0]:
        return APT_DRY_CURVE[0][0]
    if x <= rs[-1]:
        return APT_DRY_CURVE[-1][0]
    for i in range(len(rs) - 1):
        if rs[i + 1] <= x <= rs[i]:
            f = (rs[i] - x) / (rs[i] - rs[i + 1])
            return math.exp(ts[i] + f * (ts[i + 1] - ts[i]))
    return math.nan


# ------------------------------------------------------------------ pump-down check (ASME paper)


def pump_down_times_s(p: GreyBoxParams, t_gas: float = 293.15, gvb_turns: float | None = None,
                      p0_torr: float = 760.0, targets=(20.0, 1.3), dt: float = 0.01) -> dict[float, float]:
    """Seconds for the dry, empty fridge gas volume to pump from `p0_torr` to each target pressure through the GV
    bypass (default fully open), no inflow, gas at `t_gas`. Integrates the twin's own pumping model finely (the 5 s
    physics sub-step is too coarse to time a 26 s pump-down). The ASME paper: 1 atm -> 20 Torr in ~26 s, -> 1.3 Torr
    in ~4 min 14 s (gate valve and boosters as in the paper's run, not necessarily phase 1's GV bypass)."""
    from .physics import pumping_speed_m3s
    theta = p.gvb_knots_turns[-1] if gvb_turns is None else gvb_turns
    m = holdup_kg(p0_torr, t_gas, p)
    t, out, left = 0.0, {}, sorted(targets, reverse=True)
    while left and t < 3600.0:
        prs = gas_pressure_torr(m, t_gas, p)
        while left and prs <= left[0]:
            out[left.pop(0)] = t
        m, _ = dry_gas_step(m, 0.0, t_gas, pumping_speed_m3s(theta, prs, True, p), dt, p)
        t += dt
    for x in left:
        out[x] = math.inf
    return out
