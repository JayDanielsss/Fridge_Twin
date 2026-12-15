"""Grey-box twin parameters: hand-set priors now (#37), fitted values later (#41 writes outputs/greybox/params.json).

Every field says where its prior comes from. "train" means L06 + L07 minutes of `outputs/dataset/train.parquet`
(medians or pooled ratios, read by hand on 2026-12-14; nothing from L08). Later sub-issues add fields here (resistor
curves #38, wall node #39, manifold #40, residuals #42); a params file that lacks a field keeps its prior, so older
files still load.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path

# Knots (turns) of the run / bypass valve flow curves C_v(theta) (spec: fixed knots on 0-3 turns).
VALVE_KNOTS_TURNS = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0)


def _linear_cv(per_turn_m2: float, crack_turns: float) -> tuple[float, ...]:
    return tuple(per_turn_m2 * max(k - crack_turns, 0.0) for k in VALVE_KNOTS_TURNS)


@dataclass(frozen=True)
class GreyBoxParams:
    # ---------------------------------------------------------------- time stepping
    substep_s: float = 5.0                  # spec: 12 explicit 5 s sub-steps per 1-min environment step

    # ---------------------------------------------------------------- separator (regulated supply)
    sep_max_kg: float = 0.096               # ASME paper: max separator inventory 0.096 kg (~0.77 L LHe)
    sep_temp_k: float = 2.5                 # ASME paper: separator liquid ~2.5 K, held by its pump (not a state)
    vapour_fraction: float = 0.05           # x: vapour fraction of the transfer. Jay (2026-12-14): the transfer line is
                                            # well insulated, so x is small: prior 0.05, #41 bounds it to [0.01, 0.15].
                                            # (#37's 0.16 came from fill rates: F048 (30 slm,
                                            # ~28 g/min reaching the nose: 2 L in 25 min plus ~90 slm boil-off) and
                                            # F002 (~26 g/min beyond the separator's own 96 g) give x ~0.16-0.17.
                                            # Separator gas over lbl__fill_lhe_drawn_l gives 0.08, but the drawn
                                            # estimate also counts magnet LHe that never reaches the separator.
                                            # x = 0.16 refills the separator in ~10 min at 10 slm (design note:
                                            # ~20-25 min). Fitted in #41.
    sep_lag_s: float = 10.0                 # pump flow F_sep follows the set point within the minute (train: the
                                            # reading settles in the first minute after a set-point change)
    sep_flow_offset_slm: float = 0.64       # train: the Separator Return flowmeter reads set point + 0.64 slm
                                            # (10 -> 10.64, 20 -> 20.64, 40 -> 40.645)

    # ---------------------------------------------------------------- valves (separator -> nose)
    du_torr: float = 100.0                  # delta_U: magnet-return pressure minus separator liquid-side pressure.
                                            # Prior chosen so F040 (a slow fill against a 584 Torr fridge) is slow;
                                            # fitted in #41.
    rv_cv_m2: tuple[float, ...] = _linear_cv(8.6e-8, 0.1)   # C_v at VALVE_KNOTS_TURNS (m2, m = C_v sqrt(rho dP)):
                                            # ~57 g/min at 3 turns and 1 atm drop, enough for the fastest train top-up
                                            # (F002: 2.83 turns, nose 55 -> 100 % in 5 min plus ~80 slm boil-off);
                                            # crack at 0.1 turns (slow fills at 0.35-0.54 turns still filled: F027,
                                            # F036)
    bv_cv_m2: tuple[float, ...] = _linear_cv(1.0e-7, 0.1)   # bypass line is wider (0.125 in) than the HX tubing
                                            # (0.10 in) (ASME paper): a slightly larger prior
    hx_effectiveness: float = 0.5           # epsilon: run-path liquid pre-cooled toward the bath by the lower HX.
                                            # Prior: halfway; fill boil-off in train (~90 slm at 3 turns) suggests
                                            # the arriving liquid is not much colder than the separator
    sep_liquid_height_in: float = 34.4      # liquid head source: the separator bottom mark (column.MARKS)

    # ---------------------------------------------------------------- bath energy
    q0_w: float = 0.2                       # Q_leak = Q0 + Q1 (1 - V/V_full): the environmental load into the wall
                                            # node (#39), which passes it to the liquid through the wetted wall.
                                            # Jay, 2026-12-14 (spec "Decisions after #37"): fixed at the ASME paper's
                                            # ~0.2 W (4 slm at 1.36 Torr); the fridge space is insulated, heat lost is
                                            # ignored. The level dependence of hold Main Return is the wall node's.
    q1_w: float = 0.0                       # no level term (Jay, as above); kept so #41 can test one. Q0 + Q1 >= 0.
    v_full_l: float = 4.4                   # V_full in Q1 (1 - V/V_full): the Heat-Ex Bottom volume (spec)
    bath_c_min_j_per_k: float = 0.5         # floor on the bath heat capacity when nearly dry (keeps the implicit
                                            # temperature update well posed)
    wet_threshold_kg: float = 1.0e-5        # column wet above this liquid mass (~0.07 cm3)

    # ---------------------------------------------------------------- pumping (GV bypass -> Roots stack, boosters off)
    s_backing_m3h: float = 756.0            # ASME paper: SV630 backing pump, 756 m3/h
    pump_gas_temp_k: float = 293.15         # the pumped gas is at room temperature at the pump
    gvb_knots_turns: tuple[float, ...] = (0.0, 0.010, 0.013, 0.015, 0.017, 0.019, 0.021, 0.023, 0.025, 0.027,
                                          0.035, 0.058, 0.080, 0.125, 0.175, 0.238, 0.280)
    gvb_cond_lmin: tuple[float, ...] = (0.001, 0.003, 0.006, 0.0136, 0.0172, 0.027, 0.034, 0.045, 0.57, 0.89,
                                        27.0, 565.0, 737.0, 1000.0, 1010.0, 1017.0, 1020.0)
                                            # GV-bypass conductance C_gvb at the knots, L/min at pump temperature, at
                                            # zero pressure. train hold minutes (valves shut, nose > 1 %): per bin of
                                            # GV position, Main Return slm and fridge pressure give S_eff; C from
                                            # 1/S_eff = 1/C + 1/S_backing, divided by (1 + P/gvb_p_visc_torr).
                                            # Log-interpolated between knots.
    gvb_p_visc_torr: float = 0.85           # viscous flow: C grows as (1 + P/p_visc). Needed because the open GV
                                            # bypass pumps ~3.6 slm at 1.33 Torr, ~10 slm at 2.6 Torr and ~90 slm
                                            # at ~10 Torr in fills (train); a constant C cannot do all three.
                                            # Infinity recovers the spec's pressure-independent C_gvb(theta).
    fridge_gas_volume_l: float = 22.4       # ASME paper: shell + nose 0.79 ft3 (the dry-column gas volume)
    relief_torr: float = 785.9              # P&ID: fridge relief CV-104-He, 0.5 psig to atmosphere (760 + 25.9 Torr):
                                            # caps the fridge pressure when the pumps cannot take the boil-off (#39)

    # ---------------------------------------------------------------- wall node (#39): nose, HX tubing, lower shell
    wall_k3_j_k4: float = 2.0e-3            # C_wall = k3 T^3 + k1 T. train: F001 (cold fill, Jun 6 20:11-20:16) pumped
                                            # ~73 g through Main Return before liquid reached Ann-Plate Top; at
                                            # ~210 J/g (boil + warm the vapour to ~40 K) that is ~15 kJ, the enthalpy
                                            # k3 T^4/4 of a ~70 K wall for k3 ~ 2.5e-3. After B03 (Jun 15 18:38, valves
                                            # shut, nose dry) the Cernox warms 45.9 -> 50.5 K in 50 min: with the
                                            # 0.2 W load that is k3 ~ 1.2e-3. 2e-3 sits between.
    wall_k1_j_k2: float = 0.0               # linear term, for warm starts if T^3 alone cannot cover them (spec); off
    wall_h_w_k: float = 20.0                # h_wall: film boiling of arriving liquid on the warm wall. Big enough that
                                            # a 3-turn bypass (~1 g/s) boils away until the wall is within ~2 K of the
                                            # liquid (h > m c_p): no liquid collects on a warm wall (spec);
                                            # ~0.02 W/(cm2 K) film boiling over ~1000 cm2 of nose and HX
    wall_wet_height_in: float = 29.8        # the wall node spans the column up to Heat-Ex Top (column.MARKS): the
                                            # wetted fraction f = height / this takes the share f of the load straight
                                            # into the liquid; the dry share (1 - f) heats the wall node. The ELOG hold
                                            # boil-off steps (0.75 / 0.4 / 0.15 W with the HX wet / Heat-Ex Bottom dry /
                                            # nose half empty: 1 : 0.53 : 0.2) roughly follow f (1 : 0.77 : 0.22).
    wall_g_bath_w_k: float = 5.0e-4         # conduction from the dry wall into the liquid at the meniscus (W/K). Small,
                                            # so the dry share mostly leaves with the exhaust and the wall above a
                                            # part-full nose runs warm (train: Ann-Plate Top reads ~1020-1035 ohm,
                                            # tens of K, above a 0-35 % nose in E001)
    wall_gas_effectiveness: float = 0.05    # share of its heat-taking capacity the gas passing the wall uses: the run
                                            # valve's vapour (boil + warm to the wall) and, when wet, the exhaust
                                            # (warm from the bath to the wall). train: F042 (Jun 15 19:00, rv 1 turn,
                                            # ~50 K, a few slm) left the Cernox flat for 30 min (cooling ~ the 0.2 W
                                            # load), and E001's 11 h of vapour cooling (rv 0.3-0.85 turns) never
                                            # filled. F041 (rv 2 turns from 38 K, cooled in ~10 min) wants more; #41.
    wall_lock_lo_k: float = 5.0             # vapour lock of the run path: liquid passes the HX coil below lo, gas
    wall_lock_hi_k: float = 8.0             # above hi (smoothstep between), only with the column dry (when wet the
                                            # bath's exhaust keeps the coil cold, spec). lo just above the 4.2 K
                                            # boiling point of the ~1 atm separator liquid; 3 K wide for smoothness.

    # ---------------------------------------------------------------- instrument offsets and the dry fridge's gas source (#41)
    main_return_offset_slm: float = 0.9     # Main Return's flowmeter zero offset (Jay): a dry fridge with no inflow reads
                                            # ~0.9 slm (train E001 dry hold: 1.04 slm at 0.06 Torr, where the pumps take
                                            # ~0.07 slm). Added to the observation only; the manifold gets the real flow.
    fridge_100_offset_torr: float = 0.28    # Fridge/100 reads 0.28 Torr above Fridge/1000 at every pressure up to ~20 Torr
                                            # (train median of the difference, 0.26-0.31). Added to that observation only.
    gas_leak_slm: float = 0.0               # a small gas source into the dry fridge (desorption, leaks): a dry nose with no
                                            # inflow sits at ~0.06 Torr (Fridge/1000) in train instead of pumping to 0.
                                            # Zero here (it adds helium the magnet never gave); #41 fits it from 0.03.

    # ---------------------------------------------------------------- nose level probe
    probe_bottom_l: float = 0.0             # nose % maps linearly on V_col between these (spec prior 0 and 2.4 L)
    probe_top_l: float = 2.4

    # ---------------------------------------------------------------- return manifold and return gauges (#40)
    # train (L06 + L07, non-excluded minutes): Return Manifold psi against the total inflow Q = Main + Separator +
    # Magnet + MagRet-bypass return slm (negative readings as 0). Minutes with the MagRet-bypass meter below its full
    # scale (443.74 slm): ~0.02 psi at 15-40 slm, ~0.06 at 100, ~0.13-0.19 at 120-250, and 0.12-0.30 psi at 460-507
    # slm (the minutes just after a magnet fill, as the meter comes off its pin; e.g. Jun 11 11:59, 507 slm, 0.25 psi).
    # The #40 prior (q_cap 495 slm, p_c 0.2 psi) read a knee near 480 slm from minutes where the meter was pinned, so
    # their true flow was unknown; it passes only ~385 slm at 0.3 psi, below what those unpinned minutes show.
    manifold_volume_l: float = 100.0        # V_man, gas volume at room temperature. The recording moves within a minute
                                            # (F042: 0.14 -> 1.52 psi in 2 min at the magnet-fill start; 0.71 -> 0.16
                                            # psi in 2 min at its end). Refit with the estimated magnet-side flow
                                            # (below): any V up to ~100 L fits the same (pinned rms 0.021-0.024 psi for
                                            # 5-100 L, 0.034 at 300 L), so the prior stays; #41 refits it
    recovery_cap_slm: float = 1500.0        # Q_out = q_cap (1 - exp(-P / p_c)): a conductance q_cap / p_c (2500 slm per
    recovery_p_c_psi: float = 0.60          # psi) at low pressure that saturates at the compressor throughput q_cap.
                                            # Refit (2026-12-14) by forward simulation over train minutes within 2 h
                                            # of a pinned meter, with the estimated magnet-side flow in the inflow
                                            # (manifold.magnet_side_flow_slm), q_cap free: 1479 slm, p_c 0.62 psi
                                            # (rounded here: 425 slm at 0.2 psi, 1220 at 1 psi, 1470 at 2.4 psi).
                                            # q_cap fixed at 495 / 600 / 800 / 1200 slm: rms over pinned minutes 0.51 /
                                            # 0.076 / 0.036 / 0.025 psi (unpinned minutes 0.17-0.18 psi in all: the
                                            # unexplained manifold rises with little metered flow). At 495 the curve
                                            # passes less than 443.74 slm plus the metered flows at the recorded
                                            # pressure in 177 of the 494 pinned minutes (so the twin overshoots);
                                            # lower caps also contradict the unpinned 460-507 slm minutes. ELOG
                                            # (Q28): no stated capacity for the recovery compressor (HR3, Kaeser);
                                            # HR3's inlet pressure depends more on its outlet (buffer tank) pressure
                                            # than on its inflow (ELOG #1279). Mass balance (Q29: ~40-60 % of the
                                            # dewar draw boils off in a magnet fill, e.g. Jun 15: ~202 L drawn, ~80 L
                                            # gained) bounds the magnet-side gas from above at ~700-1400 slm over a
                                            # fill (not all of it need pass the bypass): over the Jun 12 / 15 / 20
                                            # fills the estimate carries 35 / 105 / 72 L of LHe as gas of the ~84 /
                                            # 122 / 105 L boiled with q_cap 1500, 27 / 43 / 36 L with 495.
    relief_psi: float = 3.0                 # PSV400HE, the manifold's relief (P&ID F10123326)
    relief_slm_per_psi: float = 5000.0      # second conductance past the relief: steep, so 500 slm beyond the
                                            # compressor lifts the manifold only ~0.1 psi above 3 psi (never reached
                                            # in train; a guard for the agent, #36)
    manifold_offset_psi: float = 0.0        # gauge reading minus model pressure. train least squares: -0.006 psi
    mr1_offset_psi: float = 0.181           # Main Return #1 psi = a + b * manifold reading + c * Main Return slm:
    mr1_manifold_gain: float = 0.770        # train least squares over all minutes (rmse 0.06 psi); b < 1 and the
    mr1_psi_per_slm: float = 0.00144        # offset a are gauge calibration (the two MKS 946 heads disagree)
    sep_torr_offset: float = 1.68           # Separator Return Torr = magnet return Torr - (d0 + d1 * Separator
    sep_torr_per_slm: float = 0.393         # Return slm): the flow-controller drop. train least squares on minutes
                                            # with neither gauge pinned (rmse 1.9 Torr): ~6 Torr at 10 slm, ~9.5 at 20

    def __post_init__(self):
        for name in ("rv_cv_m2", "bv_cv_m2"):
            v = tuple(float(x) for x in getattr(self, name))
            object.__setattr__(self, name, v)
            if len(v) != len(VALVE_KNOTS_TURNS) or any(x < 0 for x in v) or any(b < a for a, b in zip(v, v[1:])):
                raise ValueError(f"{name}: {len(VALVE_KNOTS_TURNS)} non-negative, non-decreasing values")
        for name in ("gvb_knots_turns", "gvb_cond_lmin"):
            object.__setattr__(self, name, tuple(float(x) for x in getattr(self, name)))
        k, c = self.gvb_knots_turns, self.gvb_cond_lmin
        if len(k) != len(c) or any(b <= a for a, b in zip(k, k[1:])) or any(x <= 0 for x in c) \
                or any(b < a for a, b in zip(c, c[1:])):
            raise ValueError("gvb: increasing knots and positive, non-decreasing conductances of the same length")
        if not 0.0 < self.vapour_fraction < 1.0:
            raise ValueError("vapour_fraction must be in (0, 1)")
        if not 0.0 <= self.hx_effectiveness <= 1.0:
            raise ValueError("hx_effectiveness must be in [0, 1]")
        if min(self.q0_w, self.q0_w + self.q1_w, self.du_torr) < 0 or self.substep_s <= 0 or 60.0 % self.substep_s:
            raise ValueError("q0, q0 + q1 and du must be >= 0, and the sub-step must divide 60 s")
        if min(self.main_return_offset_slm, self.fridge_100_offset_torr, self.gas_leak_slm) < 0:
            raise ValueError("instrument offsets and the gas leak must be >= 0")
        if self.probe_top_l <= self.probe_bottom_l:
            raise ValueError("probe_top_l must be above probe_bottom_l")
        if min(self.wall_k3_j_k4, self.wall_k1_j_k2, self.wall_h_w_k, self.wall_g_bath_w_k) < 0 \
                or self.wall_k3_j_k4 + self.wall_k1_j_k2 <= 0 or not 0.0 <= self.wall_gas_effectiveness <= 1.0 \
                or self.wall_lock_hi_k <= self.wall_lock_lo_k:
            raise ValueError("wall: k3, k1, h, g >= 0 with k3 + k1 > 0, gas effectiveness in [0, 1], lock lo < hi")


DEFAULT_PATH = Path(__file__).resolve().parents[2] / "outputs" / "greybox" / "params.json"


def save_params(p: GreyBoxParams, path: Path, meta: dict | None = None) -> None:
    """Write `{"params": ..., "meta": ...}` (meta: the fit's data hash, date, ... in #41)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    d = {k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(p).items()}
    path.write_text(json.dumps({"params": d, "meta": meta or {}}, indent=2) + "\n")


def load_params(path: Path | None = None) -> GreyBoxParams:
    """The parameters in `path` (default outputs/greybox/params.json) if it exists, else the priors. Fields the
    file lacks keep their priors; unknown fields are an error."""
    path = Path(path) if path is not None else DEFAULT_PATH
    if not path.exists():
        return GreyBoxParams()
    d = json.loads(path.read_text()).get("params", {})
    known = {f.name for f in fields(GreyBoxParams)}
    unknown = sorted(set(d) - known)
    if unknown:
        raise ValueError(f"{path}: unknown parameters {unknown}")
    return GreyBoxParams(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in d.items()})
