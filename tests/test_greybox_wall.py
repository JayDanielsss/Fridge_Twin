"""Grey-box twin (#39): the wall node and the dry fridge gas, on synthetic inputs.

Warm start (no liquid until the wall is cold; Main Return shows the cooldown gas), vapour cooling, pump off,
pressure continuity at the wet/dry handovers, mass conservation with wall boil-off and relief, reset of T_wall, and
the pump-down check against the ASME paper (reported, not asserted).
"""

import math

import numpy as np
import pytest

from fridge_twin.greybox import helium, wall
from fridge_twin.greybox.backend import GreyBoxBackend
from fridge_twin.greybox.params import GreyBoxParams
from fridge_twin.greybox.physics import State, _Acc, advance_minute, fridge_pressure_torr, is_wet, substep

from .test_env import episode, frame
from .test_greybox_physics import drive, hold_state, run

P = GreyBoxParams()


def dry_state(t_wall: float, p_torr: float = 0.05) -> State:
    return State(m_sep=P.sep_max_kg, m_col=0.0, t_bath=1.6, m_gas=wall.holdup_kg(p_torr, t_wall, P), f_sep=20.0,
                 t_wall=t_wall)


# --------------------------------------------------------------------------- wall pieces


def test_wall_enthalpy_inverts():
    for t in (1.0, 4.2, 20.0, 80.0, 300.0):
        assert wall.temperature_k(wall.enthalpy_j(t, P), P) == pytest.approx(t, rel=1e-9)
    q = GreyBoxParams(wall_k1_j_k2=0.5)
    assert wall.temperature_k(wall.enthalpy_j(55.0, q), q) == pytest.approx(55.0, rel=1e-9)


def test_exchange_cools_the_wall_toward_the_liquid_and_never_boils_more_than_there_is():
    t, boiled, _ = wall.exchange(50.0, 2.5, 0.0, 1.0, 5.0, P)
    assert 2.5 <= t < 50.0 and boiled > 0.0
    t, boiled, _ = wall.exchange(50.0, 2.5, 0.0, 1e-4, 5.0, P)
    assert boiled == pytest.approx(1e-4) and t > 40.0            # 0.1 g barely dents a 50 K wall
    t, _, q = wall.exchange(10.0, 2.5, 0.0, 0.0, 5.0, P, g_w_k=0.01, t_ref=1.5)
    assert 1.5 < t < 10.0 and q > 0.0                            # a conductance to the bath cools it too
    assert wall.exchange(2.0, 2.5, 0.0, 1.0, 5.0, P)[1] == 0.0   # a wall colder than the liquid boils nothing


def test_vapour_lock_passes_gas_on_a_warm_coil_and_liquid_on_a_cold_one():
    assert wall.run_density_factor(3.0, 680.0, P) == (1.0, 0.0)
    f, w = wall.run_density_factor(70.0, 680.0, P)
    assert w == 1.0 and 0.03 < f < 0.1                            # gas at 70 K: ~15x less mass flow than liquid


# --------------------------------------------------------------------------- warm start (acceptance)


def test_warm_start_no_liquid_until_the_wall_is_cold_and_main_return_shows_the_cooldown_gas():
    """A warm, empty fridge (wall 80 K), both valves wide open from minute 0."""
    s = dry_state(80.0)
    s, out = run(s, [drive(rv=3.0, bv=3.0, sep=40.0, gvb=0.238)] * 60)
    t_wall = np.array([r.state.t_wall for r in out])
    v = np.array([r.v_col_l for r in out])
    cold = int(np.argmax(t_wall < 6.0))
    assert t_wall[cold] < 6.0 and cold > 0                     # it takes a while, then cools
    assert v[:cold].max() < 0.01                               # no liquid collects while the wall is warm
    assert max(r.main_return_slm for r in out[:cold]) > 50.0    # the cooldown gas goes to the pumps
    assert v[-1] > 2.0                                         # then the nose fills


def test_vapour_cooling_with_a_cracked_run_valve_does_not_fill_a_warm_fridge():
    """E001 / ADR-0007: the run valve at ~0.7 turns on a ~70 K fridge for hours passes a few slm of vapour."""
    s = dry_state(70.0)
    s, out = run(s, [drive(rv=0.7, sep=20.0, gvb=0.238)] * 240)
    assert max(r.v_col_l for r in out) < 0.01
    assert 1.0 < np.median([r.main_return_slm for r in out]) < 10.0
    assert s.t_wall < 70.0                                     # it cools, slowly


def test_dry_wall_warms_with_the_valves_shut():
    s = dry_state(5.0)
    s, _ = run(s, [drive(gvb=0.238)] * 600)
    assert 40.0 < s.t_wall < 120.0                             # 0.5 W for 10 h


# --------------------------------------------------------------------------- pump off (acceptance)


def test_pump_off_pressure_rises_liquid_boils_off_nothing_negative():
    s, _ = run(hold_state(v_col_l=0.4, t_bath=1.5), [drive(gvb=0.238)] * 5)
    p0, m0 = fridge_pressure_torr(s, P), s.m_col
    s, out = run(s, [drive(gvb=0.238, pump_on=False, sep=0.0)] * 1200)
    p = [r.p_end_torr for r in out]
    assert all(r.main_return_slm == 0.0 for r in out)
    assert p[-1] > 100 * p0 and max(p) <= P.relief_torr * 1.001   # up to the relief, not past it
    assert s.m_col < m0                                          # liquid boils off (vapour space, then the relief)
    assert sum(r.relief_kg for r in out) > 0.0
    for r in out:
        assert r.state.m_col >= 0.0 and r.state.m_gas >= 0.0 and r.state.m_sep >= 0.0 and r.state.t_wall > 0.0


def test_backend_stops_pumping_when_the_replayed_pump_state_is_off():
    f = frame(n=20)
    f["ctx__pump_state"] = "off"
    env_b = GreyBoxBackend()
    env_b.reset(episode(f))
    from fridge_twin.env import StepInput
    out = env_b.step(StepInput(step=1, valves_end={"rv": 0.0, "bv": 0.0, "gvb": 0.238},
                               valves_mean={"rv": 0.0, "bv": 0.0, "gvb": 0.238}, separator_slm=10.0,
                               gv_mode="manual", gv_setpoint_torr=None, context=episode(f).context_at(1)))
    assert out.obs["obs__main_return_slm"] == 0.0


# --------------------------------------------------------------------------- wet/dry handovers


def _switches(s, drives):
    """Run sub-step by sub-step; at every wet/dry switch, return the state's pressure under both regimes (saturation
    of the bath, ideal gas at T_wall) and the pressure of the sub-step before."""
    out, prev_p, prev_wet = [], fridge_pressure_torr(s, P), is_wet(s, P)
    for d in drives:
        for k in range(12):
            f = (k + 0.5) / 12
            p_end = substep(s, d.rv0 + f * (d.rv1 - d.rv0), d.bv0 + f * (d.bv1 - d.bv0), d.gvb0, d, 5.0, P, _Acc())
            if is_wet(s, P) != prev_wet:
                out.append((helium.p_sat_torr(s.t_bath), wall.gas_pressure_torr(s.m_gas, s.t_wall, P), prev_p,
                            p_end))
            prev_p, prev_wet = p_end, is_wet(s, P)
    return out


def test_pressure_is_continuous_when_the_column_runs_dry():
    sw = _switches(hold_state(v_col_l=0.02, t_bath=1.4), [drive(gvb=0.238, sep=10.0)] * 120)
    assert len(sw) == 1
    p_wet, p_dry, before, after = sw[0]
    assert p_dry == pytest.approx(p_wet, rel=1e-3)             # the vapour above the bath becomes the dry gas
    assert abs(math.log(after / before)) < 0.05                # no jump from the last wet sub-step


def test_pressure_is_continuous_when_liquid_lands_on_a_dry_column():
    s = dry_state(4.0, p_torr=2.0)                              # cold dry nose (just pumped dry)
    sw = _switches(s, [drive(gvb=0.238)] + [drive(rv=2.0, gvb=0.238)] * 5)
    assert len(sw) >= 1
    p_wet, p_dry, _, _ = sw[0]
    assert p_wet == pytest.approx(p_dry, rel=1e-3)             # the bath starts at the gas's saturation temperature


# --------------------------------------------------------------------------- conservation


def test_mass_balance_closes_with_wall_boil_off_and_relief():
    """magnet out = separator + column + fridge gas changes + main + separator return + relief, over a warm start,
    a fill, a pump-off spell and a dry warm-up."""
    rng = np.random.default_rng(3)
    s0 = s = dry_state(60.0, p_torr=0.5)
    magnet = gone = boiled = 0.0
    prev = (0.0, 0.0, 0.238)
    for i in range(400):
        rv = 3.0 if i < 60 else (0.6 if 200 <= i < 260 else rng.uniform(0, 0.3))
        bv = 3.0 if 20 <= i < 50 else 0.0
        pump = not (100 <= i < 180)
        r = advance_minute(s, drive(rv, bv, 0.238, sep=float(rng.choice([10.0, 20.0, 40.0])), pump_on=pump,
                                    rv0=prev[0], bv0=prev[1], gvb0=prev[2]), P)
        s, prev = r.state, (rv, bv, 0.238)
        magnet += r.magnet_out_kg
        gone += r.main_pumped_kg + r.separator_gas_kg + r.relief_kg
        boiled += r.wall_boil_kg
        assert s.m_col >= 0 and s.m_gas >= 0 and s.m_sep >= 0
    stored = (s.m_sep - s0.m_sep) + (s.m_col - s0.m_col) + (s.m_gas - s0.m_gas)
    assert magnet == pytest.approx(stored + gone, rel=1e-9, abs=1e-12)
    assert boiled > 0.01                                       # the warm wall boiled real liquid


# --------------------------------------------------------------------------- reset


def test_reset_wall_from_the_bath_when_wet_and_from_ann_plate_top_when_dry():
    b = GreyBoxBackend()
    b.reset(episode(frame(obs__nose_lhe_pct=50.0)))
    assert b.state.t_wall == pytest.approx(b.state.t_bath)
    b.reset(episode(frame(obs__nose_lhe_pct=0.0, obs__ann_plate_top_ohm=1037.0, obs__fridge_1000_torr=0.5,
                          obs__fridge_100_torr=0.5)))
    assert b.state.t_wall == pytest.approx(40.0, rel=1e-6)
    assert fridge_pressure_torr(b.state, b.params) == pytest.approx(0.5 - b.params.fridge_100_offset_torr, rel=1e-6)


def test_ann_plate_top_dry_curve_is_monotone():
    ohms = np.linspace(990.0, 1300.0, 200)
    ts = [wall.ann_plate_top_dry_t_k(o) for o in ohms]
    assert all(b <= a for a, b in zip(ts, ts[1:]))
    assert wall.ann_plate_top_dry_t_k(1022.0) == pytest.approx(76.0, abs=3.0)   # target-warm rule (ADR-0009)


# --------------------------------------------------------------------------- pump-down check (reported)


def test_pump_down_check_against_the_asme_paper(capsys):
    """Reported, not asserted: ASME paper 1 atm -> 20 Torr in ~26 s, -> 1.3 Torr in ~4 min 14 s."""
    lines = []
    for label, t_gas in (("warm fridge, 293 K gas", 293.15), ("cold fridge, 80 K gas", 80.0)):
        t = wall.pump_down_times_s(P, t_gas=t_gas)
        lines.append(f"{label}: 20 Torr in {t[20.0]:.1f} s (paper ~26 s), 1.3 Torr in {t[1.3]:.1f} s "
                     f"(paper ~254 s)")
    with capsys.disabled():
        print("\npump-down (GV bypass fully open, 22.4 L):\n  " + "\n  ".join(lines))
    t = wall.pump_down_times_s(P)
    assert 0 < t[20.0] < t[1.3] < math.inf                    # sanity only
