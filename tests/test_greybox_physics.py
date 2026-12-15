"""Grey-box twin (#37): the core liquid and pressure physics on synthetic inputs.

Conservation (no negative liquid, no rise with the valves shut, mass balance), wet pressure on the ITS-90 curve,
and plausibility under actions operators never took.
"""

import math

import numpy as np
import pytest

from fridge_twin.dataset.vapour import its90_p
from fridge_twin.greybox import column, helium
from fridge_twin.greybox.params import GreyBoxParams
from fridge_twin.greybox.physics import Drive, State, advance_minute, fridge_pressure_torr, nose_pct

P = GreyBoxParams()


def hold_state(v_col_l=1.2, t_bath=1.6, m_sep=None, f_sep=20.0) -> State:
    return State(m_sep=P.sep_max_kg if m_sep is None else m_sep, m_col=v_col_l * helium.rho_l(t_bath) / 1000.0,
                 t_bath=t_bath, m_gas=0.0, f_sep=f_sep)


def drive(rv=0.0, bv=0.0, gvb=0.238, sep=20.0, mag=780.0, pump_on=True, rv0=None, bv0=None, gvb0=None) -> Drive:
    return Drive(rv0=rv if rv0 is None else rv0, rv1=rv, bv0=bv if bv0 is None else bv0, bv1=bv,
                 gvb0=gvb if gvb0 is None else gvb0, gvb1=gvb, separator_slm=sep, magnet_return_torr=mag,
                 pump_on=pump_on)


def run(state, drives, params=P):
    out = []
    for d in drives:
        r = advance_minute(state, d, params)
        state = r.state
        out.append(r)
    return state, out


# --------------------------------------------------------------------------- conservation


def test_no_negative_liquid_under_random_actions():
    rng = np.random.default_rng(1)
    s = hold_state(v_col_l=0.3)
    prev = (0.0, 0.0, 0.238)
    for _ in range(300):
        rv, bv, gvb = rng.uniform(0, 3), rng.uniform(0, 3) * (rng.random() < 0.3), rng.uniform(0, 0.28)
        sep = float(rng.choice([0.0, 7.0, 10.0, 20.0, 40.0]))
        r = advance_minute(s, drive(rv, bv, gvb, sep, mag=rng.uniform(700, 825), rv0=prev[0], bv0=prev[1],
                                    gvb0=prev[2]), P)
        s, prev = r.state, (rv, bv, gvb)
        assert s.m_sep >= 0.0 and s.m_col >= 0.0 and s.m_gas >= 0.0
        assert s.m_sep <= P.sep_max_kg + 1e-12
        assert math.isfinite(s.t_bath) and 1.0 <= s.t_bath <= 5.0


def test_with_both_valves_shut_the_column_never_rises():
    s = hold_state(v_col_l=2.0)
    for gvb in (0.238, 0.05, 0.02, 0.0):                      # cold, then pumped less and less (the bath warms)
        _, out = run(s, [drive(gvb=gvb, sep=40.0)] * 120)
        m = [s.m_col] + [r.state.m_col for r in out]
        assert np.all(np.diff(m) <= 1e-12), gvb               # no liquid ever reaches the column
    # at fixed pumping the bath only cools or holds, so the level (volume) falls too
    _, out = run(s, [drive(gvb=0.238)] * 120)
    v = [r.v_col_l for r in out]
    assert np.all(np.diff(v) <= 1e-9)


def test_mass_balance_closes():
    """magnet out = separator change + column change + dry-gas change + gas pumped (main + separator return)."""
    rng = np.random.default_rng(2)
    s0 = s = hold_state(v_col_l=0.5, m_sep=0.03)
    pumped = magnet = 0.0
    prev = (0.0, 0.0, 0.238)
    for i in range(240):
        rv = 3.0 if 20 <= i < 60 else rng.uniform(0, 0.3)
        bv = 2.0 if 100 <= i < 110 else 0.0
        gvb = 0.238 if i < 150 else 0.018
        r = advance_minute(s, drive(rv, bv, gvb, sep=float(rng.choice([10.0, 20.0, 30.0])), rv0=prev[0],
                                    bv0=prev[1], gvb0=prev[2]), P)
        s, prev = r.state, (rv, bv, gvb)
        magnet += r.magnet_out_kg
        pumped += r.main_pumped_kg + r.separator_gas_kg
    stored = (s.m_sep - s0.m_sep) + (s.m_col - s0.m_col) + (s.m_gas - s0.m_gas)
    assert magnet == pytest.approx(stored + pumped, rel=1e-9, abs=1e-12)
    assert magnet > 0.1                                       # the test exercised real flows


def test_valve_flow_only_with_a_positive_pressure_drop():
    s = hold_state()
    r = advance_minute(s, drive(rv=3.0, mag=10.0), P)       # magnet side below the fridge: nothing flows
    assert r.run_kg == 0.0 and r.bypass_kg == 0.0
    r = advance_minute(s, drive(rv=3.0, mag=780.0), P)
    assert r.run_kg > 0.0 and r.bypass_kg == 0.0


# --------------------------------------------------------------------------- pressure


@pytest.mark.parametrize("t", [1.1, 1.4, 1.9, 2.5, 3.3, 4.2, 4.9])
def test_wet_fridge_pressure_is_the_saturation_pressure_of_the_bath(t):
    assert fridge_pressure_torr(hold_state(t_bath=t), P) == pytest.approx(float(its90_p(t)), rel=1e-5)


def test_wet_pressure_stays_on_the_curve_through_a_fill():
    s = hold_state(v_col_l=0.6)
    _, out = run(s, [drive(rv=2.5)] * 30 + [drive(rv=0.0, gvb=0.02)] * 30)
    for r in out:
        if r.state.m_col > P.wet_threshold_kg:
            assert r.p_end_torr == pytest.approx(float(its90_p(r.state.t_bath)), rel=1e-5)


def test_hold_with_the_gv_bypass_open_cools_to_about_1_3_k_and_pumps_a_few_slm():
    """ASME paper: ~4 slm at 1.36 Torr with the valves shut and the GV bypass open (baseline ~0.2 W). The column
    stands above Heat-Ex Top, so all of the load reaches the liquid (#39: a part-full nose passes less of it)."""
    s, out = run(hold_state(v_col_l=6.5, t_bath=2.0), [drive(gvb=0.238)] * 180)
    assert 1.1 < s.t_bath < 1.6
    assert 2.0 < out[-1].main_return_slm < 7.0


def test_closing_the_gv_bypass_warms_the_bath_and_raises_pressure():
    s, _ = run(hold_state(v_col_l=2.0, t_bath=1.4), [drive(gvb=0.238)] * 30)
    p0 = fridge_pressure_torr(s, P)
    s, _ = run(s, [drive(gvb=0.016)] * 240)
    assert fridge_pressure_torr(s, P) > 10 * p0


# --------------------------------------------------------------------------- separator supply


def test_hold_drain_equals_the_separator_pump_flow_when_full():
    """In hold with the valves shut the separator only replaces what boils: inflow = pump flow (10 slm ~ 0.86 L/h)."""
    s = hold_state(f_sep=10.0 + P.sep_flow_offset_slm)
    _, out = run(s, [drive(sep=10.0)] * 60)
    lhe_l_per_h = sum(r.magnet_out_kg for r in out) / helium.RHO_DRAW_KG_M3 * 1000.0
    assert lhe_l_per_h == pytest.approx((10.0 + P.sep_flow_offset_slm) * 0.1785 * 60 / 1000 / helium.RHO_DRAW_KG_M3
                                        * 1000, rel=1e-6)
    assert 0.8 < lhe_l_per_h < 1.0


def test_separator_set_to_zero_with_valves_open_stops_supply_and_empties():
    s = hold_state(v_col_l=0.5, f_sep=0.0)
    m_col0 = s.m_col
    s, out = run(s, [drive(rv=3.0, sep=0.0)] * 60)
    assert s.m_sep == pytest.approx(0.0, abs=1e-12)
    assert all(r.magnet_out_kg <= 1e-12 for r in out[2:])
    assert s.m_col - m_col0 <= P.sep_max_kg                  # no liquid appears beyond what the separator held


def test_empty_separator_limits_the_fill_to_the_supply():
    s = hold_state(v_col_l=0.5, m_sep=0.0)
    r = advance_minute(s, drive(rv=3.0, sep=10.0), P)
    liquid_supply = (1 - P.vapour_fraction) / P.vapour_fraction * r.separator_gas_kg
    assert r.run_kg <= liquid_supply + 1e-12


# --------------------------------------------------------------------------- plausibility


def test_valves_wide_open_for_two_hours_stay_finite_and_inside_the_shell():
    s, out = run(hold_state(v_col_l=1.0), [drive(rv=3.0, bv=3.0, sep=40.0)] * 120)
    assert all(math.isfinite(r.p_mean_torr) and math.isfinite(r.v_col_l) for r in out)
    assert max(r.v_col_l for r in out) <= column.V_MAX_L + 1e-6
    assert out[-1].v_col_l > 6.3                              # well past Heat-Ex Top


def test_pump_off_raises_the_pressure():
    s, _ = run(hold_state(t_bath=1.5), [drive(gvb=0.238)] * 10)
    p0 = fridge_pressure_torr(s, P)
    s, out = run(s, [drive(gvb=0.238, pump_on=False)] * 60)
    assert out[-1].main_return_slm == 0.0
    assert fridge_pressure_torr(s, P) > p0


def test_dry_column_pressure_falls_when_pumped_and_liquid_rewets_it():
    s = State(m_sep=P.sep_max_kg, m_col=0.0, t_bath=1.8, m_gas=0.002, f_sep=20.0)
    s, out = run(s, [drive(gvb=0.238)] * 5)
    assert out[-1].p_end_torr < out[0].p_end_torr
    s, out = run(s, [drive(rv=3.0)] * 5)
    assert s.m_col > P.wet_threshold_kg


def test_nose_probe_maps_volume_linearly_and_clips():
    assert nose_pct(0.0, P) == 0.0 and nose_pct(1.2, P) == pytest.approx(50.0) and nose_pct(5.0, P) == 100.0
