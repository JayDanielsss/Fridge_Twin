"""Grey-box twin (#37): the He-4 saturation table, the column volume table and the parameter file."""

import json

import numpy as np
import pytest

from fridge_twin.dataset.vapour import its90_p
from fridge_twin.greybox import column, helium
from fridge_twin.greybox.params import GreyBoxParams, load_params, save_params

# --------------------------------------------------------------------------- helium


def test_saturation_pressure_is_the_its90_curve():
    for t in np.linspace(1.0, 5.0, 97):
        assert helium.p_sat_torr(t) == pytest.approx(float(its90_p(t)), rel=1e-5)


def test_table_matches_nist_at_the_normal_boiling_point():
    # NIST Webbook (Ortiz-Vega EOS) at 4.2 K: rho_l 125.14, rho_v 16.511 kg/m3, L = 20.577 + 0.12442 J/g
    assert helium.rho_l(4.2) == pytest.approx(125.14, rel=1e-4)
    assert helium.rho_v(4.2) == pytest.approx(16.511, rel=1e-4)
    assert helium.latent(4.2) == pytest.approx(20.70, rel=1e-3)


@pytest.mark.parametrize("t", [1.2, 1.5, 1.8, 2.0, 2.6, 3.0, 3.5, 4.0, 4.5])
def test_latent_heat_obeys_clausius_clapeyron(t):
    """L = T (1/rho_v - 1/rho_l) dP/dT with the ITS-90 curve: a check that the table is self-consistent."""
    dpdt = helium.dpsat_dt_torr(t) * 133.322368
    cc = t * (1 / helium.rho_v(t) - 1 / helium.rho_l(t)) * dpdt / 1000.0
    assert helium.latent(t) == pytest.approx(cc, rel=0.03)


def test_liquid_enthalpy_rises_with_temperature_and_heat_capacity_is_positive():
    ts = np.linspace(1.0, 5.0, 81)
    h = [helium.h_l(t) for t in ts]
    assert np.all(np.diff(h) > 0)
    assert all(helium.c_l(t) > 0 for t in ts)


def test_properties_clamp_outside_the_table():
    assert helium.rho_l(0.5) == helium.rho_l(1.0)
    assert helium.p_sat_torr(6.0) == pytest.approx(helium.p_sat_torr(5.0))


# --------------------------------------------------------------------------- column


def test_column_volume_passes_through_the_confluence_marks():
    for name, h_in, v_l in column.MARKS:
        assert column.volume_l(h_in) == pytest.approx(v_l), name
        assert column.height_in(v_l) == pytest.approx(h_in), name


def test_column_volume_is_monotone_and_invertible_and_clipped():
    hs = np.linspace(0.0, 46.5, 200)
    vs = [column.volume_l(h) for h in hs]
    assert np.all(np.diff(vs) > 0)
    for h in hs:
        assert column.height_in(column.volume_l(h)) == pytest.approx(h, abs=1e-9)
    assert column.volume_l(-1.0) == 0.0 and column.volume_l(60.0) == pytest.approx(column.V_MAX_L)
    assert column.V_MAX_L == pytest.approx(20.2)


def test_sensor_marks():
    assert column.MARK_VOLUME_L["heat_ex_bottom"] == pytest.approx(4.4)
    assert column.MARK_VOLUME_L["heat_ex_top"] == pytest.approx(6.3)


# --------------------------------------------------------------------------- params


def test_params_round_trip_through_json(tmp_path):
    p = GreyBoxParams(q0_w=0.71, rv_cv_m2=(0.0, 1e-8, 2e-8, 3e-8, 4e-8, 5e-8, 6e-8))
    path = tmp_path / "params.json"
    save_params(p, path, meta={"fit": "test"})
    q = load_params(path)
    assert q == p
    assert json.loads(path.read_text())["meta"] == {"fit": "test"}


def test_missing_params_file_gives_the_priors(tmp_path):
    assert load_params(tmp_path / "nope.json") == GreyBoxParams()


def test_params_file_may_set_only_some_fields_but_not_unknown_ones(tmp_path):
    path = tmp_path / "params.json"
    path.write_text(json.dumps({"params": {"q0_w": 0.45}}))
    assert load_params(path).q0_w == 0.45 and load_params(path).q1_w == GreyBoxParams().q1_w
    path.write_text(json.dumps({"params": {"no_such": 1.0}}))
    with pytest.raises(ValueError):
        load_params(path)


def test_flow_curves_must_be_non_decreasing():
    with pytest.raises(ValueError):
        GreyBoxParams(rv_cv_m2=(0.0, 2e-8, 1e-8, 3e-8, 4e-8, 5e-8, 6e-8))
    with pytest.raises(ValueError):
        GreyBoxParams(vapour_fraction=1.5)


def test_heat_leak_may_grow_or_fall_with_level_but_never_goes_negative():
    GreyBoxParams(q0_w=0.6, q1_w=-0.4)                         # more leak into a fuller column (the train data)
    GreyBoxParams(q0_w=0.2, q1_w=0.1)                          # or less (the design's first guess)
    with pytest.raises(ValueError):
        GreyBoxParams(q0_w=0.3, q1_w=-0.4)
    with pytest.raises(ValueError):
        GreyBoxParams(q0_w=-0.1, q1_w=0.5)
