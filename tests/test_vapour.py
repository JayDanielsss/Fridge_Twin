import numpy as np
import pytest

from fridge_twin.dataset.vapour import its90_p, its90_t


@pytest.mark.parametrize("p,t", [(760.0, 4.2221), (37.8, 2.1768), (1.6, 1.350)])
def test_known_points(p, t):
    assert its90_t(p) == pytest.approx(t, abs=2e-3)


def test_out_of_range_is_nan():
    assert np.isnan(its90_t([0.0, np.nan, 2000.0, -5.0])).all()


@pytest.mark.parametrize("p", [2.0, 30.0, 600.0])
def test_round_trip(p):
    assert its90_p(its90_t(p)) == pytest.approx(p, rel=1e-3)


def test_low_range_extrapolates_to_1_k():
    """Pumped baths sit at 0.3-0.8 Torr (~1.1-1.2 K), below the ITS-90 scale's 1.25 K: extrapolated."""
    assert its90_t(0.3) == pytest.approx(1.106, abs=2e-3)
    assert np.isnan(its90_t(0.05))
