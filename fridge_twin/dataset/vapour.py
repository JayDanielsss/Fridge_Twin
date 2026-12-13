"""ITS-90 He-4 vapour-pressure scale, Torr <-> K.

T90 = sum_i A_i [(ln(p/Pa) - B) / C]^i, with one coefficient set above the lambda point (37.80 Torr)
and one below. The scale is defined for 1.25-5.0 K; the low-range formula is extrapolated down to 0.9 K
because pumped baths sit at 0.3-0.8 Torr (~1.1-1.2 K); below ~0.1 Torr the polynomial folds back, so the
extrapolation stops at 1.0 K. Values outside 1.0-5.0 K come back as NaN.
"""

from __future__ import annotations

import numpy as np

PA_PER_TORR = 133.322368
LAMBDA_TORR = 37.80
_HI = (10.3, 1.9, (3.146631, 1.357655, 0.413923, 0.091159, 0.016349, 0.001826, -0.004325, -0.004973))
_LO = (5.6, 2.9, (1.392408, 0.527153, 0.166756, 0.050988, 0.026514, 0.001975, -0.017976, 0.005409,
                  0.013259))
T_MIN, T_MAX = 1.0, 5.0
SCALE_MIN = 1.25  # below this the values are extrapolated


def _poly(x, b, c, coeffs):
    u = (x - b) / c
    return sum(a * u ** i for i, a in enumerate(coeffs))


def its90_t(p_torr) -> np.ndarray:
    """Temperature (K) of saturated He-4 at pressure `p_torr`; NaN outside 1.0-5.0 K."""
    p = np.asarray(p_torr, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        x = np.log(np.where(p > 0, p, np.nan) * PA_PER_TORR)
        t = np.where(p >= LAMBDA_TORR, _poly(x, *_HI), _poly(x, *_LO))
    return np.where((t >= T_MIN) & (t <= T_MAX) & (p >= P_MIN), t, np.nan)


P_MIN = 0.1  # Torr; below this the low-range polynomial is no longer monotonic (T(0.1 Torr) = 0.985 K)
_GRID_P = np.geomspace(P_MIN, 1500.0, 20000)
_GRID_T = its90_t(_GRID_P)
_OK = ~np.isnan(_GRID_T)


def its90_p(t_k) -> np.ndarray:
    """Saturated He-4 pressure (Torr) at temperature `t_k`; NaN outside 1.0-5.0 K."""
    t = np.asarray(t_k, dtype=float)
    p = np.exp(np.interp(t, _GRID_T[_OK], np.log(_GRID_P[_OK])))
    return np.where((t >= T_MIN) & (t <= T_MAX), p, np.nan)
