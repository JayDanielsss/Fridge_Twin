"""Saturated He-4 properties, 1.0-5.1 K, as fast scalar lookups for the grey-box physics.

Vapour pressure is the ITS-90 curve of `fridge_twin.dataset.vapour` (so a wet bath sits exactly on the curve the
dataset uses to derive bath temperature). Density and enthalpy come from a small table:

- 2.2-5.1 K: NIST Chemistry WebBook, saturation properties of helium (Ortiz-Vega et al. EOS, the WebBook's
  default reference state), fetched 2026-12-14, 0.1 K steps, rounded as printed there.
- 1.0-2.15 K (He II, below the WebBook's 2.1768 K lower limit): liquid density and entropy after Donnelly &
  Barenghi, J. Phys. Chem. Ref. Data 27, 1217 (1998), rounded; liquid enthalpy integrated as h = int T dS down from
  the 2.2 K NIST value (0.20 J/g taken across the lambda peak); latent heat from Clausius-Clapeyron with the ITS-90
  dP/dT and a second-virial vapour (B = -182 cm3/mol at 2.2 K, matched to NIST's vapour density there, scaled
  as T^-1.2). The 2.2 K row reproduces NIST to 0.2 %. Accuracy below 2.2 K: a few percent, ample for the priors.

The table is resampled once at import onto a uniform grid, so every lookup is O(1) pure Python (the 5 s sub-steps
call these a few dozen times per environment step). Temperatures outside the table are clamped to its ends.
"""

from __future__ import annotations

import math

import numpy as np

from ..dataset.vapour import T_MAX, T_MIN, its90_p

M_HE = 4.002602e-3          # kg/mol
R_GAS = 8.314462            # J/(mol K)
PA_PER_TORR = 133.322368
RHO_STP_G_L = 0.1785        # g/L, He gas at 0 C and 1 atm: the flowmeters' standard litre (ASME paper: 0.179)
RHO_DRAW_KG_M3 = 125.14     # kg/m3, LHe at 4.2 K (NIST): converts the mass taken from the magnet to litres drawn

# T (K), rho_l (kg/m3), rho_v (kg/m3), h_l (J/g), h_v (J/g)
_TABLE = (
    # He II: Donnelly & Barenghi 1998 + Clausius-Clapeyron (see module doc)
    (1.00, 145.13, 0.00750, -9.514, 10.586),
    (1.10, 145.13, 0.01665, -9.494, 11.131),
    (1.20, 145.14, 0.03280, -9.460, 11.655),
    (1.30, 145.16, 0.05875, -9.409, 12.141),
    (1.40, 145.19, 0.09768, -9.335, 12.677),
    (1.50, 145.23, 0.15300, -9.233, 13.183),
    (1.60, 145.29, 0.22802, -9.094, 13.647),
    (1.70, 145.37, 0.32587, -8.912, 14.100),
    (1.80, 145.48, 0.44953, -8.676, 14.559),
    (1.90, 145.62, 0.60154, -8.361, 15.012),
    (2.00, 145.80, 0.78340, -7.946, 15.414),
    (2.10, 146.03, 0.99474, -7.368, 15.766),
    (2.15, 146.15, 1.11067, -6.986, 15.944),
    # NIST WebBook
    (2.20, 145.99, 1.2318, -6.7855, 15.960),
    (2.30, 145.76, 1.4995, -6.4972, 16.368),
    (2.40, 145.38, 1.8014, -6.2368, 16.763),
    (2.50, 144.88, 2.1395, -5.9884, 17.143),
    (2.60, 144.29, 2.5160, -5.7427, 17.509),
    (2.70, 143.62, 2.9333, -5.4940, 17.858),
    (2.80, 142.88, 3.3936, -5.2387, 18.192),
    (2.90, 142.07, 3.8994, -4.9745, 18.508),
    (3.00, 141.20, 4.4535, -4.6994, 18.807),
    (3.10, 140.27, 5.0589, -4.4123, 19.087),
    (3.20, 139.27, 5.7188, -4.1119, 19.348),
    (3.30, 138.22, 6.4370, -3.7972, 19.588),
    (3.40, 137.09, 7.2176, -3.4673, 19.807),
    (3.50, 135.90, 8.0656, -3.1212, 20.003),
    (3.60, 134.64, 8.9863, -2.7576, 20.175),
    (3.70, 133.30, 9.9864, -2.3754, 20.321),
    (3.80, 131.88, 11.073, -1.9731, 20.439),
    (3.90, 130.36, 12.257, -1.5491, 20.527),
    (4.00, 128.74, 13.548, -1.1013, 20.582),
    (4.10, 127.00, 14.960, -0.62741, 20.600),
    (4.20, 125.14, 16.511, -0.12442, 20.577),
    (4.30, 123.11, 18.222, 0.41138, 20.507),
    (4.40, 120.91, 20.124, 0.98481, 20.383),
    (4.50, 118.49, 22.255, 1.6022, 20.196),
    (4.60, 115.80, 24.670, 2.2723, 19.933),
    (4.70, 112.76, 27.449, 3.0075, 19.574),
    (4.80, 109.26, 30.713, 3.8270, 19.093),
    (4.90, 105.08, 34.666, 4.7632, 18.444),
    (5.00, 99.841, 39.707, 5.8799, 17.537),
    (5.10, 92.498, 46.850, 7.3471, 16.160),
)
TABLE = np.array(_TABLE)

# ------------------------------------------------------------------ uniform grids for O(1) lookups

_T0, _DT = 1.0, 0.001
_T_GRID = np.arange(_T0, 5.1 + _DT / 2, _DT)
_N = len(_T_GRID)
_RHO_L = np.interp(_T_GRID, TABLE[:, 0], TABLE[:, 1]).tolist()
_RHO_V = np.exp(np.interp(_T_GRID, TABLE[:, 0], np.log(TABLE[:, 2]))).tolist()   # ~exponential in T
_H_L = np.interp(_T_GRID, TABLE[:, 0], TABLE[:, 3]).tolist()
_H_V = np.interp(_T_GRID, TABLE[:, 0], TABLE[:, 4]).tolist()

# vapour pressure: log P on a fine grid over the ITS-90 range
_PT0, _PDT = T_MIN, 0.0005
_PT_GRID = np.arange(T_MIN, T_MAX + _PDT / 2, _PDT)
_LOGP = np.log(its90_p(np.clip(_PT_GRID, T_MIN, T_MAX))).tolist()
_PN = len(_LOGP)


def _lookup(grid: list, t: float, t0: float = _T0, dt: float = _DT, n: int = _N) -> float:
    x = (t - t0) / dt
    if x <= 0.0:
        return grid[0]
    i = int(x)
    if i >= n - 1:
        return grid[n - 1]
    f = x - i
    return grid[i] + f * (grid[i + 1] - grid[i])


def rho_l(t: float) -> float:
    """Saturated liquid density, kg/m3."""
    return _lookup(_RHO_L, t)


def rho_v(t: float) -> float:
    """Saturated vapour density, kg/m3."""
    return _lookup(_RHO_V, t)


def h_l(t: float) -> float:
    """Saturated liquid enthalpy, J/g (NIST reference state)."""
    return _lookup(_H_L, t)


def h_v(t: float) -> float:
    """Saturated vapour enthalpy, J/g."""
    return _lookup(_H_V, t)


def latent(t: float) -> float:
    """Latent heat of vaporisation h_v - h_l, J/g."""
    return h_v(t) - h_l(t)


def c_l(t: float) -> float:
    """Heat capacity of the saturated liquid dh_l/dT, J/(g K), from the table (the lambda peak is smoothed over the
    2.15-2.2 K interval)."""
    x = (min(max(t, _T0), 5.1) - _T0) / _DT
    i = min(int(x), _N - 2)
    return (_H_L[i + 1] - _H_L[i]) / _DT


def p_sat_torr(t: float) -> float:
    """ITS-90 saturation pressure, Torr (clamped to 1.0-5.0 K)."""
    return math.exp(_lookup(_LOGP, t, _PT0, _PDT, _PN))


def dpsat_dt_torr(t: float) -> float:
    """dP_sat/dT, Torr/K (clamped)."""
    x = (min(max(t, _PT0), T_MAX) - _PT0) / _PDT
    i = min(int(x), _PN - 2)
    return (math.exp(_LOGP[i + 1]) - math.exp(_LOGP[i])) / _PDT


def gas_density_kg_m3(p_torr: float, t_k: float) -> float:
    """Ideal-gas He density at pressure and temperature (the pumped gas at room temperature)."""
    return p_torr * PA_PER_TORR * M_HE / (R_GAS * t_k)
