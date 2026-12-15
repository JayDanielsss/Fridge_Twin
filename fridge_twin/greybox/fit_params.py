"""The parameters the stage-1 fit moves (#41), their bounds, and the map between the optimiser's vector and `GreyBoxParams`.

Every entry is one scalar with a lower and upper bound, a prior (its value in `GreyBoxParams()` unless `start` says the
fit starts elsewhere) and a transform: `log` parameters are optimised as ln(value), so a 3x error costs the same in
either direction; the others are linear. The optimiser works in `u` (the transformed values); `prior_sigma` is the
width, in `u` units, of a loose Gaussian prior around the prior value, which keeps weakly identified knots from
wandering (it only matters where the data are silent).

Valve flow curves C_v(theta) are monotone by construction: four non-negative increments at the knots 0.5, 1, 2 and 3
turns (units of 1e-8 m2) are summed into the curve there, and the knots at 1.5 and 2.5 turns sit halfway between their
neighbours. The GV-bypass conductance keeps its #37 shape (read from hold minutes) times one fitted scale; its
viscous-flow pressure `gvb_p_visc_torr` is fitted too. One shared set for L06 and L07: nothing here is per load.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from .params import VALVE_KNOTS_TURNS, GreyBoxParams

CV_UNIT = 1.0e-8                       # m2: the valve increments are in these
FREE_KNOTS = (0.5, 1.0, 2.0, 3.0)      # turns where the C_v curve gets its own (non-negative) increment


@dataclass(frozen=True)
class Spec:
    name: str
    lo: float
    hi: float
    log: bool = False
    start: float | None = None          # where the fit starts, if not the prior
    sigma: float | None = None          # width of the loose prior in u units (default: ln 4 for log, a quarter of the range)
    note: str = ""

    def to_u(self, v: float) -> float:
        return math.log(v) if self.log else float(v)

    def from_u(self, u: float) -> float:
        return math.exp(u) if self.log else float(u)

    @property
    def u_lo(self) -> float:
        return self.to_u(self.lo)

    @property
    def u_hi(self) -> float:
        return self.to_u(self.hi)

    @property
    def u_sigma(self) -> float:
        return self.sigma if self.sigma is not None else (math.log(4.0) if self.log else 0.25 * (self.hi - self.lo))

    @property
    def u_step(self) -> float:
        """Finite-difference step in u: 3 % of the value for log parameters, 1 % of the range for linear ones."""
        return 0.03 if self.log else 0.01 * (self.hi - self.lo)


def _valve_specs(prefix: str, hi: float) -> list[Spec]:
    return [Spec(f"{prefix}_inc_{k:g}", 0.0, hi, note=f"{prefix} C_v increment at {k:g} turns (1e-8 m2)")
            for k in FREE_KNOTS]


SPECS: tuple[Spec, ...] = (
    *_valve_specs("rv", 60.0), *_valve_specs("bv", 80.0),
    Spec("du_torr", 0.0, 400.0, note="U-tube drop between the magnet-return gauge and the separator liquid side"),
    Spec("vapour_fraction", 0.01, 0.15, note="transfer vapour fraction x (Jay: small, bounded)", sigma=0.07),
    Spec("hx_effectiveness", 0.0, 1.0, sigma=0.5),
    Spec("q0_w", 0.05, 1.5, log=True, sigma=1.5, note="environmental heat load (prior 0.2 W, ASME; fitted freely)"),
    Spec("gvb_scale", 0.1, 10.0, log=True, note="scale on the GV-bypass conductance knots"),
    Spec("gvb_p_visc_torr", 0.1, 20.0, log=True),
    Spec("wall_k3_j_k4", 2.0e-4, 2.0e-2, log=True),
    Spec("wall_h_w_k", 0.1, 300.0, log=True),
    Spec("wall_g_bath_w_k", 1.0e-4, 5.0e-2, log=True),
    Spec("wall_gas_effectiveness", 0.005, 1.0, log=True),
    Spec("probe_bottom_l", -0.5, 0.5, sigma=0.3),
    Spec("probe_top_l", 1.5, 3.5, sigma=0.5),
    Spec("main_return_offset_slm", 0.7, 1.1, sigma=0.2, note="flowmeter zero offset (Jay: ~0.8-1 slm), kept narrow so it cannot absorb a flow misfit"),
    Spec("fridge_100_offset_torr", 0.0, 0.6, sigma=0.1),
    Spec("gas_leak_slm", 0.0, 0.3, start=0.03, sigma=0.1),
    # The manifold (volume, recovery cap and knee, gauge offset) is not fitted: the first fit ran its volume and cap
    # to their bounds while the manifold loss stayed flat (~6.4k), so the data do not identify them. They stay at the
    # #40 follow-up priors (100 L, 1500 slm, 0.6 psi, 0 psi; Jay, 2026-12-15).
)
NAMES = tuple(s.name for s in SPECS)


def _cv_increments(curve: tuple[float, ...]) -> list[float]:
    """The increments (units of CV_UNIT) at FREE_KNOTS that reproduce `curve` there."""
    at = [curve[VALVE_KNOTS_TURNS.index(k)] / CV_UNIT for k in FREE_KNOTS]
    return [b - a for a, b in zip([0.0] + at, at)]


def _cv_curve(incs: list[float]) -> tuple[float, ...]:
    """C_v at the seven fixed knots from the four increments (the 1.5 and 2.5 knots halfway between neighbours)."""
    c = dict(zip(FREE_KNOTS, np.cumsum(incs) * CV_UNIT))
    full = {0.0: 0.0, **c, 1.5: 0.5 * (c[1.0] + c[2.0]), 2.5: 0.5 * (c[2.0] + c[3.0])}
    return tuple(float(full[k]) for k in VALVE_KNOTS_TURNS)


def to_values(p: GreyBoxParams) -> dict[str, float]:
    """The fitted parameters' physical values of `p` (the prior values when `p` is the prior)."""
    v = {}
    for prefix, curve in (("rv", p.rv_cv_m2), ("bv", p.bv_cv_m2)):
        v.update({f"{prefix}_inc_{k:g}": x for k, x in zip(FREE_KNOTS, _cv_increments(curve))})
    for s in SPECS:
        if s.name not in v:
            v[s.name] = 1.0 if s.name == "gvb_scale" else float(getattr(p, s.name))
    return v


def apply_values(base: GreyBoxParams, v: dict[str, float]) -> GreyBoxParams:
    """`base` with the fitted values `v` (physical units) put in."""
    kw = {n: v[n] for n in NAMES if "_inc_" not in n and n != "gvb_scale"}
    kw["rv_cv_m2"] = _cv_curve([v[f"rv_inc_{k:g}"] for k in FREE_KNOTS])
    kw["bv_cv_m2"] = _cv_curve([v[f"bv_inc_{k:g}"] for k in FREE_KNOTS])
    kw["gvb_cond_lmin"] = tuple(c * v["gvb_scale"] for c in base.gvb_cond_lmin)
    return replace(base, **kw)


def prior_u(base: GreyBoxParams) -> np.ndarray:
    """The prior (the dataclass defaults) in u units."""
    v = to_values(base)
    return np.array([s.to_u(min(max(v[s.name], s.lo), s.hi)) for s in SPECS])


def start_u(base: GreyBoxParams) -> np.ndarray:
    """Where the fit starts: the prior, except where a spec says otherwise (clipped inside the bounds)."""
    v = to_values(base)
    return np.array([s.to_u(min(max(s.start if s.start is not None else v[s.name], s.lo), s.hi)) for s in SPECS])


def bounds_u() -> tuple[np.ndarray, np.ndarray]:
    return np.array([s.u_lo for s in SPECS]), np.array([s.u_hi for s in SPECS])


def u_to_values(u: np.ndarray) -> dict[str, float]:
    return {s.name: s.from_u(x) for s, x in zip(SPECS, u)}


def u_to_params(u: np.ndarray, base: GreyBoxParams) -> GreyBoxParams:
    return apply_values(base, u_to_values(u))


def prior_residuals(u: np.ndarray, u0: np.ndarray) -> np.ndarray:
    """The loose Gaussian prior as residuals, (u - u_prior) / sigma."""
    return np.array([(x - x0) / s.u_sigma for s, x, x0 in zip(SPECS, u, u0)])
