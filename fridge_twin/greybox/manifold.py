"""The return side of the grey-box twin (#40): the helium return manifold and the return-line gauges.

P&ID F10123326: the separator gas (MFC1 -> DP1), the nose exhaust (GV bypass -> Roots stack -> 1 in He gas return)
and the magnet return (MFC2 -> RP4, and the MagRet bypass) all join one return manifold, which the recovery
compressor empties and the PSV400HE relief (3 psi) guards. So the manifold pressure is physics the agent can push on
(fill gas through Main Return) on top of a magnet-side disturbance it cannot (#36).

- Manifold: one gas volume V_man at room temperature, pressure P (psi above the recovery line's suction, >= 0):
      C dP/dt = Q_in - Q_out(P),   C = V_man / P_atm (standard litres per psi)
      Q_out(P) = q_cap (1 - exp(-P / p_c)) + g_relief max(P - P_relief, 0)
  The recovery line is a conductance (q_cap / p_c at low pressure) that saturates at the compressor's throughput
  q_cap (params.py gives the evidence for its value). Past 3 psi the relief opens: a second, steep conductance.
  Implicit Euler per sub-step (the lag is seconds at low pressure), so P >= 0 and no step can overshoot.
- Magnet-side flow above the MagRet-bypass meter's full scale (`magnet_side_flow_slm`): during magnet fills the
  meter pins at 443.74 slm, so the manifold would never see the true magnet-fill flow. For pinned minutes the inflow
  uses an estimate from the recording instead (the observation channel itself stays the recorded, pinned value).
- Main Return #1 psi: the manifold reading plus a drop along the main return line, as a fitted linear map.
- Separator Return Torr: the magnet-return pressure minus the flow-controller drop (grows with the separator flow).
  The MaxiGauge pins at 825.068 Torr: at or beyond the limit the twin reports the pin and flags it, as the dataset
  does. When the replayed magnet-return reading is itself pinned, its true value is unknown (>= 825), so the
  separator reading is pinned too (the recording is pinned in 98 % of those train minutes, and never otherwise).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from ..dataset.saturation import SATURATION
from .params import GreyBoxParams

PSI_PER_ATM = 14.6959
GAUGE_PIN_TORR = 825.068                                        # the MaxiGauge's pinned value in L06-L08
GAUGE_SAT_TORR = dict(SATURATION["obs__separator_return_torr"])["high"]   # the dataset's flag limit (824.9)
REPLAYED_FLOWS = ("obs__magnet_return_slm", "obs__magret_bypass_return_slm")
BYPASS = "obs__magret_bypass_return_slm"
BYPASS_FULL_SCALE_SLM = 443.74                                  # the MagRet-bypass meter's pinned value
BYPASS_SAT_SLM = dict(SATURATION[BYPASS])["high"]               # the dataset's flag limit (443.6)
BYPASS_SAT_LABEL = "lbl__sat_magret_bypass_return_slm_high"
OTHER_FLOWS = ("obs__main_return_slm", "obs__separator_return_slm", "obs__magnet_return_slm")  # metered inflows


def outflow_slm(p_psi: float, p: GreyBoxParams) -> float:
    """Q_out(P): recovery compressor (saturating conductance) plus the PSV400HE relief past its setting."""
    q = p.recovery_cap_slm * -math.expm1(-p_psi / p.recovery_p_c_psi)
    if p_psi > p.relief_psi:
        q += p.relief_slm_per_psi * (p_psi - p.relief_psi)
    return q


def _d_outflow(p_psi: float, p: GreyBoxParams) -> float:
    d = p.recovery_cap_slm / p.recovery_p_c_psi * math.exp(-p_psi / p.recovery_p_c_psi)
    return d + (p.relief_slm_per_psi if p_psi > p.relief_psi else 0.0)


def _solve(a: float, b: float, p: GreyBoxParams, guess: float) -> float:
    """The P >= 0 with a P + Q_out(P) = b (a >= 0, b >= 0): increasing in P, so one root; safeguarded Newton."""
    lo, hi = 0.0, p.relief_psi + b / p.relief_slm_per_psi             # the relief alone passes b at hi: a bracket
    x = min(max(guess, lo), hi)
    for _ in range(60):
        g = a * x + outflow_slm(x, p) - b
        if abs(g) < 1e-9 * max(b, 1.0):
            return x
        if g > 0:
            hi = x
        else:
            lo = x
        x_new = x - g / (a + _d_outflow(x, p))
        x = x_new if lo < x_new < hi else 0.5 * (lo + hi)
    return x


def capacitance_sl_per_psi(p: GreyBoxParams) -> float:
    return p.manifold_volume_l / PSI_PER_ATM


def advance_minute(p_psi: float, inflow_slm: float, p: GreyBoxParams) -> tuple[float, float]:
    """One minute at a constant inflow (slm; negative readings count as 0): (end pressure, minute-mean pressure)."""
    q = max(float(inflow_slm), 0.0) if math.isfinite(inflow_slm) else 0.0
    n = int(round(60.0 / p.substep_s))
    a = capacitance_sl_per_psi(p) / (60.0 / n / 60.0)                  # C / dt, with dt in minutes (flows in slm)
    x, total = max(p_psi, 0.0), 0.0
    for _ in range(n):
        x = _solve(a, a * x + q, p, x)
        total += x
    return x, total / n


def steady_psi(inflow_slm: float, p: GreyBoxParams) -> float:
    """The pressure at which the outflow matches a constant inflow."""
    return _solve(0.0, max(inflow_slm, 0.0), p, 0.0)


def main_return_1_psi(manifold_reading_psi: float, main_return_slm: float, p: GreyBoxParams) -> float:
    return p.mr1_offset_psi + p.mr1_manifold_gain * manifold_reading_psi + p.mr1_psi_per_slm * main_return_slm


def separator_return_torr(magnet_return_torr: float, separator_return_slm: float,
                          p: GreyBoxParams) -> tuple[float, bool]:
    """(reading, saturated): magnet return minus the flow-controller drop, pinned at the gauge limit."""
    if magnet_return_torr >= GAUGE_SAT_TORR:                           # censored input: true value unknown, >= 825
        return GAUGE_PIN_TORR, True
    v = magnet_return_torr - (p.sep_torr_offset + p.sep_torr_per_slm * max(separator_return_slm, 0.0))
    return (GAUGE_PIN_TORR, True) if v >= GAUGE_SAT_TORR else (v, False)


def bypass_pinned(frame: pd.DataFrame) -> np.ndarray:
    """Minutes where the MagRet-bypass meter sits at its full scale: the dataset's saturation label when the frame
    has it, else the dataset's rule (reading >= 443.6 slm)."""
    if BYPASS_SAT_LABEL in frame:
        return frame[BYPASS_SAT_LABEL].fillna(False).astype(bool).to_numpy()
    return (frame[BYPASS].to_numpy(float) >= BYPASS_SAT_SLM)


def magnet_side_flow_slm(frame: pd.DataFrame, p: GreyBoxParams) -> np.ndarray:
    """The true MagRet-bypass flow (slm) for the minutes its meter is pinned at 443.74 slm; NaN on the others (there
    the recorded reading is the flow). For the manifold inflow only, never as the observation channel.

    Estimate: the manifold balance solved for the inflow along the recording, minus the metered inflows,
        q = Q_out(P_rec) + C dP_rec/dt - (Main + Separator + Magnet Return, recorded),   at least 443.74 slm,
    with P_rec the recorded manifold minus the gauge offset and dP/dt its centred difference (one-sided at an episode
    edge or a gap). It is a replayed disturbance: it reads only the recording, never the twin, so fill gas the agent
    adds beyond the operator's still raises the twin's manifold on top of it.

    Why not from the context channels (L06 + L07 train, 494 pinned minutes): MagRet % is 100 % in nearly all of
    them, the magnet-return gauge is pinned at 825 Torr in most, and the magnet level's rate of change is
    anticorrelated with the manifold pressure (r = -0.4 over 9 min): during a magnet fill the liquid collects late,
    while the transfer's boil-off peaks early (cool-down). A mass-balance estimate (boil-off = level gain x (1/eta -
    1), eta ~ 0.5 from the ELOG dewar records, spread by the level's rate) explains none of the pinned manifold
    pressure (r ~ 0 against it). The recorded manifold is the only signal of the flow above full scale."""
    n = len(frame)
    pinned = bypass_pinned(frame)
    out = np.full(n, np.nan)
    if not pinned.any():
        return out
    x = np.clip(frame["obs__return_manifold_psi"].to_numpy(float) - p.manifold_offset_psi, 0.0, None)
    t = frame.index
    step_ok = np.ones(n - 1, bool) if not isinstance(t, pd.DatetimeIndex) else (np.diff(t.asi8) == 60_000_000_000)
    prev = np.r_[np.nan, np.where(step_ok, x[:-1], np.nan)]
    nxt = np.r_[np.where(step_ok, x[1:], np.nan), np.nan]
    both = np.isfinite(prev) & np.isfinite(nxt)
    dpdt = np.where(both, (nxt - prev) / 2.0, np.where(np.isfinite(nxt), nxt - x, x - prev))   # psi per minute
    q_out = np.array([outflow_slm(v, p) if math.isfinite(v) else math.nan for v in x])
    metered = sum(frame[c].clip(lower=0.0).fillna(0.0).to_numpy(float) for c in OTHER_FLOWS if c in frame)
    q = q_out + capacitance_sl_per_psi(p) * np.nan_to_num(dpdt) - metered
    q = np.where(np.isfinite(q), np.maximum(q, BYPASS_FULL_SCALE_SLM), BYPASS_FULL_SCALE_SLM)
    out[pinned] = q[pinned]
    return out


class ReturnSide:
    """The manifold state plus the last replayed magnet-side flows (held through gaps), for the backend."""

    def __init__(self, params: GreyBoxParams):
        self.params = params
        self.p_psi = 0.0
        self.flows = {c: 0.0 for c in REPLAYED_FLOWS}
        self.bypass_estimate = np.zeros(0)
        self.extras: dict[str, float] = {}

    def reset(self, obs: dict[str, float], bypass_estimate: np.ndarray | None = None) -> None:
        """Manifold from the first minute's reading (spec *Reset*); a gap starts at the steady state of its flows.
        `bypass_estimate` is `magnet_side_flow_slm` of the episode (NaN where the meter is not pinned)."""
        p = self.params
        self.bypass_estimate = np.zeros(0) if bypass_estimate is None else np.asarray(bypass_estimate, float)
        self.flows = {c: _finite(obs.get(c), 0.0) for c in REPLAYED_FLOWS}
        rec = obs.get("obs__return_manifold_psi", math.nan)
        if rec is None or math.isnan(rec):
            flows = dict(self.flows, **{BYPASS: self._bypass(0, self.flows[BYPASS])})
            q = sum(max(_finite(obs.get(c), 0.0), 0.0) for c in ("obs__main_return_slm", "obs__separator_return_slm"))
            self.p_psi = steady_psi(q + sum(max(v, 0.0) for v in flows.values()), p)
        else:
            self.p_psi = max(rec - p.manifold_offset_psi, 0.0)

    def _bypass(self, step: int, recorded_slm: float) -> float:
        """The MagRet-bypass flow into the manifold: the estimate where the meter is pinned, else the reading."""
        e = self.bypass_estimate
        return float(e[step]) if 0 <= step < len(e) and math.isfinite(e[step]) else recorded_slm

    def step(self, main_return_slm: float, separator_return_slm: float, recorded: dict[str, float],
             magnet_return_torr: float, step: int = -1) -> dict[str, float]:
        """Advance one minute (`step`: the episode minute, for the bypass estimate); return the three return-side
        observations (minute means)."""
        p = self.params
        self.flows = {c: _finite(recorded.get(c), self.flows[c]) for c in REPLAYED_FLOWS}
        bypass = self._bypass(step, self.flows[BYPASS])
        parts = (main_return_slm, separator_return_slm, self.flows["obs__magnet_return_slm"], bypass)
        q_in = sum(max(x, 0.0) for x in parts)
        self.p_psi, mean = advance_minute(self.p_psi, q_in, p)
        reading = mean + p.manifold_offset_psi
        sep_torr, sat = separator_return_torr(magnet_return_torr, separator_return_slm, p)
        self.extras = {"manifold_psi": self.p_psi, "manifold_in_slm": q_in,
                       "manifold_out_slm": outflow_slm(self.p_psi, p), "magret_bypass_in_slm": bypass,
                       "separator_return_saturated": float(sat)}
        return {"obs__return_manifold_psi": reading,
                "obs__main_return_1_psi": main_return_1_psi(reading, main_return_slm, p),
                "obs__separator_return_torr": sep_torr}


def _finite(v, fallback: float) -> float:
    return fallback if v is None or not math.isfinite(v) else float(v)
