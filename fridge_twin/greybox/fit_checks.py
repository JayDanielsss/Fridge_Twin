"""Checks run after the stage-1 fit (#41), each a small function of the fitted parameters.

- `hold_check`: the ASME paper's baseline, valves shut, a full nose held at 1.36 Torr: 4 slm of Main Return
  carries ~0.2 W away. The twin is held at 1.36 Torr by the GV bypass; its pumped slm and the heat that gas takes away
  (slm x latent heat) are compared with the paper's.
- `pump_down_check`: the dry fridge from 1 atm to 20 and 1.3 Torr (paper: 26 s and 4 min 14 s). Reported, not asserted.
- `manifold_check`: from replay traces, the highest twin manifold psi with a valve open per episode beside the
  recording's (#36: no false overpressure).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from . import helium, wall
from .params import GreyBoxParams
from .physics import Drive, State, advance_minute, slm

PAPER_HOLD_TORR, PAPER_HOLD_SLM, PAPER_HOLD_W = 1.36, 4.0, 0.2
PAPER_PUMP_DOWN_S = {20.0: 26.0, 1.3: 254.0}


def _hold(p: GreyBoxParams, theta: float, minutes: int = 120, v_l: float = 6.3) -> tuple[float, float, float]:
    """(end pressure Torr, Main Return slm, q_leak W) of a full nose held `minutes` with the valves shut."""
    t = 1.3
    s = State(m_sep=p.sep_max_kg, m_col=v_l * 1e-3 * helium.rho_l(t), t_bath=t, m_gas=0.0, f_sep=10.64)
    s.m_gas = wall.holdup_kg(helium.p_sat_torr(t), t, p)
    r = None
    for _ in range(minutes):
        r = advance_minute(s, Drive(0, 0, 0, 0, theta, theta, 10.0, 781.0), p)
        s = r.state
    return r.p_end_torr, r.main_return_slm, r.q_leak_w


def hold_check(p: GreyBoxParams) -> dict:
    """Bisect the GV position that holds 1.36 Torr and report the twin's baseline against the paper's."""
    lo, hi = 0.0, p.gvb_knots_turns[-1]
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        if _hold(p, mid, 60)[0] > PAPER_HOLD_TORR:
            lo = mid
        else:
            hi = mid
    theta = 0.5 * (lo + hi)
    pr, s_lm, q = _hold(p, theta)
    t = float(wall.its90_t(pr))
    watts = s_lm * helium.RHO_STP_G_L / 60.0 * helium.latent(t)         # g/s x J/g (latent in kJ/kg = J/g)
    return {"gvb_turns": theta, "pressure_torr": pr, "main_return_slm": s_lm, "heat_carried_w": watts, "q_leak_w": q,
            "paper_slm": PAPER_HOLD_SLM, "paper_w": PAPER_HOLD_W,
            "slm_ratio": s_lm / PAPER_HOLD_SLM, "w_ratio": watts / PAPER_HOLD_W}


def pump_down_check(p: GreyBoxParams) -> dict:
    return {"warm_293K": wall.pump_down_times_s(p, 293.15), "cold_80K": wall.pump_down_times_s(p, 80.0),
            "paper_s": PAPER_PUMP_DOWN_S}


def manifold_check(replay_dir: Path) -> pd.DataFrame:
    """Per episode, over minutes with a valve open (> 0.05 turns): max manifold psi of the twin and the recording."""
    rows = []
    for f in sorted(Path(replay_dir).glob("E*.parquet")):
        t = pd.read_parquet(f)
        op = (t["rec__act__rv_pos_turns"] > 0.05) | (t["rec__act__bv_pos_turns"] > 0.05)
        if not op.any():
            rows.append({"episode": f.stem, "valve_open_min": 0, "twin_max_psi": math.nan, "rec_max_psi": math.nan,
                         "twin_over_2_psi_min": 0})
            continue
        tw, rc = t.loc[op, "twin__obs__return_manifold_psi"], t.loc[op, "rec__obs__return_manifold_psi"]
        rows.append({"episode": f.stem, "valve_open_min": int(op.sum()), "twin_max_psi": float(tw.max()),
                     "rec_max_psi": float(rc.max()), "twin_over_2_psi_min": int((tw > 2.0).sum())})
    return pd.DataFrame(rows)
