"""Fit the level-resistor thermometer curves and their dry nodes on train (L06 + L07) minutes (#38).

`python -m fridge_twin.greybox resistors` runs `fit` and writes outputs/greybox/resistor_curves.csv (the model plus
per-sensor residuals). Only `train.parquet` rows with `lbl__split == "train"` are read; L08 is reserved for #8.

1. Wet curves, `ln R = a + b T^-1/4` anchored at 1000 Ohm at 300 K (resistors.py), one slope per sensor, robust
   least squares in ln R against the bath temperature `der__fridge_t_k`, on hold / production / boil-off minutes
   (the ADR-0006 rule) where the sensor is submerged:
   - Heat-Ex Bottom: wet by the ADR-0006 threshold; Ann-Plate Top: the same minutes (it sits below Heat-Ex Bottom,
     so it is covered whenever Heat-Ex Bottom is);
   - Heat-Ex Top: those minutes where it also reads >= 1400 Ohm (labels `wet_ohm`) at a bath <= 2.2 K: it is noisy
     and rarely wet, and above ~2 K a wet Heat-Ex Top reads under 1400 Ohm, so the fixed threshold would keep only
     its noise there (ADR-0006).
   - Separator Top and Baffle Top are never covered in L06 + L07 (Separator Top peaks at 1290 Ohm, where a wet chip
     would read ~1430): they take the median slope of the three (the same RCWP part).
   - Separator Bottom (faulty, 64-70 Ohm): its own free (a, b), fitted against Separator Top's temperature (both sit
     on the separator's outside wall; their readings move together, ADR-0003 amendment).
   For comparison the CSV also gives the residuals of a free (a, b) fit and of an anchored quadratic in ln T.
2. Dry nodes of the wall sensors: on minutes where a sensor reads 30 Ohm (ADR-0006's margin) or more under its wet
   curve, the node's equilibrium with the recorded flows (Main Return = nose exhaust) is fitted to the reading (G);
   then the lag `tau_s` is picked on a grid by replaying each episode minute by minute (submerged minutes reset the
   sensor to the bath).
3. The shared separator node (Separator Top and Bottom are one thermal place, Jay 2026-12-14): its equilibrium fitted
   to both readings at once, in T^(-1/4) (ln R / b), so the two scales weigh alike; then one lag for both. First
   cooled by the separator gas alone (G); the nose exhaust is added (G and the separator-gas weight, the exhaust at
   weight 1: only the ratios are identifiable) only if it cuts the residual by more than `SEP_EXHAUST_GAIN`.
4. Baffle node: the same on Baffle Top, fitting G and the exhaust weight (the separator gas has weight 1), then the
   heat capacity on a grid.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from ..labels.wet import MARGIN_OHM, hx_bot_threshold
from .baffle import CP_HE_J_PER_KG_K, BaffleNode
from .resistors import (SENSOR, SENSORS, T_ANCHOR_K, T_LOCAL_RANGE_K, X_ANCHOR, ResistorModel, SensorCurve,
                        SeparatorNode, anchored_a)

WET_MODES = ("hold", "production", "boiloff")
HEATEX_TOP_WET_OHM = 1400.0
HEATEX_TOP_MAX_T_K = 2.2
SLM_KG_S = 0.1785e-3 / 60.0                # kg/s per slm (helium.RHO_STP_G_L)
SEP_EXHAUST_GAIN = 0.10                    # the exhaust joins the separator node if it cuts the rms by > 10 %
TAU_GRID_S = (0.0, 60.0, 120.0, 300.0, 600.0, 1200.0, 1800.0, 3600.0, 5400.0, 7200.0, 10800.0, 14400.0, 21600.0)
C_GRID_J_PER_K = (3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0, 1e4, 3e4, 1e5)


def load_train(dataset: Path) -> pd.DataFrame:
    f = pd.read_parquet(Path(dataset) / "train.parquet")
    f = f[f["lbl__split"] == "train"]
    if not set(f["ctx__load"].dropna()) <= {"L06", "L07"}:
        raise ValueError("train split holds a load other than L06 / L07")
    return f[f["lbl__mode"] != "excluded"]


# ------------------------------------------------------------------ wet curves


def _stats(resid_ohm: np.ndarray, prefix: str) -> dict:
    r = np.abs(resid_ohm)
    return {f"{prefix}_rms_ohm": float(np.sqrt(np.mean(resid_ohm ** 2))) if len(r) else math.nan,
            f"{prefix}_mae_ohm": float(np.mean(r)) if len(r) else math.nan,
            f"{prefix}_p95_abs_ohm": float(np.quantile(r, 0.95)) if len(r) else math.nan}


def fit_anchored_slope(t_k: np.ndarray, r_ohm: np.ndarray) -> tuple[float, dict]:
    """Slope b of the anchored curve (robust, in ln R) and its residuals, beside the free and quadratic forms."""
    y = np.log(r_ohm)
    u = t_k ** -0.25 - X_ANCHOR
    b = least_squares(lambda p: p[0] * u - (y - math.log(1000.0)), [0.5], loss="soft_l1", f_scale=0.01).x[0]
    st = _stats(1000.0 * np.exp(b * u) - r_ohm, "wet")
    free = least_squares(lambda p: p[0] + p[1] * t_k ** -0.25 - y, [6.5, 0.5], loss="soft_l1", f_scale=0.01).x
    v = np.log(t_k) - math.log(T_ANCHOR_K)
    quad = least_squares(lambda c: c[0] * v + c[1] * v * v - (y - math.log(1000.0)), [-0.1, 0.0],
                         loss="soft_l1", f_scale=0.01).x
    st["free_form_rms_ohm"] = float(np.sqrt(np.mean((np.exp(free[0] + free[1] * t_k ** -0.25) - r_ohm) ** 2)))
    st["quad_ln_t_rms_ohm"] = float(np.sqrt(np.mean((1000.0 * np.exp(quad[0] * v + quad[1] * v * v) - r_ohm) ** 2)))
    return float(b), st


def wet_masks(f: pd.DataFrame) -> dict[str, pd.Series]:
    t = f["der__fridge_t_k"]
    ok = f["lbl__mode"].isin(WET_MODES) & t.notna()
    hxb = ok & (f["obs__heat_ex_bottom_ohm"] >= hx_bot_threshold(t, HEATEX_TOP_WET_OHM))
    hxt = hxb & (f["obs__heat_ex_top_ohm"] >= HEATEX_TOP_WET_OHM) & (t <= HEATEX_TOP_MAX_T_K)
    return {"ann_plate_top": hxb & f["obs__ann_plate_top_ohm"].notna(), "heat_ex_bottom": hxb, "heat_ex_top": hxt}


def fit_curves(f: pd.DataFrame) -> tuple[dict[str, SensorCurve], dict[str, dict]]:
    t = f["der__fridge_t_k"]
    curves, stats = {}, {}
    for name, mask in wet_masks(f).items():
        b, st = fit_anchored_slope(t[mask].to_numpy(float), f.loc[mask, SENSOR[name].channel].to_numpy(float))
        curves[name] = SensorCurve(anchored_a(b), b)
        stats[name] = {"slope_source": "wet fit", "wet_minutes": int(mask.sum()), **st}
    pooled = float(np.median([c.b for c in curves.values()]))
    for name in ("separator_top", "baffle_top"):
        curves[name] = SensorCurve(anchored_a(pooled), pooled)
        stats[name] = {"slope_source": "median wet slope (never wet in train)", "wet_minutes": 0}
    st = f["obs__separator_top_ohm"].to_numpy(float)
    sb = f["obs__separator_bottom_ohm"].to_numpy(float)
    t_st = np.array([curves["separator_top"].t_k(r) for r in st])
    ok = np.isfinite(t_st) & (sb > 0)
    x, y = t_st[ok] ** -0.25, np.log(sb[ok])
    b, a = np.polyfit(x, y, 1)
    curves["separator_bottom"] = SensorCurve(float(a), float(b))
    stats["separator_bottom"] = {"slope_source": "own scale, against Separator Top's temperature",
                                 "wet_minutes": 0, **_stats(np.exp(a + b * x) - sb[ok], "scale")}
    return curves, stats


# ------------------------------------------------------------------ dry nodes


def _equilibrium(g: float, streams, t_top: float) -> tuple[np.ndarray, np.ndarray]:
    """Vectorised baffle.equilibrium_of: (T_eq, k) per minute; streams are (kg/s array, inlet K)."""
    k, q = g, g * t_top
    for m, t_in in streams:
        k = k + CP_HE_J_PER_KG_K * m
        q = q + CP_HE_J_PER_KG_K * m * t_in
    return q / k, k


def _r(curve: SensorCurve, t: np.ndarray) -> np.ndarray:
    return np.exp(curve.a + curve.b * np.clip(t, *T_LOCAL_RANGE_K) ** -0.25)


def _t_inv(curve: SensorCurve, r: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        u = (np.log(np.where(r > 0, r, np.nan)) - curve.a) / curve.b
        return np.clip(np.where(u > 0, u, 1e-9) ** -4.0, *T_LOCAL_RANGE_K)


def simulate_lag(t_first: np.ndarray, t_eq: np.ndarray, wet: np.ndarray, t_bath: np.ndarray, decay: np.ndarray,
                 start: np.ndarray) -> np.ndarray:
    """Minute-by-minute T_local: each episode starts from its first reading (or its node), wet minutes sit at the
    bath, dry ones relax toward t_eq by the per-minute `decay` factor."""
    out = np.empty(len(t_eq))
    t = math.nan
    for i in range(len(t_eq)):
        if start[i] or not math.isfinite(t):
            t = t_first[i] if math.isfinite(t_first[i]) else t_eq[i]
        if wet[i]:
            t = t_bath[i]
        else:
            t = t_eq[i] + (t - t_eq[i]) * decay[i]
        out[i] = t
    return out


class _Data:
    """The flows and bath temperature per minute, as the twin sees them."""

    def __init__(self, f: pd.DataFrame):
        self.f = f
        self.exh = f["obs__main_return_slm"].clip(lower=0).fillna(0.0).to_numpy(float) * SLM_KG_S
        self.sep = f["obs__separator_return_slm"].clip(lower=0).fillna(0.0).to_numpy(float) * SLM_KG_S
        self.t = f["der__fridge_t_k"].to_numpy(float)
        # dry or warm minutes have no saturation temperature: the twin keeps the last bath temperature
        self.t_gas = f["der__fridge_t_k"].groupby(f["lbl__episode_id"]).ffill().fillna(4.2).to_numpy(float)
        ep = f["lbl__episode_id"].to_numpy()
        self.start = np.r_[True, ep[1:] != ep[:-1]]


def _grid_lag(d: _Data, curve: SensorCurve, r: np.ndarray, t_eq: np.ndarray, wet: np.ndarray, dry: np.ndarray,
              decays: dict) -> tuple[float, dict]:
    """Pick the grid value whose replay fits the dry readings best; return it and the residual statistics."""
    t_first = _t_inv(curve, r)
    best = None
    for key, decay in decays.items():
        res = _r(curve, simulate_lag(t_first, t_eq, wet, d.t, decay, d.start))[dry] - r[dry]
        rms = float(np.sqrt(np.mean(res ** 2)))
        if best is None or rms < best[1]:
            best = (key, rms, res)
    return best[0], _stats(best[2], "dry")


def fit_dry_node(d: _Data, name: str, curve: SensorCurve, t_sep_k: float, t_top_k: float) -> tuple[SensorCurve, dict]:
    s = SENSOR[name]
    r = d.f[s.channel].to_numpy(float)
    ok_t = np.isfinite(d.t)
    wet = ok_t & (r >= _r(curve, np.where(ok_t, d.t, 1.0)) - MARGIN_OHM) & (s.node == "wall")   # never covered:
    # the separator sensors (they never read near their wet curve in train; Separator Bottom's 30 Ohm margin
    # would be half its scale)
    dry = ~wet & np.isfinite(r) & (r > 0)
    w_sep = s.node == "separator"

    def t_eq(p):
        streams = [(d.exh, d.t_gas)] + ([(p[1] * d.sep, t_sep_k)] if w_sep else [])
        return _equilibrium(math.exp(p[0]), streams, t_top_k)[0]

    x0, lo, hi = ([math.log(0.01), 0.5], [math.log(1e-5), 0.0], [math.log(10.0), 1.0]) if w_sep else \
        ([math.log(0.01)], [math.log(1e-5)], [math.log(10.0)])
    p = least_squares(lambda p: _r(curve, t_eq(p))[dry] - r[dry], x0, bounds=(lo, hi), loss="soft_l1",
                      f_scale=10.0).x
    teq = t_eq(p)
    eq = _stats(_r(curve, teq)[dry] - r[dry], "dry_eq")
    decays = {tau: np.full(len(r), math.exp(-60.0 / tau) if tau > 0 else 0.0) for tau in TAU_GRID_S}
    tau, st = _grid_lag(d, curve, r, teq, wet, dry, decays)
    fitted = SensorCurve(curve.a, curve.b, g_w_per_k=float(math.exp(p[0])), w_sep=float(p[1]) if w_sep else 0.0,
                         w_exhaust=1.0, tau_s=float(tau))
    return fitted, {"dry_minutes": int(dry.sum()), **st, "dry_eq_rms_ohm": eq["dry_eq_rms_ohm"]}


def fit_separator_node(d: _Data, top: SensorCurve, bottom: SensorCurve, t_sep_k: float, t_top_k: float
                       ) -> tuple[SeparatorNode, dict, dict]:
    """The shared separator node, fitted to both separator readings; (node, Top stats, Bottom stats)."""
    sensors = [(SENSOR["separator_top"], top), (SENSOR["separator_bottom"], bottom)]
    r = [d.f[s.channel].to_numpy(float) for s, _ in sensors]
    ok = [np.isfinite(x) & (x > 0) for x in r]
    ln_r = [np.log(np.where(o, x, 1.0)) for x, o in zip(r, ok)]

    def resid(t: np.ndarray) -> np.ndarray:       # in T^-1/4: (ln R_model - ln R) / b, the same unit for both
        u = np.clip(t, *T_LOCAL_RANGE_K) ** -0.25
        return np.concatenate([((c.a + c.b * u - y) / c.b)[o] for (_, c), y, o in zip(sensors, ln_r, ok)])

    def t_eq(g: float, w_sep: float, w_exh: float) -> np.ndarray:
        return _equilibrium(g, [(w_sep * d.sep, t_sep_k), (w_exh * d.exh, d.t_gas)], t_top_k)[0]

    lo, hi = math.log(1e-5), math.log(10.0)
    gas = least_squares(lambda p: resid(t_eq(math.exp(p[0]), 1.0, 0.0)), [math.log(0.01)], bounds=([lo], [hi]),
                        loss="soft_l1", f_scale=0.005)
    both = least_squares(lambda p: resid(t_eq(math.exp(p[0]), p[1], 1.0)), [math.log(0.01), 0.5],
                         bounds=([lo, 0.0], [hi, 1.0]), loss="soft_l1", f_scale=0.005)
    rms = {k: float(np.sqrt(np.mean(v.fun ** 2))) for k, v in (("gas", gas), ("both", both))}
    if rms["both"] < (1.0 - SEP_EXHAUST_GAIN) * rms["gas"]:
        g, w_sep, w_exh = math.exp(both.x[0]), float(both.x[1]), 1.0
    else:
        g, w_sep, w_exh = math.exp(gas.x[0]), 1.0, 0.0
    teq = t_eq(g, w_sep, w_exh)
    wet = np.zeros(len(teq), bool)                # never covered in L06 + L07 (Separator Top peaks at 1290 Ohm)
    t_first = _t_inv(top, r[0])
    t_first = np.where(np.isfinite(t_first), t_first, _t_inv(bottom, r[1]))
    best = None
    for tau in TAU_GRID_S:
        decay = np.full(len(teq), math.exp(-60.0 / tau) if tau > 0 else 0.0)
        sim = simulate_lag(t_first, teq, wet, d.t, decay, d.start)
        score = float(np.sqrt(np.mean(resid(sim) ** 2)))
        if best is None or score < best[0]:
            best = (score, tau, sim)
    _, tau, sim = best
    stats = []
    for (s, c), x, o in zip(sensors, r, ok):
        eq = _stats(_r(c, teq)[o] - x[o], "dry_eq")
        stats.append({"dry_minutes": int(o.sum()), **_stats(_r(c, sim)[o] - x[o], "dry"),
                      "dry_eq_rms_ohm": eq["dry_eq_rms_ohm"],
                      "sep_node_gas_only_rms_x": rms["gas"], "sep_node_with_exhaust_rms_x": rms["both"]})
    return SeparatorNode(g_w_per_k=g, w_sep=w_sep, w_exhaust=w_exh, tau_s=float(tau)), stats[0], stats[1]


def fit_baffle(d: _Data, curve: SensorCurve, prior: BaffleNode) -> tuple[BaffleNode, dict]:
    r = d.f[SENSOR["baffle_top"].channel].to_numpy(float)
    dry = np.isfinite(r) & (r > 0)

    def eq(p):
        return _equilibrium(math.exp(p[0]), [(d.sep, prior.t_sep_k), (p[1] * d.exh, d.t_gas)], prior.t_top_k)

    p = least_squares(lambda p: _r(curve, eq(p)[0])[dry] - r[dry], [math.log(0.1), 0.5],
                      bounds=([math.log(1e-5), 0.0], [math.log(100.0), 1.0]), loss="soft_l1", f_scale=2.0).x
    teq, k = eq(p)
    st_eq = _stats(_r(curve, teq)[dry] - r[dry], "dry_eq")
    decays = {c: np.exp(-k * 60.0 / c) for c in C_GRID_J_PER_K}
    c, st = _grid_lag(d, curve, r, teq, np.zeros(len(r), bool), dry, decays)
    node = BaffleNode(g_w_per_k=float(math.exp(p[0])), w_exhaust=float(p[1]), c_j_per_k=float(c),
                      t_top_k=prior.t_top_k, t_sep_k=prior.t_sep_k)
    return node, {"dry_minutes": int(dry.sum()), **st, "dry_eq_rms_ohm": st_eq["dry_eq_rms_ohm"]}


def on_recording(f: pd.DataFrame, m: ResistorModel) -> pd.DataFrame:
    """The thermometer model driven by the recording instead of the twin: recorded Main Return, Separator Return and
    bath temperature, and a wall sensor submerged when its reading is within 30 Ohm of its wet curve. Separates the
    thermometer model's own error from the liquid physics' (a diagnostic; one column per resistor channel)."""
    d = _Data(f)
    out = {}
    for s in SENSORS:
        c = m.curves[s.name]
        r = f[s.channel].to_numpy(float)
        if s.node == "baffle":
            b = m.baffle
            t_eq, k = _equilibrium(b.g_w_per_k, [(d.sep, b.t_sep_k), (b.w_exhaust * d.exh, d.t_gas)], b.t_top_k)
            decay, wet = np.exp(-k * 60.0 / b.c_j_per_k), np.zeros(len(r), bool)
        elif s.node == "separator":               # the shared node, each sensor started from its own reading
            n = m.separator
            t_eq = _equilibrium(n.g_w_per_k, [(n.w_sep * d.sep, m.baffle.t_sep_k), (n.w_exhaust * d.exh, d.t_gas)],
                                m.baffle.t_top_k)[0]
            decay = np.full(len(r), math.exp(-60.0 / n.tau_s) if n.tau_s > 0 else 0.0)
            wet = np.zeros(len(r), bool)
        else:
            t_eq = _equilibrium(c.g_w_per_k, [(c.w_exhaust * d.exh, d.t_gas)], m.baffle.t_top_k)[0]
            decay = np.full(len(r), math.exp(-60.0 / c.tau_s) if c.tau_s > 0 else 0.0)
            ok_t = np.isfinite(d.t)
            wet = ok_t & (r >= _r(c, np.where(ok_t, d.t, 1.0)) - MARGIN_OHM) & (s.node == "wall")
        out[s.channel] = _r(c, simulate_lag(_t_inv(c, r), t_eq, wet, d.t, decay, d.start))
    return pd.DataFrame(out, index=f.index)


# ------------------------------------------------------------------ everything


def fit(f: pd.DataFrame, prior: BaffleNode | None = None) -> tuple[ResistorModel, list[dict]]:
    """The fitted model and one statistics row per sensor (for resistor_curves.csv)."""
    prior = prior or BaffleNode()
    f = f.sort_values(["lbl__episode_id"], kind="stable")
    curves, stats = fit_curves(f)
    d = _Data(f)
    for s in SENSORS:
        if s.node == "wall":
            curves[s.name], st = fit_dry_node(d, s.name, curves[s.name], prior.t_sep_k, prior.t_top_k)
            stats[s.name].update(st)
    sep, st_top, st_bottom = fit_separator_node(d, curves["separator_top"], curves["separator_bottom"],
                                                prior.t_sep_k, prior.t_top_k)
    stats["separator_top"].update(st_top)
    stats["separator_bottom"].update(st_bottom)
    node, st = fit_baffle(d, curves["baffle_top"], prior)
    stats["baffle_top"].update(st)
    for s in SENSORS:
        c = curves[s.name]
        stats[s.name].update(r_1p3k_ohm=c.r_ohm(1.3), r_2k_ohm=c.r_ohm(2.0), r_4k_ohm=c.r_ohm(4.0))
    rows = [{"sensor": s.name, **stats[s.name]} for s in SENSORS]
    return ResistorModel(curves={s.name: curves[s.name] for s in SENSORS}, baffle=node, separator=sep), rows
