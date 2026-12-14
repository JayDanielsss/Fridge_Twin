"""Alarm limits (leave-one-load-out and textbook) and the consecutive-minute alarm rule."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from DPCA.core import MINUTE, fit_matrix, fit_model, spe, t2
from DPCA.select import held_out


@dataclass
class Limits:
    t2: float
    spe: float
    t2_textbook: float
    spe_textbook: float
    q: float


def _textbook(df: pd.DataFrame, cols: list[str], L: int, k: int, segments: pd.Series,
              mask: pd.Series, q: float) -> tuple[float, float]:
    """T2 (F distribution) and SPE (Jackson-Mudholkar) limits from the model fitted on the whole mask."""
    m = fit_model(df, cols, L, k, segments, mask)
    n = len(fit_matrix(df, cols, L, segments, mask)[1])
    t2_lim = k * (n**2 - 1) / (n * (n - k)) * stats.f.ppf(q, k, n - k) if n > k else float("nan")
    th1, th2, th3 = (float((m.eigvals[k:] ** i).sum()) for i in (1, 2, 3))
    if th1 <= 0 or th2 <= 0:
        return t2_lim, 0.0
    h0 = 1 - 2 * th1 * th3 / (3 * th2**2)
    ca = stats.norm.ppf(q)
    spe_lim = th1 * (ca * np.sqrt(2 * th2 * h0**2) / th1 + 1 + th2 * h0 * (h0 - 1) / th1**2) ** (1 / h0)
    return t2_lim, float(spe_lim)


def lolo_limits(df: pd.DataFrame, cols: list[str], L: int, k: int, segments: pd.Series,
                mask: pd.Series, loads: tuple[str, ...] = ("L06", "L07"), q: float = 0.99) -> Limits:
    """Empirical limits: q-quantile of T2 / SPE pooled over each load scored by the model fitted on the other.
    Textbook limits come from the model fitted on all masked rows."""
    mask = mask.reindex(df.index, fill_value=False).astype(bool)
    t_all, s_all = [], []
    for fit_load in loads:
        model = fit_model(df, cols, L, k, segments, mask & (df["ctx__load"] == fit_load))
        for val_load in loads:
            if val_load != fit_load:
                X = held_out(model, df, segments, mask, val_load)
                t_all.append(t2(model, X).to_numpy())
                s_all.append(spe(model, X).to_numpy())
    t_cat, s_cat = np.concatenate(t_all), np.concatenate(s_all)
    t2_tb, spe_tb = _textbook(df, cols, L, k, segments, mask, q)
    return Limits(float(np.quantile(t_cat, q)), float(np.quantile(s_cat, q)), t2_tb, spe_tb, q)


def alarms(t2: pd.Series, spe: pd.Series, lim: Limits, n_consec: int = 3) -> pd.Series:
    """True from the n_consec-th consecutive over-limit minute onward while the run lasts.
    Over = T2 or SPE above its limit (NaN is not over); a step other than one minute breaks the run."""
    over = ((t2 > lim.t2) | (spe.reindex(t2.index) > lim.spe)).to_numpy()
    idx = t2.index
    contiguous = np.r_[False, np.asarray((idx[1:] - idx[:-1]) == MINUTE)]
    run, out = 0, np.zeros(len(idx), bool)
    for i in range(len(idx)):
        if not over[i]:
            run = 0
        else:
            run = run + 1 if run and contiguous[i] else 1
        out[i] = run >= n_consec
    return pd.Series(out, index=idx, name="alarm")
