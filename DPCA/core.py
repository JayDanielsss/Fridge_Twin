"""Dynamic PCA core (Ku et al. 1995): lagged matrix, scaler, model, T2 / SPE and their contributions."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from fridge_twin.obs_select.data import log_channels

MINUTE = pd.Timedelta(minutes=1)


def lagged(df: pd.DataFrame, cols: list[str], L: int, segments: pd.Series) -> pd.DataFrame:
    """Rows [x(t), x(t-1), ..., x(t-L)] (lag-major columns `c@k`), only where the L+1 minutes are
    consecutive, in one segment and non-NaN in every channel. The index is t."""
    X = df[cols].to_numpy(float)
    seg = segments.reindex(df.index).to_numpy()
    n = len(df)
    valid = ~np.isnan(X).any(axis=1)
    step = np.zeros(n, bool)  # step[i]: minute i continues minute i-1
    if n > 1:
        step[1:] = np.asarray((df.index[1:] - df.index[:-1]) == MINUTE) & (seg[1:] == seg[:-1])
    cum_broken = np.r_[0, np.cumsum(~step)]    # cum_broken[i+1]: broken steps among minutes 0..i
    cum_invalid = np.r_[0, np.cumsum(~valid)]
    pos = np.arange(L, n)
    # window [i-L, i]: its L steps are unbroken (minutes i-L+1..i) and all L+1 minutes are valid
    ok = ((cum_broken[pos + 1] - cum_broken[pos - L + 1]) == 0) & ((cum_invalid[pos + 1] - cum_invalid[pos - L]) == 0)
    pos = pos[ok]
    blocks = [X[pos - k] for k in range(L + 1)]
    names = [f"{c}@{k}" for k in range(L + 1) for c in cols]
    return pd.DataFrame(np.hstack(blocks) if len(pos) else np.empty((0, len(names))),
                        index=df.index[pos], columns=names)


@dataclass
class Scaler:
    """z-score per channel, after log10 on the channels the obs_select rule logs."""
    cols: list[str]
    logged: list[str]
    mean: pd.Series
    std: pd.Series

    @classmethod
    def fit(cls, raw: pd.DataFrame) -> Scaler:
        logged = log_channels(raw)
        z = _log(raw, logged)
        std = z.std().fillna(1.0)
        std = std.where(std >= 1e-12, 1.0)
        return cls(list(raw.columns), logged, z.mean(), std)

    def transform(self, raw: pd.DataFrame) -> pd.DataFrame:
        return (_log(raw[self.cols].astype(float), self.logged) - self.mean) / self.std

    def inverse(self, z: pd.DataFrame) -> pd.DataFrame:
        raw = z[self.cols] * self.std + self.mean
        raw[self.logged] = 10.0 ** raw[self.logged]
        return raw


def _log(raw: pd.DataFrame, logged: list[str]) -> pd.DataFrame:
    out = raw.astype(float).copy()
    for c in logged:
        out[c] = np.log10(out[c].where(out[c] > 0))
    return out


@dataclass
class DPCAModel:
    cols: list[str]
    L: int
    k: int
    scaler: Scaler
    loadings: np.ndarray  # p x p, columns are principal directions, strongest first
    eigvals: np.ndarray   # (p,) sample variance of each score on the fit rows
    center: np.ndarray    # (p,) column means of the lagged fit matrix, so fit-row scores average 0


def fit_matrix(df: pd.DataFrame, cols: list[str], L: int, segments: pd.Series,
               mask: pd.Series) -> tuple[Scaler, pd.DataFrame]:
    """Scaler fitted on masked minutes and the lagged z-scored matrix whose windows lie fully in the mask."""
    mask = mask.reindex(df.index, fill_value=False).astype(bool)
    scaler = Scaler.fit(df.loc[mask, cols])
    Z = scaler.transform(df[cols]).where(mask, np.nan)
    return scaler, lagged(Z, cols, L, segments)


def fit_model(df: pd.DataFrame, cols: list[str], L: int, k: int, segments: pd.Series,
              mask: pd.Series) -> DPCAModel:
    """Scaler on masked minutes; PCA (SVD) on lagged rows whose whole window is masked."""
    scaler, lag = fit_matrix(df, cols, L, segments, mask)
    Xf = lag.to_numpy()
    p = len(cols) * (L + 1)
    if len(Xf) <= p:
        raise ValueError(f"{len(Xf)} fit rows for {p} lagged columns")
    if not 1 <= k <= p:
        raise ValueError(f"k={k} outside 1..{p}")
    center = Xf.mean(axis=0)
    Xc = Xf - center
    _, _, Vt = np.linalg.svd(Xc, full_matrices=True)
    P = Vt.T
    return DPCAModel(list(cols), L, k, scaler, P, (Xc @ P).var(axis=0, ddof=1), center)


def prepare(m: DPCAModel, df: pd.DataFrame, segments: pd.Series) -> pd.DataFrame:
    """Scale then lag: the matrix every statistic takes."""
    return lagged(m.scaler.transform(df[m.cols]), m.cols, m.L, segments)


def scores(m: DPCAModel, Xlag: pd.DataFrame) -> np.ndarray:
    return (Xlag.to_numpy() - m.center) @ m.loadings


def _recon(m: DPCAModel, X: np.ndarray) -> np.ndarray:
    P = m.loadings[:, : m.k]
    return m.center + (X - m.center) @ P @ P.T


def reconstruct(m: DPCAModel, Xlag: pd.DataFrame) -> pd.DataFrame:
    """Current-minute block of the retained-subspace reconstruction, in raw units."""
    n = len(m.cols)
    z = pd.DataFrame(_recon(m, Xlag.to_numpy())[:, :n], index=Xlag.index, columns=m.cols)
    return m.scaler.inverse(z)


def t2(m: DPCAModel, Xlag: pd.DataFrame) -> pd.Series:
    t = scores(m, Xlag)[:, : m.k]
    return pd.Series((t**2 / m.eigvals[: m.k]).sum(axis=1), index=Xlag.index, name="t2")


def spe(m: DPCAModel, Xlag: pd.DataFrame) -> pd.Series:
    X = Xlag.to_numpy()
    return pd.Series(((X - _recon(m, X)) ** 2).sum(axis=1), index=Xlag.index, name="spe")


def _per_channel(m: DPCAModel, c: np.ndarray, index: pd.Index) -> pd.DataFrame:
    n = len(m.cols)
    return pd.DataFrame(c.reshape(len(c), m.L + 1, n).sum(axis=1), index=index, columns=m.cols)


def contributions(m: DPCAModel, Xlag: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(T2, SPE) contributions per channel, summed over lags; each row sums to the statistic.
    T2 uses the complete decomposition x * (P L^-1 P' x) (Alcala & Qin 2009)."""
    X = Xlag.to_numpy()
    Xc = X - m.center
    P = m.loadings[:, : m.k]
    t2_c = Xc * ((Xc @ P / m.eigvals[: m.k]) @ P.T)
    spe_c = (X - _recon(m, X)) ** 2
    return _per_channel(m, t2_c, Xlag.index), _per_channel(m, spe_c, Xlag.index)
