"""Component count (parallel analysis) and lag selection (Ku, Storer & Georgakakis 1995)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from DPCA.core import DPCAModel, fit_matrix, fit_model, prepare, spe


def _eigs(X: np.ndarray) -> np.ndarray:
    """Eigenvalues (descending) of the correlation matrix of X's columns; zero-variance columns are dropped."""
    X = X[:, X.std(axis=0) > 0]
    if X.shape[1] == 0:
        return np.empty(0)
    if X.shape[1] == 1:
        return np.ones(1)
    return np.linalg.eigvalsh(np.corrcoef(X, rowvar=False))[::-1]


def parallel_analysis(Z: np.ndarray, n_perm: int = 20, q: float = 0.95, seed: int = 0) -> int:
    """Leading components whose correlation eigenvalue beats the q-quantile of the same rank
    from Z with every column independently permuted. Stops at the first rank that fails."""
    Z = np.asarray(Z, float)
    rng = np.random.default_rng(seed)
    obs = _eigs(Z)
    null = np.empty((n_perm, len(obs)))
    for i in range(n_perm):
        P = np.column_stack([rng.permutation(c) for c in Z.T])
        null[i] = _eigs(P)
    beat = obs > np.quantile(null, q, axis=0)
    return int(beat.argmin()) if not beat.all() else len(obs)


def _masked_lagged(df: pd.DataFrame, cols: list[str], segments: pd.Series, mask: pd.Series,
                   l: int) -> pd.DataFrame:
    return fit_matrix(df, cols, l, segments, mask)[1]


@dataclass
class LagChoice:
    L: int
    r_new: list[int]
    table: pd.DataFrame  # columns l, n_cols, n_relations, r_new


def choose_lag(df: pd.DataFrame, cols: list[str], segments: pd.Series, mask: pd.Series,
               l_max: int = 10, eps: float = 0.01) -> LagChoice:
    """Ku et al. lag selection. n_relations(l) = correlation eigenvalues < eps of the lag-l matrix
    (zero-variance columns dropped first); r_new(l) = n_relations(l) - sum_{i<l} (l-i+1) r_new(i).
    L = the largest l with r_new(l) > 0, else 0."""
    rows, r_new = [], []
    for l in range(l_max + 1):
        X = _masked_lagged(df, cols, segments, mask, l).to_numpy()
        n_rel = int((_eigs(X) < eps).sum())
        r = n_rel - sum((l - i + 1) * r_new[i] for i in range(l))
        r_new.append(r)
        rows.append({"l": l, "n_cols": X.shape[1], "n_relations": n_rel, "r_new": r})
    pos = [l for l, r in enumerate(r_new) if r > 0]
    return LagChoice(max(pos) if pos else 0, r_new, pd.DataFrame(rows))


def held_out(model: DPCAModel, df: pd.DataFrame, segments: pd.Series, mask: pd.Series,
             val_load: str) -> pd.DataFrame:
    """Lagged matrix of `val_load`'s masked minutes (windows fully inside), scaled by the model's scaler."""
    val_m = mask.reindex(df.index, fill_value=False).astype(bool) & (df["ctx__load"] == val_load)
    return prepare(model, df[model.cols].where(val_m), segments)


def validation_spe(df: pd.DataFrame, cols: list[str], segments: pd.Series, mask: pd.Series,
                   loads: tuple[str, ...] = ("L06", "L07"), l_max: int = 10) -> pd.DataFrame:
    """Mean SPE on the held-out load's masked rows, for every lag and ordered (fit, val) load pair;
    k per fold by parallel analysis (at least 1). Columns l, fit_load, val_load, mean_spe."""
    mask = mask.reindex(df.index, fill_value=False).astype(bool)
    rows = []
    for l in range(l_max + 1):
        for fit_load in loads:
            for val_load in loads:
                if fit_load == val_load:
                    continue
                fit_m = mask & (df["ctx__load"] == fit_load)
                k = max(1, parallel_analysis(_masked_lagged(df, cols, segments, fit_m, l).to_numpy()))
                model = fit_model(df, cols, l, k, segments, fit_m)
                X = held_out(model, df, segments, mask, val_load)
                rows.append({"l": l, "fit_load": fit_load, "val_load": val_load,
                             "mean_spe": float(spe(model, X).mean())})
    return pd.DataFrame(rows)
