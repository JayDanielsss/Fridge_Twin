"""Spearman correlation clusters and a descriptive PCA. PCA never returns scores: PCs are not features."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform


def spearman_abs(X: pd.DataFrame) -> pd.DataFrame:
    """|Spearman rho| between channels (rank correlation: robust to the resistors' nonlinearity)."""
    return X.rank().corr().abs()


def cluster(corr: pd.DataFrame, threshold: float) -> tuple[pd.Series, np.ndarray]:
    """Average-linkage clusters on 1 - |rho|, cut so members are correlated at |rho| >= threshold on average."""
    if len(corr) < 2:
        return pd.Series(1, index=corr.index, name="cluster_id"), np.empty((0, 4))
    d = (1.0 - corr).clip(lower=0.0).to_numpy(copy=True)
    np.fill_diagonal(d, 0.0)
    Z = linkage(squareform(d, checks=False), method="average")
    ids = fcluster(Z, t=1.0 - threshold, criterion="distance")
    return pd.Series(ids, index=corr.index, name="cluster_id"), Z


@dataclass
class PCAResult:
    explained: np.ndarray          # explained-variance ratio per component
    loadings: pd.DataFrame         # channels x PC1..PCk
    n95: int                       # components needed for 95 % of the variance


def pca(X: pd.DataFrame, target: float = 0.95) -> PCAResult:
    _, s, vt = np.linalg.svd(X.to_numpy(dtype=float), full_matrices=False)
    var = s ** 2
    explained = var / var.sum()
    n95 = int(np.searchsorted(np.cumsum(explained), target - 1e-12) + 1)
    loadings = pd.DataFrame(vt.T, index=X.columns, columns=[f"PC{i + 1}" for i in range(len(s))])
    return PCAResult(explained=explained, loadings=loadings, n95=n95)
