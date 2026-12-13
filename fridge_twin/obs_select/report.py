"""Plots, report and the ADR-0003 draft for observation selection. Loadings and variance only, never PC scores."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from scipy.cluster.hierarchy import dendrogram, leaves_list  # noqa: E402

from ..dataset.adapter import FRIDGE_100_SATURATION_TORR as SAT  # noqa: E402
from ..dataset.card import _md  # noqa: E402
from .analysis import PCAResult, pc_channel_corr, signed_corr  # noqa: E402
from .data import MUST_KEEP, FitData  # noqa: E402

# Diverging: red (negative) <- neutral grey -> blue (positive); reference dataviz palette.
DIVERGING = LinearSegmentedColormap.from_list("rdgybu", ["#ec4647", "#efefef", "#257de0"])
INK = "#333333"
SATURATION_NOTE_PCT = 5.0       # above this share of fit minutes, the report and the ADR say what it means
MODE_FRACTION = 0.5             # a kept singleton reading one value more than half the time is flagged
WEAK_CORR = 0.3                 # ... as is one with no partner above this |r|


def _saturation_pct(fit: FitData) -> float:
    if "obs__fridge_100_torr" not in fit.raw:
        return float("nan")
    return float((fit.raw["obs__fridge_100_torr"] >= SAT).mean() * 100)


def _saturation_text(fit: FitData) -> str | None:
    sat = _saturation_pct(fit)
    if not sat > SATURATION_NOTE_PCT:
        return None
    hi = fit.raw.loc[fit.raw.get("obs__fridge_100_torr", pd.Series(dtype=float)) >= SAT]
    rng = ""
    if "obs__fridge_1000_torr" in hi and len(hi):
        q = hi["obs__fridge_1000_torr"].quantile([0.0, 0.5, 1.0]).round(0)
        rng = f" (Fridge/1000 reads {q.iloc[0]:.0f}-{q.iloc[2]:.0f} Torr there, median {q.iloc[1]:.0f})"
    both = "obs__fridge_1000_torr" in MUST_KEEP
    tail = ("Both gauges are must-keeps (Jay, 2026-12-13): together they cover the full range of fridge "
            "pressure and so of bath temperature." if both else
            f"With Fridge/1000 dropped as redundant, the agent cannot see fridge pressure above {SAT:g} Torr. "
            "**Decision for Jay**: keep Fridge/1000 as well, or accept the blind range.")
    return f"Fridge/100 is saturated at {SAT:g} Torr in {sat:.1f} % of fit minutes{rng}. {tail}"


def low_information(fit: FitData, table: pd.DataFrame) -> pd.DataFrame:
    """Kept non-must-keep channels that look stuck (one value most of the time) or correlate with nothing."""
    rows = []
    for r in table[table.kept & ~table.channel.isin(MUST_KEEP)].itertuples():
        if r.channel not in fit.raw:
            continue
        mode_frac = float(fit.raw[r.channel].round(6).value_counts(normalize=True).iloc[0])
        if mode_frac > MODE_FRACTION or not r.corr_value >= WEAK_CORR:
            rows.append(dict(channel=r.channel, mode_fraction=round(mode_frac, 3),
                             max_abs_corr=round(float(r.corr_value), 3), with_=r.max_abs_corr_with))
    return pd.DataFrame(rows, columns=["channel", "mode_fraction", "max_abs_corr", "with_"]).rename(
        columns={"with_": "with"})


def _scree(pca: PCAResult, path: Path) -> None:
    k = len(pca.explained)
    x = np.arange(1, k + 1)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(x, pca.explained * 100, color="#4C78A8", label="per component")
    ax.plot(x, np.cumsum(pca.explained) * 100, "o-", color="#F58518", ms=3, label="cumulative")
    ax.axhline(95, color="grey", ls="--", lw=1)
    ax.axvline(pca.n95, color="grey", ls=":", lw=1)
    ax.text(pca.n95 + 0.3, 50, f"{pca.n95} components reach 95 %", color="grey")
    ax.set(xlabel="principal component", ylabel="explained variance (%)", ylim=(0, 102),
           title="Scree: standardized train-split fit minutes")
    ax.legend(loc="center right", frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _dendrogram(Z: np.ndarray, labels: list[str], threshold: float, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, max(4.0, 0.28 * len(labels))))
    if len(Z):
        dendrogram(Z, labels=[c.split("__", 1)[1] for c in labels], orientation="right", ax=ax,
                   color_threshold=1 - threshold, above_threshold_color="#999999")
        ax.axvline(1 - threshold, color="#E45756", ls="--", lw=1)
        musts = {c.split("__", 1)[1] for c in MUST_KEEP}
        for t in ax.get_yticklabels():
            if t.get_text() in musts:
                t.set_fontweight("bold")
    ax.set(xlabel="1 - max(|Pearson|, |Spearman|)  (dashed: cut; bold: must-keep)", title="Channel correlation clusters")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _label(c: str) -> str:
    return c.split("__", 1)[1]


def _heat(ax, M: pd.DataFrame, annotate_min: float | None):
    im = ax.imshow(M.to_numpy(), cmap=DIVERGING, vmin=-1, vmax=1, aspect="auto", interpolation="nearest")
    ax.set_xticks(range(M.shape[1]), [_label(c) if "__" in c else c for c in M.columns], rotation=90, fontsize=8)
    ax.set_yticks(range(M.shape[0]), [_label(c) for c in M.index], fontsize=8)
    musts = {_label(c) for c in MUST_KEEP}
    for t in [*ax.get_yticklabels(), *ax.get_xticklabels()]:
        if t.get_text() in musts:
            t.set_fontweight("bold")
    # 2 px surface gap between cells
    ax.set_xticks(np.arange(-0.5, M.shape[1]), minor=True)
    ax.set_yticks(np.arange(-0.5, M.shape[0]), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5)
    ax.tick_params(which="minor", length=0)
    ax.tick_params(which="major", length=0, colors=INK)
    for s in ax.spines.values():
        s.set_visible(False)
    if annotate_min is not None:
        for (i, j), v in np.ndenumerate(M.to_numpy()):
            if abs(v) >= annotate_min:
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.5,
                        color="white" if abs(v) > 0.75 else INK)
    return im


def _corr_plot(fit: FitData, Z: np.ndarray, clusters: pd.Series, path: Path) -> None:
    order = [clusters.index[i] for i in leaves_list(Z)] if len(Z) else list(clusters.index)
    M = signed_corr(fit.X).loc[order, order]
    n = len(order)
    fig, ax = plt.subplots(figsize=(0.32 * n + 3, 0.32 * n + 2))
    im = _heat(ax, M, annotate_min=None)
    fig.colorbar(im, ax=ax, shrink=0.6, label="signed max(|Pearson|, |Spearman|)")
    ax.set_title("Channel correlations (train fit minutes; dendrogram order; bold: must-keep)", color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _pc_corr_plot(pca: PCAResult, Z: np.ndarray, clusters: pd.Series, path: Path) -> None:
    order = [clusters.index[i] for i in leaves_list(Z)] if len(Z) else list(clusters.index)
    M = pc_channel_corr(pca).loc[order]
    M.columns = [f"{c}\n{pca.explained[i] * 100:.1f}%" for i, c in enumerate(M.columns)]
    fig, ax = plt.subplots(figsize=(0.55 * M.shape[1] + 4, 0.32 * len(M) + 2))
    im = _heat(ax, M, annotate_min=0.5)
    ax.tick_params(axis="x", labelrotation=0)
    fig.colorbar(im, ax=ax, shrink=0.6, label="corr(channel, PC)")
    ax.set_title(f"Channel vs principal component ({pca.n95} PCs = 95 % variance; |r| >= 0.5 labelled)\n"
                 "descriptive only: PCs are never observations", color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _report(fit: FitData, pca: PCAResult, table: pd.DataFrame, checks: pd.DataFrame, threshold: float,
            argv: list[str]) -> str:
    sat = _saturation_pct(fit)
    sat_txt = _saturation_text(fit)
    low = low_information(fit, table)
    multi = table[table.cluster_id >= 0].groupby("cluster_id").filter(lambda g: len(g) > 1)
    cum = np.cumsum(pca.explained)
    chk = checks.assign(abs_r=checks.abs_r.round(3),
                        same_cluster=[_same(table, a, b) for a, b in zip(checks.a, checks.b)])
    kept = table[table.kept]
    lines = [
        "# Observation selection (issue #3)",
        "",
        f"Generated {dt.datetime.now():%Y-%m-%d %H:%M} by `python -m fridge_twin.obs_select {' '.join(argv)}`.",
        "",
        "Fit on the **train split only** (L06 + L07; `test.parquet` is never opened): hold-mode minutes inside "
        "an episode plus fill minutes, without false-full nose readings. `ctx__*` columns are excluded. "
        "PCA and clustering choose channels; **PC scores are never used as observations**.",
        "",
        "## Data",
        "",
        f"- Fit minutes selected: {fit.n_rows_selected}; dropped for a missing candidate: "
        f"{fit.n_rows_dropped_nan}; used: {len(fit.X)}.",
        f"- Channels fitted: {fit.X.shape[1]}. Constant on fit rows: {', '.join(fit.constant) or 'none'}.",
        f"- log10 before standardizing: {', '.join(fit.logged) or 'none'}.",
        f"- Fridge/100 saturated (at or above {SAT:g} Torr): {sat:.1f} % of fit minutes."
        if sat == sat else "- Fridge/100 is not among the fitted channels (missing or constant).",
        *([f"- {sat_txt}"] if sat_txt else []),
        "",
        "## PCA",
        "",
        f"**{pca.n95} components for 95 % variance** (of {len(pca.explained)}). Cumulative: "
        + ", ".join(f"PC{i + 1} {c * 100:.1f} %" for i, c in enumerate(cum[:max(pca.n95, 3)])) + ".",
        "",
        "## Named redundancy checks",
        "",
        _md(chk),
        f"## Clusters with more than one channel (cut at |r| >= {threshold})",
        "",
        _md(multi[["cluster_id", "channel", "kept", "reason"]].sort_values(["cluster_id", "channel"]).reset_index(drop=True)) if len(multi) else "None.\n",
        f"## Kept ({len(kept)})",
        "",
        _md(kept[["channel", "cluster_id", "reason"]].reset_index(drop=True)),
        "## Low-information channels (to review)",
        "",
        f"Kept singletons that read one value in more than {MODE_FRACTION:.0%} of fit minutes or have no partner "
        f"above |r| = {WEAK_CORR}: possibly stuck or dead gauges. Exclude them in `priority.csv` if so.",
        "",
        _md(low) if len(low) else "None.\n",
        "## Review",
        "",
        "- `fridge_twin/obs_select/priority.csv` (rank within a cluster, and `exclude_reason`) is an initial "
        "proposal **to review**: edit it and rerun.",
        "- Full table: `selection.csv`; loadings: `loadings.csv`; plots: `scree.png`, `dendrogram.png`, "
        "`correlation.png` (channel x channel), `pc_correlation.png` (channel x PC).",
        "",
    ]
    return "\n".join(lines)


def _same(table: pd.DataFrame, a: str, b: str) -> bool | None:
    ids = table.set_index("channel").cluster_id
    if a not in ids or b not in ids or ids[a] < 0 or ids[b] < 0:
        return None
    return bool(ids[a] == ids[b])


def _adr(table: pd.DataFrame, pca: PCAResult, threshold: float, fit: FitData) -> str:
    sat_txt = _saturation_text(fit)
    kept, dropped = table[table.kept], table[~table.kept]
    return "\n".join([
        "# ADR-0003: Observation space (draft)",
        "",
        f"Date: {dt.date.today()}. Status: **draft for Jay's sign-off** (issue #3).",
        "",
        "## Decision",
        "The fill-twin agent observes these real DAQ channels each 1-minute step. They were chosen on the train "
        "split (L06 + L07, hold and fill minutes) by correlation clustering (|r| = max of |Pearson| and |Spearman|) "
        f"(cut at |r| >= {threshold}), keeping one physically meaningful channel per cluster; a must-keep list "
        f"bypasses the analysis. PCA ({pca.n95} components reach 95 % variance) only describes the redundancy: "
        "principal components are never used as observations, and no simulator-internal state is observed. "
        "Channels must work with both the calibration and the production insert.",
        "",
        f"### Kept ({len(kept)})",
        "",
        *[f"- `{r.channel}`: {r.reason}" for r in kept.itertuples()],
        "",
        f"### Dropped ({len(dropped)})",
        "",
        *[f"- `{r.channel}`: {r.reason}" for r in dropped.itertuples()],
        "",
        "## Consequences",
        "- The environment (#5) exposes exactly the kept channels; the twins (#6, #7) must predict them.",
        "- Valve positions are the measured pots, not the commands.",
        *([f"- {sat_txt}"] if sat_txt else []),
        "- Rerun `python -m fridge_twin.obs_select` if the dataset or `priority.csv` changes.",
        "",
    ])


def write_outputs(out: Path, fit: FitData, corr: pd.DataFrame, Z: np.ndarray, clusters: pd.Series,
                  pca: PCAResult, table: pd.DataFrame, checks: pd.DataFrame, threshold: float,
                  argv: list[str]) -> dict[str, Path]:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    p = {k: out / v for k, v in dict(
        selection="selection.csv", loadings="loadings.csv", checks="redundancy_checks.csv",
        scree="scree.png", dendrogram="dendrogram.png", correlation="correlation.png",
        pc_correlation="pc_correlation.png", report="report.md", adr="adr-0003-draft.md").items()}
    table.to_csv(p["selection"], index=False, float_format="%.4f")
    pca.loadings.iloc[:, :pca.n95].rename_axis("channel").to_csv(p["loadings"], float_format="%.4f")
    checks.to_csv(p["checks"], index=False, float_format="%.4f")
    _scree(pca, p["scree"])
    _dendrogram(Z, list(clusters.index), threshold, p["dendrogram"])
    _corr_plot(fit, Z, clusters, p["correlation"])
    _pc_corr_plot(pca, Z, clusters, p["pc_correlation"])
    p["report"].write_text(_report(fit, pca, table, checks, threshold, argv))
    p["adr"].write_text(_adr(table, pca, threshold, fit))
    return p
