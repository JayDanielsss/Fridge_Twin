"""Keep exactly one physically meaningful channel per correlation cluster; must-keeps are never dropped."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .analysis import PCAResult
from .data import INSERT_CHANNELS, MUST_KEEP, RESISTORS_BY_HEIGHT, FitData, never_keep_reason

PRIORITY_CSV = Path(__file__).with_name("priority.csv")
COLUMNS = ["channel", "cluster_id", "kept", "reason", "max_abs_corr_with", "corr_value", "top_pc_loading"]

NAMED_CHECKS: list[tuple[str, str, str]] = [
    ("Fridge/1000 vs Fridge/100", "obs__fridge_1000_torr", "obs__fridge_100_torr"),
    ("Fridge/1000 vs derived K", "obs__fridge_1000_torr", "der__fridge_t_k"),
    ("Fridge/100 vs derived K", "obs__fridge_100_torr", "der__fridge_t_k"),
    ("Main Return #1 vs #2", "obs__main_return_1_psi", "obs__main_return_2_psi"),
    ("Run Valve vs RV Pot", "act__rv_cmd_turns", "act__rv_pos_turns"),
    ("Bypass Valve vs BV Pot", "act__bv_cmd_turns", "act__bv_pos_turns"),
]


def _short(c: str) -> str:
    return c.split("__", 1)[1]


def load_priority(path: Path | None = None) -> pd.DataFrame:
    pr = pd.read_csv(path or PRIORITY_CSV, dtype={"channel": str, "exclude_reason": str})
    pr["exclude_reason"] = pr["exclude_reason"].fillna("")
    return pr[["channel", "rank", "exclude_reason"]]


def select(fit: FitData, corr: pd.DataFrame, clusters: pd.Series, pca: PCAResult,
           priority: pd.DataFrame) -> pd.DataFrame:
    rank = dict(zip(priority["channel"], priority["rank"]))
    excluded = {c: r for c, r in zip(priority["channel"], priority["exclude_reason"]) if r}
    top = pca.loadings.iloc[:, :pca.n95].abs().max(axis=1)
    off = corr.copy().to_numpy(copy=True)
    np.fill_diagonal(off, np.nan)
    off = pd.DataFrame(off, index=corr.index, columns=corr.columns)

    rows: dict[str, dict] = {}
    for cid, members in clusters.groupby(clusters).groups.items():
        members = list(members)
        musts = [c for c in members if c in MUST_KEEP]
        if musts:
            keep = musts
        else:
            eligible = [c for c in members if not never_keep_reason(c) and c not in excluded]
            keep = [min(eligible, key=lambda c: (rank.get(c, np.inf), -top[c]))] if eligible else []
        for c in members:
            if c in keep and c in MUST_KEEP:
                others = [m for m in musts if m != c]
                reason = "must-keep" + (f" (shares cluster {cid} with {', '.join(others)})" if others else "")
            elif c in keep:
                reason = "kept (singleton)" if len(members) == 1 else f"kept (representative of cluster {cid})"
            elif never_keep_reason(c):
                reason = never_keep_reason(c)
            elif c in excluded:
                reason = f"excluded: {excluded[c]}"
            elif keep:
                k = max(keep, key=lambda m: corr.loc[c, m])
                reason = f"redundant with {k} (|r|={corr.loc[c, k]:.3f})"
            else:
                reason = f"cluster {cid} has no keepable channel"
            partner = off[c].idxmax() if off[c].notna().any() else ""
            rows[c] = dict(channel=c, cluster_id=int(cid), kept=c in keep, reason=reason,
                           max_abs_corr_with=partner,
                           corr_value=float(off.loc[partner, c]) if partner else np.nan,
                           top_pc_loading=float(top[c]))

    for c in fit.constant:
        must = c in MUST_KEEP
        rows[c] = dict(channel=c, cluster_id=-1, kept=must,
                       reason="must-keep (constant on fit rows)" if must else "constant on fit rows",
                       max_abs_corr_with="", corr_value=np.nan, top_pc_loading=np.nan)
    for c in INSERT_CHANNELS:
        reason = "production insert only" + ("; known bad channel" if c == "obs__insert_5_ohm" else "")
        rows[c] = dict(channel=c, cluster_id=-1, kept=False, reason=reason,
                       max_abs_corr_with="", corr_value=np.nan, top_pc_loading=np.nan)

    t = pd.DataFrame(list(rows.values()), columns=COLUMNS)
    return t.sort_values(["kept", "cluster_id", "channel"], ascending=[False, True, True], ignore_index=True)


def redundancy_checks(corr: pd.DataFrame) -> pd.DataFrame:
    pairs = list(NAMED_CHECKS)
    for a, b in zip(RESISTORS_BY_HEIGHT, RESISTORS_BY_HEIGHT[1:]):
        pairs.append((f"{_short(a)} vs {_short(b)} (neighbouring resistors)", a, b))
    out = []
    for name, a, b in pairs:
        r = float(corr.loc[a, b]) if a in corr.index and b in corr.index else np.nan
        out.append(dict(pair=name, a=a, b=b, abs_r=r))
    return pd.DataFrame(out, columns=["pair", "a", "b", "abs_r"])
