"""Model files: `model.npz` (arrays) and `manifest.json` (everything else), so a model loads without refitting."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from DPCA.core import DPCAModel, Scaler
from DPCA.limits import Limits


def _plain(o):
    """json default: numpy scalars / arrays / Paths to plain Python."""
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serialisable: {type(o).__name__}")


def save(m: DPCAModel, lim: Limits | None, folder: Path, meta: dict) -> None:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(folder / "model.npz", loadings=m.loadings, eigvals=m.eigvals, center=m.center,
             scaler_mean=m.scaler.mean.reindex(m.cols).to_numpy(float),
             scaler_std=m.scaler.std.reindex(m.cols).to_numpy(float))
    manifest = {"cols": m.cols, "logged": m.scaler.logged, "L": m.L, "k": m.k,
                "limits": asdict(lim) if lim is not None else None, "meta": meta}
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2, default=_plain) + "\n")


def load(folder: Path) -> tuple[DPCAModel, Limits | None, dict]:
    folder = Path(folder)
    man = json.loads((folder / "manifest.json").read_text())
    with np.load(folder / "model.npz") as z:
        cols = man["cols"]
        scaler = Scaler(list(cols), list(man["logged"]), pd.Series(z["scaler_mean"], index=cols),
                        pd.Series(z["scaler_std"], index=cols))
        m = DPCAModel(list(cols), int(man["L"]), int(man["k"]), scaler,
                      z["loadings"], z["eigvals"], z["center"])
    lim = Limits(**man["limits"]) if man["limits"] is not None else None
    return m, lim, man["meta"]
