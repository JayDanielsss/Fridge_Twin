"""Hyperparameters of the black-box twin, one dataclass per run, saved as JSON next to its checkpoint (#7).

Defaults are a modest, untuned start (Jay tunes later); pass `--config cfg.json` to the CLI to change them.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

FAMILIES = ("gru", "transformer")


@dataclass(frozen=True)
class TwinConfig:
    family: str = "gru"
    hidden: int = 128               # GRU hidden size
    layers: int = 1                 # GRU layers, or transformer encoder layers
    d_model: int = 64               # transformer width
    heads: int = 4
    window: int = 60                # transformer history (minutes)
    dropout: float = 0.1
    lr_stage1: float = 1e-3         # teacher-forced one-step
    lr_stage2: float = 3e-4         # open-loop rollout fine-tuning
    rollout_min: int = 120          # training window (the grey-box stage-1 horizon, #41)
    fill_window_frac: float = 0.25  # share of training windows that contain a fill minute; 0 = uniform
    windows_per_epoch: int = 256
    batch: int = 32
    max_epochs_stage1: int = 30
    max_epochs_stage2: int = 20
    patience: int = 5
    w_lhe: float = 1.0
    folds: int = 5
    seed: int = 0
    device: str = "cpu"

    @classmethod
    def for_family(cls, family: str, **kw) -> "TwinConfig":
        if family not in FAMILIES:
            raise ValueError(f"unknown family {family!r}; one of {FAMILIES}")
        base = {"layers": 2} if family == "transformer" else {}
        return cls(family=family, **{**base, **kw})

    def with_(self, **kw) -> "TwinConfig":
        return replace(self, **kw)


def config_from_dict(d: dict) -> TwinConfig:
    known = {f.name for f in fields(TwinConfig)}
    unknown = sorted(set(d) - known)
    if unknown:
        raise ValueError(f"unknown config keys {unknown}")
    family = d.get("family", "gru")
    return TwinConfig.for_family(family, **{k: v for k, v in d.items() if k != "family"})


def save_config(cfg: TwinConfig, path: Path) -> None:
    Path(path).write_text(json.dumps(asdict(cfg), indent=2) + "\n")


def load_config(path: Path) -> TwinConfig:
    return config_from_dict(json.loads(Path(path).read_text()))
