"""`BlackBoxBackend`: the black-box twin behind the environment's `TwinBackend` interface (#7).

`reset(episode)` sees only minute 0 (no recorded minute after it is ever an input) and returns it; each `step` runs
the model one minute open-loop on its own previous prediction. Valve channels are the minute means the
environment applied; `REPLAYED` channels are the recorded minute, as in the grey-box twin.
"""

from __future__ import annotations

import math
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from ..env.backend import StepInput, StepOutput
from ..env.episodes import CTX_FEATURES, VALVE_CHANNELS, Episode
from .config import TwinConfig, config_from_dict
from .data import CLIP, EXO_FEATURES, LOG10, PREDICTED, REPLAYED, VALVES, Z_LIMIT, Scaler, separator_track
from .models import TwinModel, build_model


def save_checkpoint(path: Path, model: TwinModel, cfg: TwinConfig, scaler: Scaler, exo_medians: np.ndarray,
                    meta: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"family": cfg.family, "config": asdict(cfg), "state_dict": model.state_dict(),
                "scaler": scaler.to_dict(), "exo_medians": [float(v) for v in exo_medians], "meta": dict(meta)}, path)


def load_checkpoint(path: Path):
    """-> (model in eval mode, config, scaler, exo medians, meta)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = config_from_dict(ck["config"])
    if cfg.family != ck["family"]:
        raise ValueError(f"{path}: checkpoint family {ck['family']!r} does not match its config {cfg.family!r}")
    model = build_model(cfg)
    model.load_state_dict(ck["state_dict"])
    return model.eval(), cfg, Scaler.from_dict(ck["scaler"]), np.asarray(ck["exo_medians"], float), ck["meta"]


def exo_vector(valves_mean: dict, valves_end: dict, separator_slm: float, context: dict, replayed: dict) -> np.ndarray:
    """One input row, EXO_FEATURES order, physical units (NaNs kept)."""
    v = [valves_mean[k] for k in VALVES] + [valves_end[k] for k in VALVES] + [separator_slm]
    v += [context.get(k, math.nan) for k in CTX_FEATURES] + [replayed.get(c, math.nan) for c in REPLAYED]
    return np.asarray(v, dtype=float)


def exo_row(inp: StepInput, replayed: dict) -> np.ndarray:
    return exo_vector(inp.valves_mean, inp.valves_end, inp.separator_slm, inp.context, replayed)


def clip_bounds_z(scaler: Scaler) -> tuple[torch.Tensor, torch.Tensor]:
    """Output bounds in standardised units: ±Z_LIMIT, tightened to the sensor limits of `CLIP`."""
    lo, hi = torch.full((len(PREDICTED),), -Z_LIMIT), torch.full((len(PREDICTED),), Z_LIMIT)
    for j, c in enumerate(PREDICTED):
        a, b = CLIP.get(c, (-math.inf, math.inf))
        if math.isfinite(a) and (c not in LOG10 or a > 0):
            lo[j] = max(float(scaler.to_z(c, a)), -Z_LIMIT)
        if math.isfinite(b):
            hi[j] = min(float(scaler.to_z(c, b)), Z_LIMIT)
    return lo, hi


class BlackBoxBackend:
    name = "blackbox"

    def __init__(self, checkpoint: Path | None = None, family: str | None = None):
        """With a checkpoint: the trained twin (`family`, if given, must match it). Without: an untrained model of
        `family` (default GRU, seed 0) on unit scaling, for interface tests."""
        if checkpoint is not None:
            self.model, self.cfg, self.scaler, self.medians, self.meta = load_checkpoint(Path(checkpoint))
            if family is not None and family != self.cfg.family:
                raise ValueError(f"{checkpoint} holds a {self.cfg.family} model, not the requested family {family}")
        else:
            torch.manual_seed(0)
            self.cfg = TwinConfig.for_family(family or "gru")
            self.model = build_model(self.cfg).eval()
            self.scaler = Scaler.identity([*PREDICTED, *EXO_FEATURES])
            self.medians, self.meta = np.zeros(len(EXO_FEATURES)), {}
        self.lo_z, self.hi_z = clip_bounds_z(self.scaler)
        self.episode: Episode | None = None
        self.on_exo = None          # test hook: called with each raw input row

    # ------------------------------------------------------------------ helpers

    def _exo_z(self, raw: np.ndarray) -> torch.Tensor:
        x = np.where(np.isnan(raw), self.last_exo, raw)
        self.last_exo = x
        z = np.array([self.scaler.to_z(f, x[i]) for i, f in enumerate(EXO_FEATURES)], dtype=float)
        z = np.clip(np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0), -Z_LIMIT, Z_LIMIT)  # non-positive log → mean
        return torch.as_tensor(z, dtype=torch.float32).unsqueeze(0)

    def _replayed(self, i: int) -> dict:
        row = self.episode.frame.iloc[i]
        return {c: float(row[c]) if c in row else math.nan for c in REPLAYED}

    # ------------------------------------------------------------------ TwinBackend

    def reset(self, episode: Episode) -> dict[str, float]:
        self.episode = episode
        first = episode.obs_at(0)
        self.sep = separator_track(episode.frame.iloc[:1])[0]
        pots = {v: first[VALVE_CHANNELS[v]] for v in VALVES}
        raw = exo_vector(pots, pots, self.sep, episode.context_at(0), self._replayed(0))
        self.last_exo = np.where(np.isnan(raw), self.medians, raw)
        x0 = self._exo_z(raw)
        z0 = np.array([self.scaler.to_z(c, first[c]) for c in PREDICTED], dtype=float)
        z0 = np.clip(np.nan_to_num(z0, nan=0.0), -Z_LIMIT, Z_LIMIT)
        self.z = torch.as_tensor(z0, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            self.state = self.model.init_state(self.z, x0)
        return first

    def step(self, inp: StepInput) -> StepOutput:
        if self.episode is None:
            raise RuntimeError("reset() first")
        replayed = self._replayed(inp.step)
        raw = exo_row(inp, replayed)
        if self.on_exo is not None:
            self.on_exo(raw)
        x = self._exo_z(raw)
        with torch.no_grad():
            self.state, dz, lhe = self.model.step(self.state, self.z, x)
            self.z = torch.minimum(torch.maximum(self.z + dz, self.lo_z), self.hi_z)
        z = self.z[0].numpy().astype(float)
        obs = {c: float(self.scaler.from_z(c, z[j])) for j, c in enumerate(PREDICTED)}
        for c, (a, b) in CLIP.items():
            obs[c] = min(max(obs[c], a), b)
        obs.update(replayed)
        obs.update({VALVE_CHANNELS[v]: float(inp.valves_mean[v]) for v in VALVES})
        return StepOutput(obs=obs, lhe_drawn=float(lhe[0]))
