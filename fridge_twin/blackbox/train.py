"""Training of the black-box twin (#7).

Stage 1: teacher-forced (the recorded previous minute as input) on windows with the recorded valve pots. Stage 2:
open-loop rollouts (the model's own predictions) on windows with the environment's valve motion. Every window
starts cold from one minute, as the twin does at reset. Early stopping per stage on the open-loop loss over fixed
windows of an inner validation fold; the reported held-out fold never picks the epoch.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .backend import clip_bounds_z, save_checkpoint
from .config import TwinConfig, save_config
from .data import (EXO_FEATURES, PREDICTED, Z_LIMIT, EpisodeArrays, Scaler, assign_folds, episode_arrays, fill_exo_nans,
                   load_train, simulate_valves)
from .models import build_model, loss, rollout

FILL_TYPES = ("top_up", "cold_fill")


def inner_val_fold(k: int, n_folds: int) -> int:
    return (k + 1) % n_folds


# --------------------------------------------------------------------------- tensors


@dataclass
class Prepared:
    z: np.ndarray          # [T,14] standardised targets (NaN kept)
    x: np.ndarray          # [T,18] standardised inputs (NaN filled)
    sat_low: np.ndarray
    sat_high: np.ndarray
    draw: np.ndarray
    draw_mask: np.ndarray


def fit_scaling(arrays: list[EpisodeArrays]) -> tuple[Scaler, np.ndarray]:
    """Scaler over the predicted channels and the inputs, and the input medians, from training episodes only."""
    obs = pd.DataFrame(np.concatenate([a.obs for a in arrays]), columns=list(PREDICTED))
    exo = pd.DataFrame(np.concatenate([a.exo for a in arrays]), columns=list(EXO_FEATURES))
    s1, s2 = Scaler.fit([obs], list(PREDICTED)), Scaler.fit([exo], list(EXO_FEATURES))
    with np.errstate(all="ignore"):
        med = np.nan_to_num(np.nanmedian(exo.to_numpy(float), axis=0), nan=0.0)
    return Scaler({**s1.mean, **s2.mean}, {**s1.std, **s2.std}), med


def prepare(a: EpisodeArrays, scaler: Scaler, medians: np.ndarray) -> Prepared:
    z = np.column_stack([scaler.to_z(c, a.obs[:, j]) for j, c in enumerate(PREDICTED)])
    xf = fill_exo_nans(a.exo, medians)
    x = np.column_stack([scaler.to_z(f, xf[:, j]) for j, f in enumerate(EXO_FEATURES)])
    x = np.clip(np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0), -Z_LIMIT, Z_LIMIT)   # as the backend
    return Prepared(z, x, a.sat_low, a.sat_high, a.draw, a.draw_mask)


def sample_windows(arrays: list[EpisodeArrays], length: int, n: int, fill_frac: float, rng) -> list[tuple[str, int]]:
    """`n` (episode, start) windows of `length` minutes after the start, inside the episode, starting on a minute
    with every predicted channel recorded. A share `fill_frac` is drawn from windows that contain a fill minute
    (when any exist) and the rest uniformly, so at least that share contain a fill (uniform windows already do at
    the natural rate)."""
    allw, fillw = [], []
    for a in arrays:
        infill = np.isin(a.minute_type, FILL_TYPES)
        for s in range(0, len(a) - length):
            if np.isnan(a.obs[s]).any():
                continue
            allw.append((a.episode_id, s))
            if infill[s + 1:s + length + 1].any():
                fillw.append((a.episode_id, s))
    if not allw:
        return []
    n_fill = int(round(n * fill_frac)) if fillw else 0
    pick = [fillw[i] for i in rng.integers(0, len(fillw), n_fill)] if n_fill else []
    pick += [allw[i] for i in rng.integers(0, len(allw), n - n_fill)]
    return pick


def grid_windows(arrays: list[EpisodeArrays], length: int, every: int = 60) -> list[tuple[str, int]]:
    out = []
    for a in arrays:
        for s in range(0, len(a) - length, every):
            if not np.isnan(a.obs[s]).any():
                out.append((a.episode_id, s))
    return out


def batch_tensors(prep: dict[str, Prepared], windows: list[tuple[str, int]], length: int, device: str):
    def stack(key, s0, s1):
        return torch.as_tensor(np.stack([getattr(prep[e], key)[s + s0:s + s1] for e, s in windows]),
                               device=device)
    f32 = lambda t: t.float()  # noqa: E731
    return {"z0": f32(stack("z", 0, 1)[:, 0]), "x0": f32(stack("x", 0, 1)[:, 0]),
            "x": f32(stack("x", 1, length + 1)), "z": f32(stack("z", 1, length + 1)),
            "sat_low": stack("sat_low", 1, length + 1).bool(), "sat_high": stack("sat_high", 1, length + 1).bool(),
            "draw": f32(stack("draw", 1, length + 1)), "draw_mask": stack("draw_mask", 1, length + 1).bool()}


MAGNET = EXO_FEATURES.index("magnet_lhe_l_bookkept")


def _batch_loss(model, b, teacher: bool, lo, hi, w_lhe: float, mag_std: float | None = None):
    """Open loop (not teacher) applies the environment's magnet bookkeeping when `mag_std` is given."""
    book = (MAGNET, mag_std) if (mag_std is not None and not teacher) else None
    z, lhe = rollout(model, b["z0"], b["x0"], b["x"], z_teacher=b["z"] if teacher else None, lo_z=lo, hi_z=hi,
                     bookkeep=book, op_draw=b["draw"])
    return loss(z, b["z"], b["sat_low"], b["sat_high"], lhe, b["draw"], b["draw_mask"], w_lhe)


def _val_loss(model, prep, windows, cfg, lo, hi, mag_std) -> float:
    if not windows:
        return float("nan")
    model.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(windows), 64):
            w = windows[i:i + 64]
            total += float(_batch_loss(model, batch_tensors(prep, w, cfg.rollout_min, cfg.device), False, lo, hi,
                                       cfg.w_lhe, mag_std)) * len(w)
            n += len(w)
    return total / n


# --------------------------------------------------------------------------- training


def train_fold(train_rec: dict[str, EpisodeArrays], train_sim: dict[str, EpisodeArrays],
               val_sim: dict[str, EpisodeArrays], cfg: TwinConfig, epochs: tuple[int, int] | None = None):
    """Train one model. -> (model, scaler, exo medians, log, best epochs per stage). With `epochs`, train exactly
    that many per stage and skip early stopping (the final model)."""
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    scaler, medians = fit_scaling(list(train_rec.values()))
    prep_rec = {e: prepare(a, scaler, medians) for e, a in train_rec.items()}
    prep_sim = {e: prepare(a, scaler, medians) for e, a in train_sim.items()}
    prep_val = {e: prepare(a, scaler, medians) for e, a in val_sim.items()}
    val_w = grid_windows(list(val_sim.values()), cfg.rollout_min) if epochs is None else []
    lo, hi = (t.to(cfg.device) for t in clip_bounds_z(scaler))
    mag_std = scaler.std["magnet_lhe_l_bookkept"]
    model = build_model(cfg).to(cfg.device)
    log, best_epochs = [], []
    for stage, prep, arrays, lr, max_ep in ((1, prep_rec, train_rec, cfg.lr_stage1, cfg.max_epochs_stage1),
                                            (2, prep_sim, train_sim, cfg.lr_stage2, cfg.max_epochs_stage2)):
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        n_ep = epochs[stage - 1] if epochs is not None else max_ep
        best, best_state, best_ep, bad = float("inf"), copy.deepcopy(model.state_dict()), 0, 0
        for ep in range(1, n_ep + 1):
            model.train()
            wins = sample_windows(list(arrays.values()), cfg.rollout_min, cfg.windows_per_epoch,
                                  cfg.fill_window_frac, rng)
            losses = []
            for i in range(0, len(wins), cfg.batch):
                b = batch_tensors(prep, wins[i:i + cfg.batch], cfg.rollout_min, cfg.device)
                ls = _batch_loss(model, b, stage == 1, lo, hi, cfg.w_lhe, mag_std)
                opt.zero_grad()
                ls.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                losses.append(float(ls.detach()))
            v = _val_loss(model, prep_val, val_w, cfg, lo, hi, mag_std)
            log.append({"stage": stage, "epoch": ep, "train_loss": float(np.mean(losses)) if losses else np.nan,
                        "val_loss": v})
            if epochs is None and np.isfinite(v):
                if v < best:
                    best, best_state, best_ep, bad = v, copy.deepcopy(model.state_dict()), ep, 0
                else:
                    bad += 1
                    if bad >= cfg.patience:
                        break
            else:
                best_state, best_ep = copy.deepcopy(model.state_dict()), ep
        model.load_state_dict(best_state)
        best_epochs.append(best_ep)
    return model.cpu().eval(), scaler, medians, pd.DataFrame(log), best_epochs


def build_arrays(dataset_dir: Path, env_cfg) -> tuple[dict, dict, dict]:
    """-> (episodes, recorded-pot arrays, environment-valve arrays), by episode id."""
    eps = load_train(dataset_dir)
    rec = {e: episode_arrays(ep, None) for e, ep in eps.items()}
    sim = {e: episode_arrays(ep, simulate_valves(ep, env_cfg)) for e, ep in eps.items()}
    return eps, rec, sim


def folds_table(rec: dict[str, EpisodeArrays], folds: dict[str, int], eps) -> pd.DataFrame:
    return pd.DataFrame([{"episode": e, "fold": folds[e], "load": eps[e].load, "minutes": len(a),
                          "top_ups": sum(t == "top_up" for t in a.fill_types),
                          "cold_fills": sum(t == "cold_fill" for t in a.fill_types),
                          "has_boiloff": bool((a.minute_type == "boiloff").any())} for e, a in sorted(rec.items())])


def train_family(dataset_dir: Path, out_dir: Path, cfg: TwinConfig, folds: list[int] | None, final: bool,
                 env_cfg=None, verbose: bool = False) -> None:
    """Cross-validated fold models (outer fold held out, inner fold early-stops) and, with `final`, a model on
    every episode for the median best epochs of the folds."""
    from ..env.config import EnvConfig
    env_cfg = env_cfg or EnvConfig()
    out_dir = Path(out_dir)
    eps, rec, sim = build_arrays(dataset_dir, env_cfg)
    fold_of = assign_folds(rec, cfg.folds)
    out_dir.mkdir(parents=True, exist_ok=True)
    folds_table(rec, fold_of, eps).to_csv(out_dir / "folds.csv", index=False)
    fam = out_dir / cfg.family
    fam.mkdir(parents=True, exist_ok=True)
    w = sample_windows(list(rec.values()), cfg.rollout_min, 4000, 0.0, np.random.default_rng(0))
    natural = float(np.mean([np.isin(rec[e].minute_type[s + 1:s + cfg.rollout_min + 1], FILL_TYPES).any()
                             for e, s in w])) if w else float("nan")
    (fam / "sampling.json").write_text(json.dumps({"window_min": cfg.rollout_min, "natural_fill_share": natural,
                                                   "fill_window_frac": cfg.fill_window_frac}) + "\n")
    for k in (range(cfg.folds) if folds is None else folds):
        kv = inner_val_fold(k, cfg.folds)
        tr = [e for e, f in fold_of.items() if f not in (k, kv)]
        va = [e for e, f in fold_of.items() if f == kv]
        model, scaler, med, log, best = train_fold({e: rec[e] for e in tr}, {e: sim[e] for e in tr},
                                                   {e: sim[e] for e in va}, cfg.with_(seed=cfg.seed + k))
        _save(fam / f"fold_{k}", model, cfg, scaler, med, log,
              {"fold": k, "val_fold": kv, "train": tr, "val": va,
               "held_out": sorted(e for e, f in fold_of.items() if f == k), "best_epochs": best})
        if verbose:
            print(f"{cfg.family} fold {k}: best epochs {best}, val {log['val_loss'].dropna().min():.4f}")
    if final:
        bests = []
        for p in sorted(fam.glob("fold_*/model.pt")):
            bests.append(torch.load(p, map_location="cpu", weights_only=False)["meta"]["best_epochs"])
        if not bests:
            raise FileNotFoundError(f"no fold models in {fam}: train the folds first")
        e1, e2 = (max(1, int(np.median([b[i] for b in bests]))) for i in (0, 1))
        allv = sorted(rec)
        model, scaler, med, log, best = train_fold(rec, sim, {}, cfg, epochs=(e1, e2))
        _save(fam / "final", model, cfg, scaler, med, log, {"fold": None, "episodes": allv, "epochs": [e1, e2]})
        if verbose:
            print(f"{cfg.family} final: epochs {e1}, {e2} on {len(allv)} episodes")


def _save(d: Path, model, cfg, scaler, med, log, meta) -> None:
    d.mkdir(parents=True, exist_ok=True)
    save_checkpoint(d / "model.pt", model, cfg, scaler, med, meta)
    save_config(cfg, d / "config.json")
    log.to_csv(d / "train_log.csv", index=False)
