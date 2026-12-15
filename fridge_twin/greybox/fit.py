"""Stage-1 physics fit of the grey-box twin on L06 + L07 (#41): windows, loss, optimiser.

The twin is rolled open-loop over 2-hour windows (windows.py), each started from the recorded state and driven by
the recorded valves, separator set point (as `ReplayPolicy`) and context. Residuals, in Jay's weight order (the
multiplier is applied to every residual of the tier, so its square weights the loss):

1. tier 1 (x1.0): wet / dry state of Heat-Ex Bottom, Heat-Ex Top and Ann-Plate Top, as the column volume's distance
   to the wrong side of the sensor's mark (litres; zero when on the right side); the matched crossing times, in
   minutes, per recorded crossing (the twin's crossing is interpolated between minutes, so it moves smoothly with
   the parameters; a crossing the twin lacks counts as 90 min); the nose level, with the saturated readings as
   inequalities and the stale / faulty probe minutes left out;
2. tier 2 (x0.7): log fridge pressure and Main Return over the window, Return Manifold psi during fills and with a
   valve open (this is also what keeps the twin's manifold below the relief where the recording stays low), and the
   twin's wall temperature against the target Cernox while the nose is dry;
3. tier 3 (x0.5): `lhe_drawn` per fill that lies wholly inside the window, against `lbl__fill_lhe_drawn_l`.

Each term is normalised by its number of residuals over the window set (`Evaluator.norm`), so a term's share of the
loss is its tier weight squared times its mean squared residual, whatever its length. Without this the per-minute
terms (pressure, Main Return: one residual a minute) outweighed the crossings (a few per window) ~200 to 1 and the
first fit traded crossing timing and nose level for pressure (Jay's order is the other way round). Every residual
first goes through the soft_l1 transform (`soft`, scale `F_SCALE` in sigma units) so a few windows the physics cannot
explain (e.g. E002's full nose) do not dominate; the normalised residuals and a loose Gaussian prior on every
parameter (fit_params.py) then go to `scipy.optimize.least_squares` (linear loss) with bounds. Windows are
spread over a process pool; the Jacobian is finite differences, one column per task. Only train rows are read.
"""

from __future__ import annotations

import hashlib
import json
import math
import multiprocessing as mp
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from ..env.config import EnvConfig
from ..env.core import FillEnv
from ..env.episodes import OBS_CHANNELS, DatasetEpisodes, Episode
from ..env.replay import ReplayPolicy
from . import fit_params as fp
from . import windows as W
from .backend import GreyBoxBackend
from .params import GreyBoxParams, load_params, save_params
from .resistors import ResistorModel, load_model

OBS = {c: i for i, c in enumerate(OBS_CHANNELS)}
TERMS = ("state", "cross", "nose", "logp", "main", "manifold", "wall_t", "lhe")
TIER = {"state": 1.0, "cross": 1.0, "nose": 1.0, "logp": 0.7, "main": 0.7, "manifold": 0.7, "wall_t": 0.7, "lhe": 0.5}
SIGMA = {"state": 0.3,        # L: distance to the wrong side of a sensor mark
         "cross": 10.0,       # min
         "nose": 5.0,         # % of the probe
         "logp": 0.15,        # ln Torr (15 %)
         "main": 0.15,        # ln(1 + slm)
         "manifold": 0.1,     # psi
         "wall_t": 0.15,      # ln K (15 %)
         "lhe": 1.0}          # L, or a quarter of the estimate if larger
STATE_SOFT_L = 0.1            # softness of the state hinge (L)
LOG_P_FLOOR_TORR = 0.1        # below this the pressure gauges are at their floor
PENALTY = 10.0                # residual standing in for a rollout that failed or went non-finite
ROLLOUT_STATE_TERMS = 3       # sensors
F_SCALE = 2.0                 # soft_l1 scale, in sigma units


def soft(r: np.ndarray, f: float = F_SCALE) -> np.ndarray:
    """The soft_l1 pseudo-residual: its square is least_squares' soft_l1 rho, 2 f^2 (sqrt(1 + (r/f)^2) - 1)."""
    r = np.asarray(r, float)
    return np.sign(r) * f * np.sqrt(2.0 * (np.sqrt(1.0 + (r / f) ** 2) - 1.0))


# ------------------------------------------------------------------ rollout


@dataclass
class Trace:
    obs: np.ndarray            # (n + 1, 20) in OBS_CHANNELS order; row 0 = the reset minute
    v_l: np.ndarray            # column volume at the end of each minute (row 0: at reset)
    t_wall_k: np.ndarray
    lhe: np.ndarray            # litres drawn per step (row 0 = 0)


def rollout(frame: pd.DataFrame, w: W.Window, params: GreyBoxParams, resistors: ResistorModel,
            cfg: EnvConfig) -> Trace:
    """The twin over one window, driven as `ReplayPolicy` drives it."""
    ep = Episode(w.episode_id, frame.iloc[w.start:w.start + w.n + 1])
    backend = GreyBoxBackend(params=params, resistors=resistors)
    env = FillEnv(backend, config=cfg)
    env.reset(options={"episode": ep})
    pol = ReplayPolicy(ep)
    n = w.n
    obs = np.full((n + 1, len(OBS_CHANNELS)), np.nan)
    v, tw, lhe = np.zeros(n + 1), np.zeros(n + 1), np.zeros(n + 1)
    obs[0] = [env.obs[c] for c in OBS_CHANNELS]
    v[0], tw[0] = backend.v_col_l, backend.state.t_wall
    for t in range(1, n + 1):
        _, _, _, _, info = env.step(pol(t))
        obs[t] = [env.obs[c] for c in OBS_CHANNELS]
        x = info["extras"]
        v[t], tw[t], lhe[t] = x["v_col_l"], x["t_wall_k"], info["lhe_drawn"]
    return Trace(obs, v, tw, lhe)


# ------------------------------------------------------------------ residuals


def _pressure(obs: np.ndarray) -> np.ndarray:
    """Fridge/100 below its switch point, else Fridge/1000 (the environment's reading)."""
    p100, p1000 = obs[:, OBS["obs__fridge_100_torr"]], obs[:, OBS["obs__fridge_1000_torr"]]
    return np.where(p100 < 100.0, p100, p1000)


def raw_terms(w: W.Window, tr: Trace) -> dict[str, np.ndarray]:
    """Unweighted residual vectors (in the units of SIGMA) per term; shapes depend only on the window's targets."""
    sl = slice(1, w.n + 1)
    marks = [W.column.MARK_VOLUME_L[s] for s in W.CROSSING_SENSORS]
    v = tr.v_l[sl]
    state = []
    for k, name in enumerate(W.CROSSING_SENSORS):
        wet = w.wet[name][sl]
        z = np.where(wet, marks[k] - v, v - marks[k])
        state.append(STATE_SOFT_L * np.logaddexp(0.0, z / STATE_SOFT_L))
    out = {"state": (np.concatenate(state) - 0.0) / SIGMA["state"]}
    rows = W.match_crossings(w.events, W.twin_events(tr.v_l))
    cap = W.CROSSING_CAP_MIN
    out["cross"] = np.array([cap * math.tanh(r[4] / cap) for r in rows]) / SIGMA["cross"]
    nose = np.clip(tr.obs[sl, OBS["obs__nose_lhe_pct"]], 0.0, 100.0)
    rec = w.nose_pct[sl]
    r = nose - rec
    r = np.where(w.nose_sat_high[sl], np.maximum(100.0 - nose, 0.0), r)       # true value at or beyond 100: only a
    r = np.where(w.nose_sat_low[sl], np.maximum(nose - 0.0, 0.0), r)          # twin short of it is wrong
    out["nose"] = r[w.nose_ok[sl]] / SIGMA["nose"]
    p = np.log(np.maximum(_pressure(tr.obs)[sl], LOG_P_FLOOR_TORR))
    out["logp"] = (p - np.log(np.maximum(w.p_torr[sl], LOG_P_FLOOR_TORR))) / SIGMA["logp"]
    m = np.log1p(np.maximum(tr.obs[sl, OBS["obs__main_return_slm"]], 0.0))
    out["main"] = (m - np.log1p(np.maximum(w.main_slm[sl], 0.0))) / SIGMA["main"]
    mm = w.manifold_mask[sl] & np.isfinite(w.manifold_psi[sl])
    out["manifold"] = (tr.obs[sl, OBS["obs__return_manifold_psi"]] - w.manifold_psi[sl])[mm] / SIGMA["manifold"]
    wm = w.wall_mask[sl]
    out["wall_t"] = (np.log(np.maximum(tr.t_wall_k[sl], 1.0)) - np.log(w.cernox_k[sl]))[wm] / SIGMA["wall_t"]
    lhe = []
    for a, b, rec_l in w.fills:
        lhe.append((tr.lhe[a:b + 1].sum() - rec_l) / max(SIGMA["lhe"], 0.25 * rec_l))
    out["lhe"] = np.array(lhe)
    return out


def term_lengths(w: W.Window) -> dict[str, int]:
    sl = slice(1, w.n + 1)
    return {"state": 3 * w.n, "cross": len(w.events), "nose": int(w.nose_ok[sl].sum()),
            "logp": w.n, "main": w.n, "manifold": int((w.manifold_mask[sl] & np.isfinite(w.manifold_psi[sl])).sum()),
            "wall_t": int(w.wall_mask[sl].sum()), "lhe": len(w.fills)}


def window_terms(frame: pd.DataFrame, w: W.Window, params: GreyBoxParams, resistors: ResistorModel,
                 cfg: EnvConfig) -> dict[str, np.ndarray]:
    """Weighted residual vectors of one window (a failed or non-finite rollout gives `PENALTY` throughout)."""
    try:
        r = raw_terms(w, rollout(frame, w, params, resistors, cfg))
    except Exception:                                    # a parameter set the physics cannot run
        r = {k: np.full(n, PENALTY / TIER[k]) for k, n in term_lengths(w).items()}
    return {k: np.nan_to_num(TIER[k] * soft(r[k]), nan=PENALTY, posinf=PENALTY, neginf=-PENALTY) for k in TERMS}


# ------------------------------------------------------------------ evaluation over windows (process pool)


_CTX: dict = {}


def _set_context(frames, windows, base, resistors, cfg):
    _CTX.update(frames=frames, windows=windows, base=base, resistors=resistors, cfg=cfg)


def _eval_chunk(task):
    """Worker: the weighted terms of windows [i0, i1) at the parameter vector `u`."""
    u, i0, i1 = task
    c = _CTX
    params = fp.u_to_params(np.asarray(u), c["base"])
    return [window_terms(c["frames"][w.episode_id], w, params, c["resistors"], c["cfg"]) for w in c["windows"][i0:i1]]


class Evaluator:
    """Weighted residuals of the whole window set, optionally on a process pool (fork: the data stay shared)."""

    def __init__(self, frames, windows, base, resistors, cfg, workers: int = 1):
        self.windows, self.base = windows, base
        self.norm = term_norms(windows)
        _set_context(frames, windows, base, resistors, cfg)
        self.workers = max(1, workers)
        self.pool = mp.get_context("fork").Pool(self.workers) if self.workers > 1 else None
        k = max(1, math.ceil(len(windows) / (self.workers * 2)))
        self.chunks = [(i, min(i + k, len(windows))) for i in range(0, len(windows), k)]
        self.n_eval = 0

    def close(self):
        if self.pool is not None:
            self.pool.close()
            self.pool.join()

    def terms_many(self, us: list[np.ndarray]) -> list[list[dict]]:
        """For each parameter vector, the per-window term dicts (one pool pass for all of them)."""
        tasks = [(u, a, b) for u in us for a, b in self.chunks]
        res = self.pool.map(_eval_chunk, tasks, chunksize=1) if self.pool else [_eval_chunk(t) for t in tasks]
        self.n_eval += len(us)
        per = len(self.chunks)
        return [[t for chunk in res[j * per:(j + 1) * per] for t in chunk] for j in range(len(us))]

    def flatten(self, per_window: list[dict]) -> np.ndarray:
        return np.concatenate([self.norm[k] * t[k] for t in per_window for k in TERMS])


def term_norms(windows: list[W.Window]) -> dict[str, float]:
    """Per-term factor sqrt(windows / residuals of the term): every term then weighs as if it had one residual per
    window, so the tier weights alone set the order (crossings and nose first)."""
    counts = {k: 0 for k in TERMS}
    for w in windows:
        for k, n in term_lengths(w).items():
            counts[k] += n
    return {k: math.sqrt(len(windows) / counts[k]) if counts[k] else 0.0 for k in TERMS}


def balanced_loss(per_window: list[dict], norm: dict[str, float]) -> dict[str, float]:
    """Each term's share of the normalised loss (what the optimiser sees, the prior excluded)."""
    return {k: float(norm[k] ** 2 * sum(np.sum(t[k] ** 2) for t in per_window)) for k in TERMS}


def chi2_table(per_window: list[dict]) -> pd.DataFrame:
    """Sum of squared weighted residuals per window and term."""
    return pd.DataFrame([{k: float(np.sum(t[k] ** 2)) for k in TERMS} for t in per_window])


# ------------------------------------------------------------------ optimiser


def optimise(ev: Evaluator, u0: np.ndarray, u_prior: np.ndarray, max_nfev: int, verbose: int = 1):
    """`least_squares` (trf, linear loss on the soft_l1 pseudo-residuals) over the normalised windows plus the loose
    prior; the Jacobian by forward differences."""
    lo, hi = fp.bounds_u()
    steps = np.array([s.u_step for s in fp.SPECS])

    def resid(u):
        return np.concatenate([ev.flatten(ev.terms_many([u])[0]), fp.prior_residuals(u, u_prior)])

    def jac(u):
        us, signs = [], []
        for j in range(len(u)):
            sgn = 1.0 if u[j] + steps[j] <= hi[j] else -1.0                 # step away from an upper bound
            d = np.array(u, float)
            d[j] += sgn * steps[j]
            us.append(d)
            signs.append(sgn)
        base_t = ev.terms_many([u] + us)
        r0 = np.concatenate([ev.flatten(base_t[0]), fp.prior_residuals(u, u_prior)])
        cols = []
        for j, (d, sgn) in enumerate(zip(us, signs)):
            rj = np.concatenate([ev.flatten(base_t[j + 1]), fp.prior_residuals(d, u_prior)])
            cols.append((rj - r0) / (sgn * steps[j]))
        return np.column_stack(cols)

    return least_squares(resid, u0, jac=jac, bounds=(lo, hi), method="trf", loss="linear",
                         x_scale="jac", max_nfev=max_nfev, ftol=1e-4, xtol=1e-6, gtol=1e-6, verbose=verbose)


# ------------------------------------------------------------------ data


def load_train_frames(dataset_dir: Path) -> tuple[dict[str, pd.DataFrame], str]:
    """Train episodes of the dataset folder (only train.parquet is opened) and the SHA-256 of that file."""
    path = Path(dataset_dir) / "train.parquet"
    eps = DatasetEpisodes(Path(dataset_dir), splits=("train",))
    frames = {e: eps.get(e).frame for e in eps.ids("train")}
    for f in frames.values():
        W.assert_train_only(f)
    return frames, hashlib.sha256(path.read_bytes()).hexdigest()


def select_windows(windows: list[W.Window], max_windows: int | None, seed: int) -> list[W.Window]:
    """All windows, or a seeded random subset of `max_windows` (kept in time order) for a quick run."""
    if max_windows is None or max_windows >= len(windows):
        return windows
    idx = np.sort(np.random.default_rng(seed).choice(len(windows), size=max_windows, replace=False))
    return [windows[i] for i in idx]


# ------------------------------------------------------------------ crossing report


def crossing_table(frames, windows, params, resistors, cfg) -> pd.DataFrame:
    """The true matched crossing errors (minutes) per recorded crossing, for the report."""
    rows = []
    for w in windows:
        tr = rollout(frames[w.episode_id], w, params, resistors, cfg)
        for k, d, t_rec, t_tw, err in W.match_crossings(w.events, W.twin_events(tr.v_l)):
            rows.append({"window": w.key, "episode": w.episode_id, "sensor": W.CROSSING_SENSORS[k],
                         "direction": "wet" if d > 0 else "dry", "t_rec_min": t_rec, "t_twin_min": t_tw,
                         "error_min": err if not math.isnan(t_tw) else math.nan,
                         "time": w.time0 + pd.Timedelta(minutes=t_rec)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ the CLI's fit


def run_fit(dataset: Path, out: Path, constants: Path, resistors_path: Path | None, *, seed: int = 0,
            max_windows: int | None = None, max_nfev: int = 30, workers: int = 1, n_steps: int = W.N_STEPS,
            stride: int = W.STRIDE, write_params: bool = True, verbose: int = 1,
            init: Path | None = None) -> dict:
    """Fit on the train windows, write params.json (with data hash and date) and fit_log.csv into `out`."""
    t_start = time.time()
    frames, data_hash = load_train_frames(dataset)
    all_windows = W.build_windows(frames, n_steps, stride)
    windows = select_windows(all_windows, max_windows, seed)
    cfg = EnvConfig.from_constants(constants) if Path(constants).exists() else EnvConfig()
    resistors = load_model(resistors_path)
    base = GreyBoxParams()
    u_prior, u0 = fp.prior_u(base), fp.start_u(base)
    if init is not None:                                 # warm start from an earlier fit (the prior stays the prior)
        u0 = fp.start_u(load_params(Path(init)))
    ev = Evaluator(frames, windows, base, resistors, cfg, workers)
    try:
        pre = ev.terms_many([u_prior])[0]
        res = optimise(ev, u0, u_prior, max_nfev=max_nfev, verbose=verbose)
        post = ev.terms_many([res.x])[0]
    finally:
        ev.close()
    fitted = fp.u_to_params(res.x, base)
    prior_params = base
    log = pd.concat([
        pd.DataFrame({"window": [w.key for w in windows], "episode": [w.episode_id for w in windows],
                      "start_time": [w.time0 for w in windows], "steps": [w.n for w in windows],
                      "has_fill": [w.has_fill for w in windows]}),
        chi2_table(pre).add_prefix("prior__"), chi2_table(post).add_prefix("fit__")], axis=1)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    log.to_csv(out / "fit_log.csv", index=False)
    vals, prior_vals = fp.u_to_values(res.x), fp.to_values(prior_params)
    table = pd.DataFrame([{"parameter": s.name, "prior": prior_vals[s.name], "fitted": vals[s.name], "lo": s.lo,
                           "hi": s.hi, "at_bound": bool(abs(vals[s.name] - s.lo) <= 1e-3 * (s.hi - s.lo)
                                                        or abs(vals[s.name] - s.hi) <= 1e-3 * (s.hi - s.lo))}
                          for s in fp.SPECS])
    table.to_csv(out / "fit_parameters.csv", index=False)
    meta = {"stage": 1, "issue": 41, "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "data": "outputs/dataset/train.parquet (lbl__split == train: L06 + L07)", "data_sha256": data_hash,
            "seed": seed, "windows": len(windows), "windows_available": len(all_windows), "window_steps": n_steps,
            "stride_min": stride, "init": str(init) if init else None, "max_nfev": max_nfev, "nfev": int(res.nfev), "njev": int(res.njev or 0),
            "status": int(res.status), "message": str(res.message), "cost": float(res.cost),
            "wall_time_s": round(time.time() - t_start, 1),
            "loss_prior": {k: float(chi2_table(pre)[k].sum()) for k in TERMS},
            "loss_fit": {k: float(chi2_table(post)[k].sum()) for k in TERMS},
            "balanced_loss_prior": balanced_loss(pre, ev.norm), "balanced_loss_fit": balanced_loss(post, ev.norm),
            "at_bound": [r["parameter"] for r in table.to_dict("records") if r["at_bound"]]}
    if write_params:
        save_params(fitted, out / "params.json", meta)
    (out / "fit_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return {"params": fitted, "meta": meta, "table": table, "log": log, "windows": windows, "frames": frames,
            "cfg": cfg, "resistors": resistors, "result": res}
