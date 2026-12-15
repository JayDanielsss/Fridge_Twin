"""`FillEnv`: the Gymnasium environment shared by every fill twin (#5).

One step = one minute. The agent sets absolute targets for the run and bypass valves, a separator set point, and the
GV bypass as PID (pressure set point, Torr) or manual (position, turns). The environment applies the interlocks,
moves the valves at the drive speed, asks the twin backend for the next minute, tracks fills and fail states, keeps
the magnet bookkeeping and computes the reward. Spec: CLAUDE_DOCs/specs/2026-12-14-fill-env-design.md.
"""

from __future__ import annotations

import math

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from ..dataset.adapter import FRIDGE_100_SWITCH_TORR
from ..dataset.vapour import its90_t
from .backend import StepInput, TwinBackend
from .config import GVB_MANUAL_MAX_TURNS, SEPARATOR_SETPOINTS_SLM, VALVE_MAX_TURNS, EnvConfig
from .disturbances import DisturbanceSchedule
from .episodes import CTX_FEATURES, OBS_CHANNELS, VALVE_CHANNELS, Episode
from .events import FillMonitor, StepEvents, apply_interlocks
from .pid import GVBypassPID
from .valves import move

GV_MODES = ("pid", "manual")
GV_VALUE_MAX = 800.0          # the gv_value box holds Torr (pid) or turns (manual)


def fridge_pressure_torr(obs: dict[str, float]) -> float:
    """Fridge/100 below its switch point, else Fridge/1000 (as dataset.setpoint.fridge_pressure)."""
    p100, p1000 = obs.get("obs__fridge_100_torr", math.nan), obs.get("obs__fridge_1000_torr", math.nan)
    return p100 if (not math.isnan(p100) and p100 < FRIDGE_100_SWITCH_TORR) else p1000


def bath_t_k(obs: dict[str, float]) -> float:
    return float(its90_t(fridge_pressure_torr(obs)))


def action_space() -> spaces.Dict:
    box = lambda hi: spaces.Box(0.0, hi, shape=(1,), dtype=np.float32)  # noqa: E731
    return spaces.Dict({"run_valve": box(VALVE_MAX_TURNS), "bypass_valve": box(VALVE_MAX_TURNS),
                        "separator": spaces.Discrete(len(SEPARATOR_SETPOINTS_SLM)),
                        "gv_mode": spaces.Discrete(len(GV_MODES)), "gv_value": box(GV_VALUE_MAX)})


def observation_space() -> spaces.Dict:
    inf = np.float32(np.inf)
    return spaces.Dict({"obs": spaces.Box(-inf, inf, shape=(len(OBS_CHANNELS),), dtype=np.float32),
                        "ctx": spaces.Box(-inf, inf, shape=(len(CTX_FEATURES),), dtype=np.float32),
                        "setpoint_k": spaces.Box(0.0, 10.0, shape=(1,), dtype=np.float32)})


def _scalar(v) -> float:
    return float(np.asarray(v, dtype=float).reshape(-1)[0])


class FillEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, backend: TwinBackend, episodes=None, config: EnvConfig | None = None):
        """`episodes`: anything with `get(episode_id) -> Episode` (e.g. DatasetEpisodes); or pass an Episode to reset."""
        self.backend, self.episodes = backend, episodes
        self.cfg = config or EnvConfig()
        self.action_space, self.observation_space = action_space(), observation_space()
        self.monitor = FillMonitor(self.cfg.fail)
        self.pid = GVBypassPID(self.cfg.pid, self.cfg.gvb_min_turns, self.cfg.gvb_max_turns)
        self.episode: Episode | None = None

    # ------------------------------------------------------------------ reset

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        """options: `episode` (an Episode or an id), `setpoint_k` (default: the episode's inferred setpoint),
        `disturbances` (a DisturbanceSchedule; default: the recorded ones)."""
        super().reset(seed=seed)
        options = options or {}
        ep = options.get("episode")
        if ep is None:
            raise ValueError("reset(options={'episode': ...}) is required")
        self.episode = ep if isinstance(ep, Episode) else self.episodes.get(ep)
        sp = options.get("setpoint_k")
        self.setpoint_k = float(sp) if sp is not None else self.episode.default_setpoint_k()
        self.disturbances = options.get("disturbances") or DisturbanceSchedule.from_episode(self.episode)
        self.t = 0
        self.obs = self.backend.reset(self.episode)
        self.valves = {k: _nan0(self.obs.get(c)) for k, c in VALVE_CHANNELS.items()}
        self.pid.reset(self.valves["gvb"])
        self.monitor.reset(self.obs)
        self.op_draw, self.op_draw_unknown = self.episode.operator_draw_per_minute()
        self.agent_cum = self.op_cum = 0.0
        self.ctx = self.episode.context_at(0)
        info = self._info(StepEvents(nose_dry=self.monitor.nose_dry), [], 0.0, {})
        return self._observation(), info

    # ------------------------------------------------------------------ step

    def step(self, action: dict):
        if self.episode is None:
            raise RuntimeError("reset() first")
        if self.t >= len(self.episode) - 1:
            raise RuntimeError("episode is over: reset()")
        cfg, dt_s = self.cfg, self.cfg.step_s
        rv_t = min(max(_scalar(action["run_valve"]), 0.0), VALVE_MAX_TURNS)
        bv_t = min(max(_scalar(action["bypass_valve"]), 0.0), VALVE_MAX_TURNS)
        sep = SEPARATOR_SETPOINTS_SLM[int(action["separator"])]
        gv_mode = GV_MODES[int(action["gv_mode"])]
        gv_value = _scalar(action["gv_value"])
        if gv_mode == "pid":
            gv_t = self.pid.update(fridge_pressure_torr(self.obs), gv_value, dt_s / 60.0)
            gv_lo, gv_hi = cfg.gvb_min_turns, cfg.gvb_max_turns
        else:
            gv_lo, gv_hi = 0.0, GVB_MANUAL_MAX_TURNS
            gv_t = min(max(gv_value, gv_lo), gv_hi)
            self.pid.reset(gv_t)                       # bumpless switch to PID later

        rv_t, bv_t, trips = apply_interlocks(rv_t, bv_t, self.obs, self.monitor.fill_open_min, cfg.interlocks)
        mv = {"rv": move(self.valves["rv"], rv_t, cfg.rv_speed, dt_s, 0.0, VALVE_MAX_TURNS),
              "bv": move(self.valves["bv"], bv_t, cfg.bv_speed, dt_s, 0.0, VALVE_MAX_TURNS),
              "gvb": move(self.valves["gvb"], gv_t, cfg.gvb_speed, dt_s, gv_lo, gv_hi)}

        self.t += 1
        ctx = self.episode.context_at(self.t, self.agent_cum - self.op_cum)
        out = self.backend.step(StepInput(step=self.t, valves_end={k: m.end for k, m in mv.items()},
                                          valves_mean={k: m.mean for k, m in mv.items()}, separator_slm=sep,
                                          gv_mode=gv_mode, gv_setpoint_torr=gv_value if gv_mode == "pid" else None,
                                          context=ctx))
        prev_obs, self.obs = self.obs, dict(out.obs)
        self.valves = {k: m.end for k, m in mv.items()}
        ev = self.monitor.update(self.valves["rv"], self.valves["bv"], sep, self.obs, self.episode.top_cup, prev_obs)

        self.agent_cum += out.lhe_drawn
        self.op_cum += float(self.op_draw[self.t])
        self.ctx = self.episode.context_at(self.t, self.agent_cum - self.op_cum)

        reward, parts = self._reward(ev, out.lhe_drawn)
        terminated = ev.overfill or ev.target_warm
        truncated = not terminated and self.t >= len(self.episode) - 1
        info = self._info(ev, trips, out.lhe_drawn, parts)
        info["action_applied"] = {"run_valve_target": rv_t, "bypass_valve_target": bv_t, "gvb_target": gv_t,
                                  "separator_slm": sep, "gv_mode": gv_mode, "gv_value": gv_value}
        info["valves_mean"] = {k: m.mean for k, m in mv.items()}
        info["extras"] = dict(out.extras)
        return self._observation(), reward, terminated, truncated, info

    # ------------------------------------------------------------------ helpers

    def _reward(self, ev: StepEvents, lhe_drawn: float) -> tuple[float, dict[str, float]]:
        r = self.cfg.reward
        parts = {"temp": 0.0, "lhe": -r.w_lhe_per_l * lhe_drawn, "fail": 0.0}
        suspended = ev.fill_open or ev.boiloff_cooling or ev.nose_dry
        t = bath_t_k(self.obs)
        if not suspended and not math.isnan(t):
            parts["temp"] = -r.w_temp_per_k * abs(t - self.setpoint_k)
        fail = 0.0
        fail -= r.overfill if ev.overfill else 0.0
        fail -= r.target_warm if ev.target_warm else 0.0
        fail -= r.nose_dry_entry if ev.nose_dry_entered else 0.0
        fail -= r.nose_dry_per_step if (ev.nose_dry and not ev.boiloff_cooling) else 0.0
        fail -= r.fill_stall if ev.fill_stall else 0.0
        parts["fail"] = fail
        return float(sum(parts.values())), parts

    def _observation(self) -> dict[str, np.ndarray]:
        return {"obs": np.array([self.obs.get(c, np.nan) for c in OBS_CHANNELS], dtype=np.float32),
                "ctx": np.array([self.ctx[k] for k in CTX_FEATURES], dtype=np.float32),
                "setpoint_k": np.array([self.setpoint_k], dtype=np.float32)}

    def _info(self, ev: StepEvents, trips: list[str], lhe_drawn: float, parts: dict) -> dict:
        return {"t": self.t, "time": self.episode.frame.index[self.t], "episode_id": self.episode.episode_id,
                "lhe_drawn": lhe_drawn, "agent_cum_draw_l": self.agent_cum, "operator_cum_draw_l": self.op_cum,
                "magnet_level_bookkept": self.ctx["magnet_lhe_l_bookkept"],
                "operator_draw_unknown": list(self.op_draw_unknown),
                "interlock_tripped": list(trips),
                "fault_labels": {"fail_states": ev.fail_states(), "disturbances": self.disturbances.active(self.t),
                                 "interlocks": list(trips)},
                "events": ev, "reward_parts": dict(parts), "bath_t_k": bath_t_k(self.obs)}


def _nan0(v) -> float:
    return 0.0 if v is None or math.isnan(v) else float(v)
