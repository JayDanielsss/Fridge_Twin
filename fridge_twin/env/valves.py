"""Valve motion within one step: linear toward the target at the drive speed (#4), then held.

The dataset's pots are 1-minute means, so a step reports the position at its end and its time mean.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ValveMove:
    end: float      # position at the end of the step (turns)
    mean: float     # time-mean position over the step (turns)


def move(pos: float, target: float, speed: float, dt_s: float, lo: float = 0.0, hi: float = 3.0) -> ValveMove:
    """Move from `pos` toward `target` (clipped to [lo, hi]) at `speed` turns/s for `dt_s` seconds."""
    if speed <= 0 or dt_s <= 0:
        raise ValueError("speed and dt_s must be positive")
    target = min(max(target, lo), hi)
    dist = target - pos
    t_move = abs(dist) / speed
    if t_move <= dt_s:
        # ramp for t_move, then hold at target: mean = target - dist * t_move / (2 dt)
        return ValveMove(end=target, mean=target - dist * t_move / (2 * dt_s))
    end = pos + speed * dt_s * (1 if dist > 0 else -1)
    return ValveMove(end=end, mean=(pos + end) / 2)
