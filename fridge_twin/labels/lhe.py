"""Operator LHe draw per fill, from the magnet LHe level (litres).

Nothing measures the LHe that flows into the nose, so it is inferred from the drop in the magnet
reservoir. The magnet level also falls on its own (boil-off and the separator's steady draw), so
the drop is corrected for that trend:

1. Fit a straight line to the magnet level in a **pre window** (`pre_min` minutes before the valve
   opens) and a **post window** (from `settle_min` after the valve closes, `post_min` long). The
   settle gap skips the level reading's transient after a fill.
2. Evaluate both lines at the middle of the fill. The draw is pre(t_mid) - post(t_mid): the step
   between the two trends, so the magnet's own fall during the fill is not counted.
3. If one window has too few points (< `min_points`), the other side's slope is used for both
   (method `trend_pre_only` / `trend_post_only`), anchored on the short side's mean if it has at least
   `anchor_points`. Otherwise the draw is unknown.
4. **Magnet fills** (QT dewars -> magnet) are kept out: minutes within `magnet_margin_min` of a
   magnet fill are kept out of the fit windows, which never reach across one (method gets
   `+magnet_fill_in_fit_window`); otherwise windows are widened up to `max_reach_min` to find
   enough points. A magnet fill that
   overlaps the fridge fill itself (or its settle gap) makes the draw unknown
   (method `magnet_fill_overlap`), because the two flows cannot be separated in one level reading.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

MIN = pd.Timedelta(minutes=1)


@dataclass(frozen=True)
class LheParams:
    pre_min: int = 60
    post_min: int = 60
    settle_min: int = 20
    min_points: int = 15
    magnet_margin_min: int = 30
    max_reach_min: int = 180
    widen_step_min: int = 15     # a fit window grows by this much at a time, up to max_reach_min
    anchor_points: int = 3       # a one-sided estimate needs this many points on the other side to anchor it


@dataclass
class DrawEstimate:
    litres: float
    method: str
    slope_pre_l_per_h: float = np.nan
    slope_post_l_per_h: float = np.nan
    magnet_fill_ids: str = ""


def _blocked(index: pd.DatetimeIndex, magnet_fills: pd.DataFrame | None, margin: pd.Timedelta,
             extra: list[tuple] = ()) -> np.ndarray:
    mask = np.zeros(len(index), dtype=bool)
    if magnet_fills is not None:
        for s, e in zip(magnet_fills.start, magnet_fills.end):
            mask |= (index >= s - margin) & (index <= e + margin)
    for s, e in extra:
        mask |= (index >= s) & (index <= e)
    return mask


def _fit(series: pd.Series, t0: pd.Timestamp):
    s = series.dropna()
    x = (s.index - t0) / pd.Timedelta(hours=1)
    slope, icpt = np.polyfit(np.asarray(x, dtype=float), s.to_numpy(dtype=float), 1)
    return slope, icpt   # value at t0 = icpt


def _window(level: pd.Series, blocked: pd.Series, a, b, want: int, reach: pd.Timedelta, forward: bool,
            step: pd.Timedelta = 15 * MIN):
    """Clean points in [a, b], widened away from the fill (up to `reach`) until `want` are found.

    The window never reaches past a blocked stretch (a magnet fill steps the level), so the fit only
    sees the level on the fill's own side of it."""
    while True:
        seg = blocked.loc[a:b]
        if seg.any():   # cut at the blocked minute nearest the fill
            if forward:
                b = seg.index[seg.to_numpy()][0] - MIN
            else:
                a = seg.index[seg.to_numpy()][-1] + MIN
            return level.loc[a:b].dropna()
        w = level.loc[a:b].dropna()
        if len(w) >= want or (b - a) >= reach:
            return w
        if forward:
            b = b + step
        else:
            a = a - step


def operator_draw(level: pd.Series, start, end, magnet_fills: pd.DataFrame | None = None,
                  other_fills: list[tuple] = (), p: LheParams = LheParams()) -> DrawEstimate:
    """LHe the operator drew from the magnet during the fridge fill [start, end] (litres)."""
    margin = p.magnet_margin_min * MIN
    overlap_ids = []
    if magnet_fills is not None and len(magnet_fills):
        hit = magnet_fills[(magnet_fills.start <= end + p.settle_min * MIN) & (magnet_fills.end >= start)]
        overlap_ids = list(hit.fill_id.astype(str))
    if overlap_ids:
        return DrawEstimate(np.nan, "magnet_fill_overlap", magnet_fill_ids=";".join(overlap_ids))

    blocked = pd.Series(_blocked(level.index, magnet_fills, margin, list(other_fills)), index=level.index)
    t_mid = start + (end - start) / 2
    pre = _window(level, blocked, start - p.pre_min * MIN, start - MIN, p.min_points,
                  p.max_reach_min * MIN, forward=False, step=p.widen_step_min * MIN)
    post_a = end + p.settle_min * MIN
    post = _window(level, blocked, post_a, post_a + p.post_min * MIN, p.min_points,
                   p.max_reach_min * MIN, forward=True, step=p.widen_step_min * MIN)

    used_ids = []
    if magnet_fills is not None and len(magnet_fills):
        lo, hi = start - p.max_reach_min * MIN, end + (p.settle_min + p.max_reach_min) * MIN
        near = magnet_fills[(magnet_fills.end + margin >= lo) & (magnet_fills.start - margin <= hi)]
        used_ids = list(near.fill_id.astype(str))

    ok_pre, ok_post = len(pre) >= p.min_points, len(post) >= p.min_points
    if not (ok_pre or ok_post):
        return DrawEstimate(np.nan, "no_clean_magnet_level", magnet_fill_ids=";".join(used_ids))
    sp = ip = sq = iq = np.nan
    if ok_pre:
        sp, ip = _fit(pre, t_mid)
    if ok_post:
        sq, iq = _fit(post, t_mid)
    if ok_pre and ok_post:
        method = "trend_both_sides"
    elif ok_pre:   # extrapolate the post side with the pre slope from its mean point
        method = "trend_pre_only"
        if len(post) < p.anchor_points:
            return DrawEstimate(np.nan, "no_post_level", sp, magnet_fill_ids=";".join(used_ids))
        x = (post.index - t_mid) / pd.Timedelta(hours=1)
        iq = float(post.mean() - sp * np.mean(np.asarray(x, dtype=float)))
    else:
        method = "trend_post_only"
        if len(pre) < p.anchor_points:
            return DrawEstimate(np.nan, "no_pre_level", np.nan, sq, ";".join(used_ids))
        x = (pre.index - t_mid) / pd.Timedelta(hours=1)
        ip = float(pre.mean() - sq * np.mean(np.asarray(x, dtype=float)))
    if used_ids:
        method += "+magnet_fill_in_fit_window"
    return DrawEstimate(round(float(ip - iq), 2), method, round(float(sp), 2) if pd.notna(sp) else np.nan,
                        round(float(sq), 2) if pd.notna(sq) else np.nan, ";".join(used_ids))
