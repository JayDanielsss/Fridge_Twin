"""The fridge's liquid column: volume vs height, piecewise linear through the Confluence marks.

One connected column (nose -> heat-exchanger region -> shell beside the separator -> baffles) holds all eight level
resistors. Heights are from the fridge bottom (in), volumes up to the mark (L): `Data_Analaysis/notes/Sensor_note.md`
(Confluence table), as in the #6 design. V(h) is monotone, so it inverts.
"""

from __future__ import annotations

from bisect import bisect_right

# name, height (in), volume up to it (L)
MARKS = (
    ("nose_bottom", 0.0, 0.0),
    ("probe_top", 13.0, 2.4),          # nose level-probe top (~13 in)
    ("ann_plate_top", 16.7, 2.6),
    ("nose_top", 20.0, 3.6),           # ~20 in
    ("heat_ex_bottom", 22.9, 4.4),
    ("heat_ex_top", 29.8, 6.3),
    ("separator_bottom", 34.4, 9.2),
    ("separator_top", 36.8, 10.8),
    ("baffle_bottom", 39.0, 13.2),
    ("baffle_top", 45.2, 19.1),
    ("shell_top", 46.5, 20.2),
)
_H = [m[1] for m in MARKS]
_V = [m[2] for m in MARKS]
V_MAX_L = _V[-1]
H_MAX_IN = _H[-1]
MARK_VOLUME_L = {m[0]: m[2] for m in MARKS}
MARK_HEIGHT_IN = {m[0]: m[1] for m in MARKS}


def _interp(x: float, xs: list, ys: list) -> float:
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    i = bisect_right(xs, x) - 1
    return ys[i] + (x - xs[i]) * (ys[i + 1] - ys[i]) / (xs[i + 1] - xs[i])


def volume_l(height_in: float) -> float:
    """Liquid volume (L) of a column standing `height_in` above the fridge bottom (clipped to the shell)."""
    return _interp(height_in, _H, _V)


def height_in(volume: float) -> float:
    """Height (in) of the liquid surface for a column volume (L) (clipped to the shell)."""
    return _interp(volume, _V, _H)
