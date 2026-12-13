"""When Heat-Ex Bottom counts as wet: a threshold that follows the bath temperature.

The fridge level resistors read higher when colder, and a sensor covered by liquid reads less the
warmer the bath: Heat-Ex Bottom wet is ~1445 ohm at 1.3 K, ~1403 ohm at 2.0 K and ~1265 ohm at 4 K
(ELOG #1123, ECL #5886, and the data around them). A fixed 1400 ohm therefore calls a wet sensor dry
above about 2 K.

Source (ADR-0005, train only): L06 + L07 minutes in hold / production / boil-off. Per 0.25 K bin of
bath temperature, the wet reference is the 97th percentile of Heat-Ex Bottom (its wet mode) and the
threshold sits `MARGIN_OHM` below it, because at 4 K a just-uncovered sensor reads only ~40 ohm under
its wet value. Bins with fewer than 100 minutes are left out (none between 2.25 and 2.5 K, 2.75 and 3 K,
3.25 and 3.5 K). The fit is reproduced by `Data_Analaysis/EDA/eda.py` (`wet_reference.csv`) and checked
in tests/test_wet.py. Between bins the threshold is linear in T; beyond them it is held flat.

Heat-Ex Top has no such table: in L06 + L07 it is rarely wet below 1.75 K and it is a known noisy
channel (ECL #5176, ECL #5863), so its upper percentile is not a wet mode. It keeps `Params.wet_ohm`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..dataset.setpoint import fridge_pressure
from ..dataset.vapour import its90_t

REF_QUANTILE = 0.97
MARGIN_OHM = 30.0
T_BIN_K = 0.25
MIN_BIN_MINUTES = 100

# bath T (bin centre, K) -> Heat-Ex Bottom wet threshold (ohm), fitted on L06 + L07
HX_BOT_THRESHOLD = pd.Series(
    [1426.0, 1412.0, 1408.0, 1389.0, 1373.0, 1313.0, 1293.0, 1271.0, 1255.0, 1253.0],
    index=pd.Index([1.125, 1.375, 1.625, 1.875, 2.125, 2.625, 3.125, 3.625, 3.875, 4.125], name="t_k"),
    name="threshold_ohm")


def bath_t(f: pd.DataFrame) -> pd.Series:
    """Bath temperature (K) from fridge pressure, as `der__fridge_t_k`: Fridge/100 when below its switch
    point, else Fridge/1000. A frame without `p100` uses Fridge/1000 alone."""
    p1000 = f["p_fridge"] if "p_fridge" in f else pd.Series(np.nan, index=f.index)
    p = fridge_pressure(p1000, f["p100"]) if "p100" in f else p1000
    return pd.Series(its90_t(p.to_numpy(float)), index=f.index)


def hx_bot_threshold(t_k: pd.Series, fallback_ohm: float) -> pd.Series:
    """Heat-Ex Bottom wet threshold per minute; `fallback_ohm` where bath T is unknown."""
    t = t_k.to_numpy(float)
    thr = np.interp(t, HX_BOT_THRESHOLD.index.to_numpy(float), HX_BOT_THRESHOLD.to_numpy(float))
    return pd.Series(np.where(np.isnan(t), fallback_ohm, thr), index=t_k.index)


def fit_hx_bot_threshold(hx_bot: pd.Series, t_k: pd.Series) -> pd.Series:
    """Re-fit the table from minutes of Heat-Ex Bottom and bath T (the rule in the module doc)."""
    d = pd.DataFrame({"r": hx_bot, "t": t_k}).dropna()
    edges = np.arange(np.floor(d.t.min() / T_BIN_K) * T_BIN_K, d.t.max() + T_BIN_K, T_BIN_K)
    g = d.groupby(pd.cut(d.t, edges), observed=True)["r"]
    n, q = g.size(), g.quantile(REF_QUANTILE)
    keep = n >= MIN_BIN_MINUTES
    return pd.Series((q[keep] - MARGIN_OHM).to_numpy(), index=pd.Index([b.mid for b in q.index[keep]], name="t_k"),
                     name="threshold_ohm")
