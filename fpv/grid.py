"""LPEA load representation and operating strategy.

LPEA hourly load is not yet available (Analysis Plan, uncertainty 5). Until it is,
a synthetic hourly profile is built from LPEA's annual sales and assumed monthly
and diurnal shape factors, normalised so it sums exactly to the annual sales:

    L(t) = E_LPEA * f_month(m) * g_hour(h) / sum_t[ f_month * g_hour ]

If ``data/lpea_hourly_load.csv`` (columns: hour_of_year 0..8759, load_mw) is
present it replaces the synthetic profile automatically.

Operating strategy (no storage, inside the system boundary):
  1. PV output is taken first (zero marginal cost) and displaces market purchases.
  2. When PV exceeds (load - other must-take generation), the surplus is either
     exported at the surplus price or curtailed (surplus price = 0).
  3. Any remaining load is met by purchased power (the baseline).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import data

# Assumed shapes (flagged provisional). Winter-peaking rural mountain utility.
MONTH_SHAPE = np.array([1.15, 1.08, 1.00, 0.92, 0.88, 0.95, 1.05, 1.02, 0.92, 0.93, 1.03, 1.15])
HOUR_SHAPE = np.array([0.80, 0.77, 0.76, 0.76, 0.78, 0.85, 0.95, 1.04, 1.05, 1.02, 1.00, 0.98,
                       0.97, 0.96, 0.96, 0.98, 1.03, 1.12, 1.20, 1.21, 1.16, 1.06, 0.95, 0.86])


def load_profile(times_utc, annual_mwh: float, month_shape=MONTH_SHAPE, hour_shape=HOUR_SHAPE):
    f = data.DATA_DIR / "lpea_hourly_load.csv"
    if f.exists():
        d = pd.read_csv(f)
        l = d["load_mw"].values[:len(times_utc)]
        return l * annual_mwh / l.sum(), "LPEA measured (scaled to annual sales)"
    t = pd.DatetimeIndex(times_utc).tz_convert("America/Denver")
    w = np.asarray(month_shape)[t.month - 1] * np.asarray(hour_shape)[t.hour]
    return annual_mwh * w / w.sum(), "Synthetic (assumed shapes)"


def dispatch(pv_mw, load_mw, must_take_mw=0.0, curtail=False):
    headroom = np.clip(load_mw - must_take_mw, 0, None)
    absorbed = np.minimum(pv_mw, headroom)
    surplus = pv_mw - absorbed
    return dict(absorbed=absorbed, surplus=surplus, purchased=load_mw - must_take_mw - absorbed,
                absorbed_frac=absorbed.sum() / max(pv_mw.sum(), 1e-9),
                surplus_hours=int((surplus > 1e-6).sum()), curtailed=curtail)
