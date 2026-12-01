"""Installed cost, LCOE (Eq. 4) and CO2 (Eq. 5).

Installed cost = number of panels x installed cost per panel, where the panel
count is the number of panels needed to reach the desired array size. The FPV
per-panel cost excludes its export route (submarine cable to shore + overland
tie line to the POI), which is added from the array position so placement
remains cost-sensitive.

All money in real (constant) dollars; r is the real discount rate.

LCOE = [C_cap + sum_t C_om/(1+r)^t] / [sum_t E_1 (1-d)^(t-1)/(1+r)^t]

Closed form (verification V3), q = (1-d)/(1+r):
    sum_t C_om/(1+r)^t           = C_om [1 - (1+r)^-n] / r
    sum_t E_1(1-d)^(t-1)/(1+r)^t = E_1/(1+r) * (1 - q^n)/(1 - q)
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def n_panels(target_mw: float, panel_w: float) -> int:
    """Panels needed to reach the desired array size (rounded up)."""
    return int(np.ceil(target_mw * 1e6 / panel_w - 1e-9))


def capex(sys: str, inp: dict, panels: int, sub_cable_km: float = 0.0, tie_mi: float = 0.0) -> pd.DataFrame:
    """Installed cost build-up ($). ``sys`` in {'fpv', 'gnd'}."""
    if sys == "gnd":
        rows = [("Panels installed (all-in)", inp["c_gnd_per_panel"] * panels)]
    else:
        rows = [("Panels installed on floats", inp["c_fpv_per_panel"] * panels),
                ("Submarine / floating export cable", inp["c_sub_cable_per_km"] * sub_cable_km * 1e6),
                ("Overland tie line to POI", inp["c_tie_per_mi"] * tie_mi * 1e6)]
    return pd.DataFrame(rows, columns=["item", "cost"])


def lcoe_table(om_per_yr: float, e1_mwh: float, d: float, r: float, n: int) -> pd.DataFrame:
    t = np.arange(1, n + 1)
    e = e1_mwh * (1 - d) ** (t - 1)
    disc = (1 + r) ** -t
    return pd.DataFrame(dict(year=t, energy_mwh=e, om=om_per_yr, disc=disc,
                             pv_energy=e * disc, pv_om=om_per_yr * disc))


def lcoe(capex_total, tbl):
    return (capex_total + tbl.pv_om.sum()) / tbl.pv_energy.sum()


def lcoe_closed_form(capex_total, om, e1, d, r, n):
    q = (1 - d) / (1 + r)
    pv_om = om * (1 - (1 + r) ** -n) / r
    pv_e = e1 / (1 + r) * (1 - q ** n) / (1 - q)
    return (capex_total + pv_om) / pv_e


def crf(r, n):
    """Capital recovery factor: annualises a present cost."""
    return r * (1 + r) ** n / ((1 + r) ** n - 1)
