"""Open-water evaporation with and without a floating array (daily Penman).

Penman (1948) combination equation in the form given by Shuttleworth (1993),
*Handbook of Hydrology*, ch. 4:

    E = [ D * Rn + g * f(u2) * (es - ea) ] / [ lambda * (D + g) ]        (mm/day)
    f(u2) = 6.43 (1 + 0.536 u2)                                           (MJ m^-2 d^-1 kPa^-1)

with Rn the net radiation at the water surface (MJ m^-2 d^-1):

    Rn = (1 - a_w) Rs + L_down - eps_w * sigma * T^4

Under the array, three physical changes are applied to the same weather:
  1. a fraction ``f_cover`` of the water surface is physically covered by floats
     (no free-water evaporation there);
  2. on the remaining open water, the modules intercept a fraction ``f_shade``
     of the shortwave, and that same view fraction of the sky is replaced by the
     module underside radiating long-wave at roughly air temperature;
  3. wind over the water is reduced to ``k_wind`` x the open-lake value.
The evaporation reduction R = 1 - E_covered / E_open is therefore an output.

Simplifications: water-surface temperature is taken as air temperature (standard
Penman assumption) and lake heat storage is neglected, so monthly phasing is
approximate while annual totals are the decision-relevant quantity.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SIGMA = 4.903e-9  # Stefan-Boltzmann, MJ m^-2 d^-1 K^-4
MM_PER_FT = 304.8


def daily_met(tmy: pd.DataFrame, z0_water=0.0002) -> pd.DataFrame:
    t = tmy.set_index("time").tz_convert("America/Denver")
    d = pd.DataFrame(dict(
        t=t["t_air"].resample("D").mean(),
        rh=t["rh"].resample("D").mean(),
        u10=t["ws10"].resample("D").mean(),
        p_kpa=t["pressure"].resample("D").mean() / 1000,
        rs=t["ghi"].resample("D").sum() * 3600 / 1e6,        # MJ/m^2/d
        lw=t["lw_down"].resample("D").sum() * 3600 / 1e6,    # MJ/m^2/d
    )).dropna()
    d["u2"] = d["u10"] * np.log(2 / z0_water) / np.log(10 / z0_water)
    return d


def penman(t, rh, u2, p_kpa, rs, lw_down, albedo=0.06, eps=0.97):
    es = 0.6108 * np.exp(17.27 * t / (t + 237.3))
    ea = es * rh / 100
    delta = 4098 * es / (t + 237.3) ** 2
    gamma = 0.000665 * p_kpa
    lam = 2.501 - 0.002361 * t
    rn = (1 - albedo) * rs + lw_down - eps * SIGMA * (t + 273.15) ** 4
    e = (delta * rn + gamma * 6.43 * (1 + 0.536 * u2) * (es - ea)) / (lam * (delta + gamma))
    return np.clip(e, 0, None), rn


def evaporation(tmy: pd.DataFrame, p: dict) -> pd.DataFrame:
    """Daily open-water and under-array evaporation depth (mm/day)."""
    d = daily_met(tmy)
    e_open, rn_open = penman(d.t, d.rh, d.u2, d.p_kpa, d.rs, d.lw, p["albedo_water"])
    fs = p["f_shade"]
    lw_panel = SIGMA * (d.t + 273.15) ** 4          # module underside ~ air temperature
    rs_u = (1 - fs) * d.rs
    lw_u = (1 - fs) * d.lw + fs * lw_panel
    e_u, rn_u = penman(d.t, d.rh, p["k_wind"] * d.u2, d.p_kpa, rs_u, lw_u, p["albedo_water"])
    e_cov = (1 - p["f_cover"]) * e_u
    return pd.DataFrame(dict(e_open=e_open, e_cov=e_cov, rn_open=rn_open, rn_under=rn_u), index=d.index)


def summary(ev: pd.DataFrame, area_acres: float) -> dict:
    open_ft = ev.e_open.sum() / MM_PER_FT
    cov_ft = ev.e_cov.sum() / MM_PER_FT
    return dict(e_open_ft=open_ft, e_cov_ft=cov_ft, reduction=1 - cov_ft / open_ft,
                saved_af=area_acres * (open_ft - cov_ft),
                open_af_on_footprint=area_acres * open_ft)


def monthly(ev: pd.DataFrame, area_acres: float) -> pd.DataFrame:
    m = ev.groupby(ev.index.month)[["e_open", "e_cov"]].sum()
    m["saved_af"] = area_acres * (m.e_open - m.e_cov) / MM_PER_FT
    return m


def rise_annual_depth(rise_af: pd.Series, lake_acres: float) -> pd.Series:
    """Measured annual evaporation depth (ft/yr) from Reclamation daily acre-ft, full years only."""
    s = rise_af.copy()
    s.index = pd.to_datetime(s.index)
    yr = s.groupby(s.index.year).agg(["sum", "count"])
    yr = yr[yr["count"] >= 360]
    return yr["sum"] / lake_acres
