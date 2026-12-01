"""Hourly PV performance model (fundamental equations).

Chain for each hour t:
  1. Solar position (solar.py)                          -> zenith, azimuth
  2. Plane-of-array irradiance, Liu-Jordan isotropic   -> G_poa = B*vis + D_sky*SVF + R_gnd
  3. Module wind speed from 10 m wind, log law          -> u_m = u10 ln(h/z0)/ln(10/z0)
  4. Cell temperature, Faiman (2008) model              -> T_c = T_a + G_poa/(U0 + U1 u_m)
  5. DC power with temperature coefficient & losses     -> P_dc = P_stc (G_poa/1000)(1+gamma(T_c-25))(1-L)
  6. AC power, constant inverter efficiency + clipping  -> P_ac = min(eta P_dc, P_stc/ILR)

The floating-vs-land "cooling gain" is therefore an *output*: the two systems
differ in heat-loss coefficients (U0, U1), surface roughness z0, module height and
albedo, all of which are inputs with literature ranges.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import solar

HOURS_PER_MONTH = np.array([744, 672, 744, 720, 744, 720, 744, 744, 720, 744, 720, 744])


def wind_at_height(ws10, h, z0):
    """Neutral log-law wind profile from 10 m to height h (m) over roughness z0 (m)."""
    return ws10 * np.log(h / z0) / np.log(10.0 / z0)


def geometry(tmy: pd.DataFrame, lat, lon, mount: str, tilt, azimuth, gcr, max_angle=60.0,
             albedo=0.2, time_offset_min=0.0):
    """Sun position and unshaded POA components for a mounting type."""
    sun = solar.solar_position(tmy["time"], lat, lon, offset_min=time_offset_min)
    if mount == "tracker":
        st, sa = solar.single_axis_tracker(sun["zenith"], sun["azimuth"], max_angle, gcr)
        comp = solar.poa_components(tmy, sun, st, sa, albedo, fixed=False)
    else:
        comp = solar.poa_components(tmy, sun, tilt, azimuth, albedo, gcr=gcr, fixed=True)
    return sun, comp


def run(tmy: pd.DataFrame, sun: dict, comp: dict, p: dict, vis=None, svf=1.0) -> pd.DataFrame:
    """Hourly simulation for one array. ``p`` holds system parameters (see below).

    vis : beam-visibility fraction per hour (terrain), default 1.
    svf : sky-view factor applied to sky diffuse, default 1.
    Required keys in p: pdc_mw, u0, u1, mod_h, z0, gamma, losses, inv_eff, ilr.
    """
    vis = np.ones(len(tmy)) if vis is None else vis
    g_poa = comp["beam"] * vis + comp["sky"] * svf + comp["ground"]
    u_m = wind_at_height(tmy["ws10"].values, p["mod_h"], p["z0"])
    t_cell = tmy["t_air"].values + g_poa / (p["u0"] + p["u1"] * u_m)
    p_dc = p["pdc_mw"] * (g_poa / 1000.0) * (1 + p["gamma"] * (t_cell - 25.0)) * (1 - p["losses"])
    p_dc = np.clip(p_dc, 0, None)
    p_ac_max = p["pdc_mw"] / p["ilr"]
    p_ac_raw = p["inv_eff"] * p_dc
    p_ac = np.minimum(p_ac_raw, p_ac_max)
    return pd.DataFrame(dict(time=tmy["time"].values, g_poa=g_poa, t_cell=t_cell, t_air=tmy["t_air"].values,
                             u_mod=u_m, p_dc=p_dc, p_ac=p_ac, clipped=p_ac_raw - p_ac,
                             beam=comp["beam"] * vis, sky=comp["sky"] * svf, ground=comp["ground"]))


def monthly(h: pd.DataFrame, pdc_mw: float, tz="America/Denver") -> pd.DataFrame:
    """Monthly totals: energy (MWh), POA insolation (kWh/m^2), capacity factor on DC rating."""
    t = pd.DatetimeIndex(h["time"]).tz_localize("UTC") if pd.DatetimeIndex(h["time"]).tz is None \
        else pd.DatetimeIndex(h["time"])
    m = t.month  # UTC month boundaries; local offset of 7 h shifts < 1% of a month
    g = h.assign(month=m).groupby("month")
    out = pd.DataFrame(dict(
        energy_mwh=g["p_ac"].sum(),
        poa_kwh_m2=g["g_poa"].sum() / 1000.0,
        clipped_mwh=g["clipped"].sum(),
        t_cell_daylight=g.apply(lambda d: np.average(d["t_cell"], weights=d["g_poa"] + 1e-9), include_groups=False),
        t_air_daylight=g.apply(lambda d: np.average(d["t_air"], weights=d["g_poa"] + 1e-9), include_groups=False),
    ))
    out["hours"] = HOURS_PER_MONTH
    out["cf_dc"] = out["energy_mwh"] / (pdc_mw * out["hours"])
    return out


def annual_summary(h: pd.DataFrame, pdc_mw: float, panel_w: float) -> dict:
    e = h["p_ac"].sum()                                    # MWh/yr (1 h steps)
    n_panels = pdc_mw * 1e6 / panel_w
    return dict(
        energy_mwh=e,
        cf_dc=e / (pdc_mw * 8760),
        kwh_per_panel=e * 1000 / n_panels,
        n_panels=n_panels,
        poa_kwh_m2=h["g_poa"].sum() / 1000,
        clipped_mwh=h["clipped"].sum(),
        t_cell_weighted=np.average(h["t_cell"], weights=h["g_poa"] + 1e-9),
    )
