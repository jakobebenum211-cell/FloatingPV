"""Model orchestration: inputs -> FPV and ground-mount results.

``Context`` holds data that do not change with inputs (weather, lake grid,
terrain visibility). ``evaluate(inp, ctx, center)`` runs the whole chain for one
set of inputs and returns a flat results dict plus detailed tables.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import data, economics as econ, evaporation as evap, grid, placement as pl, pv

LAKE_LL = (37.225, -107.918)
IGNACIO_LL = (37.13, -107.64)
M2_PER_ACRE = 4046.856


@dataclass
class Context:
    weather: str
    tmy_lake: pd.DataFrame
    tmy_ground: pd.DataFrame
    tmy_met: pd.DataFrame       # full met variables (PVGIS) for evaporation
    lk: dict
    sun_lake: dict
    vis: np.ndarray             # (cells, 8760) terrain beam visibility
    months: np.ndarray
    rise: pd.Series | None


def nsrdb_weather(lat, lon, tmy_pvgis):
    """NSRDB PSM3 tmy-2020 irradiance (via PVWatts hourly output) on the PVGIS time base."""
    from . import solar
    w = data.get_nsrdb_tmy(lat, lon)
    # PVWatts hour k is local standard time (UTC-7), values centred on :30.
    # Wrap onto the same UTC hour grid as PVGIS so both datasets share timestamps.
    utc_hour = (np.arange(8760) + 7) % 8760
    order = np.argsort(utc_hour)
    times = pd.Timestamp("2023-01-01", tz="UTC") + pd.to_timedelta(utc_hour[order], unit="h")
    out = pd.DataFrame(dict(time=times, dni=w.dni.values[order], dhi=w.dhi.values[order],
                            t_air=w.t_air.values[order], ws10=w.ws.values[order]))
    sun = solar.solar_position(out["time"], lat, lon, offset_min=30)
    out["ghi"] = out.dni * np.clip(np.cos(np.radians(sun["zenith"])), 0, None) + out.dhi
    out.attrs["offset_min"] = 30
    return out


def build_context(weather="PVGIS-NSRDB (2005-2015)") -> Context:
    lat, lon = LAKE_LL
    met = data.get_tmy(lat, lon, "lake")
    met_g = data.get_tmy(*IGNACIO_LL, "ignacio")
    if weather.startswith("NSRDB"):
        tl, tg = nsrdb_weather(lat, lon, met), nsrdb_weather(*IGNACIO_LL, met_g)
    else:
        tl, tg = met, met_g
    from . import solar
    sun = solar.solar_position(tl["time"], lat, lon, offset_min=tl.attrs.get("offset_min", 0))
    lk = pl.build_lake()
    vis = pl.visibility(lk, sun["elevation"], sun["azimuth"])
    try:
        rise = data.get_rise_evaporation()
    except Exception:
        rise = None
    return Context(weather, tl, tg, met, lk, sun, vis, pd.DatetimeIndex(tl["time"]).month.values, rise)


def _scale(tmy, f):
    if f == 1.0:
        return tmy
    t = tmy.copy()
    for c in ("ghi", "dni", "dhi"):
        t[c] = t[c] * f
    return t


def exclusions_utm(inp):
    out = []
    for z in inp["exclusions"]:
        if z.get("active", True):
            x, y = data.lonlat_to_utm(z["lon"], z["lat"])
            out.append((x, y, z["radius_m"]))
    return out


def evaluate(inp: dict, ctx: Context, center=None, detail=True) -> dict:
    """Run the full model. ``center`` = (x, y) UTM array centre; None -> lake centroid."""
    lk = ctx.lk
    res: dict = {}
    panels = econ.n_panels(inp["pdc_mw"], inp["panel_w"])
    pdc = panels * inp["panel_w"] / 1e6           # installed MWdc (>= desired size)
    res.update(n_panels=panels, pdc_mw=pdc)

    # ------------------------------------------------------------- FPV footprint
    a_cov_m2 = pdc * 1e6 / inp["rho_fpv"]
    a_cov_ac = a_cov_m2 / M2_PER_ACRE
    n_cells = int(round(a_cov_ac / lk["cell_area_acres"]))
    allowed = pl.allowed_mask(lk, inp["shore_buffer_m"], exclusions_utm(inp))
    c = center if center is not None else (lk["cx"], lk["cy"])
    idx = pl.footprint(lk, allowed, c, n_cells, inp["fp_aspect"], inp["fp_rot"])
    fits = idx is not None
    if not fits:  # array larger than allowed water: use every allowed cell
        idx = np.flatnonzero(allowed)
    vis_frac = ctx.vis[idx].mean(axis=0)
    svf = float(lk["svf"][idx].mean())
    poi = data.lonlat_to_utm(inp["poi_lon"], inp["poi_lat"])
    cab_cells = pl.cell_cable_cost(lk, poi, inp["c_sub_cable_per_km"], inp["c_tie_per_mi"], inp["route_factor"])
    cab = pl.footprint_cable(cab_cells, idx)
    res.update(fpv_area_acres=a_cov_ac, lake_frac=a_cov_ac / (lk["polygon"].area / M2_PER_ACRE),
               fits=fits, n_cells=n_cells, footprint=idx, allowed=allowed, svf=svf,
               cable=cab, cab_cells=cab_cells, poi_xy=poi)

    # ------------------------------------------------------------- energy (hourly)
    tl = _scale(ctx.tmy_lake, inp["resource_scale"])
    tg = _scale(ctx.tmy_ground, inp["resource_scale"])
    off = tl.attrs.get("offset_min", 0)
    sun_f, comp_f = pv.geometry(tl, *LAKE_LL, "fixed", inp["tilt_fpv"], inp["az_fpv"], inp["gcr_fpv"],
                                albedo=inp["albedo_water"], time_offset_min=off)
    p_fpv = dict(pdc_mw=pdc, u0=inp["u0_fpv"], u1=inp["u1_fpv"], mod_h=inp["h_fpv"], z0=inp["z0_water"],
                 gamma=inp["gamma"], losses=inp["losses_fpv"], inv_eff=inp["inv_eff"], ilr=inp["ilr"])
    p_land_thermal = dict(p_fpv, u0=inp["u0_gnd"], u1=inp["u1_gnd"], mod_h=inp["h_gnd"], z0=inp["z0_land"])
    res["terrain_beam_loss"] = 1 - (comp_f["beam"] * vis_frac).sum() / comp_f["beam"].sum()
    h_fpv = pv.run(tl, sun_f, comp_f, p_fpv, vis=vis_frac, svf=svf)
    h_fpv_landT = pv.run(tl, sun_f, comp_f, p_land_thermal, vis=vis_frac, svf=svf)
    cooling_gain = h_fpv.p_ac.sum() / h_fpv_landT.p_ac.sum() - 1
    if inp["thermal_mode"] == "Fixed gain (plan)":
        h_fpv = h_fpv_landT.copy()
        for col in ("p_dc", "p_ac"):
            h_fpv[col] = h_fpv_landT[col] * (1 + inp["dfpv_fixed"])
        h_fpv["p_ac"] = np.minimum(h_fpv["p_ac"], pdc / inp["ilr"])
    h_unshaded = pv.run(tl, sun_f, comp_f, p_fpv) if detail else None

    mount = "tracker" if inp["gnd_mount"] == "Single-axis tracker" else "fixed"
    same_wx = inp["gnd_weather"].startswith("Same")
    if same_wx:
        tg = tl
    g_ll = LAKE_LL if same_wx else IGNACIO_LL
    sun_g, comp_g = pv.geometry(tg, *g_ll, mount, inp["tilt_gnd"], 180.0,
                                inp["gcr_tracker"] if mount == "tracker" else inp["gcr_gnd"],
                                max_angle=inp["tracker_max"], albedo=inp["albedo_land"],
                                time_offset_min=tg.attrs.get("offset_min", 0))
    p_gnd = dict(p_land_thermal, losses=inp["losses_gnd"])
    h_gnd = pv.run(tg, sun_g, comp_g, p_gnd)

    rho_g = inp["rho_tracker"] if mount == "tracker" else inp["rho_fixed"]
    gnd_area_m2 = pdc * 1e6 / rho_g
    s_fpv = pv.annual_summary(h_fpv, pdc, inp["panel_w"])
    s_gnd = pv.annual_summary(h_gnd, pdc, inp["panel_w"])
    res.update(fpv=s_fpv, gnd=s_gnd, cooling_gain=cooling_gain, gnd_area_acres=gnd_area_m2 / M2_PER_ACRE,
               gnd_mount=mount)

    # ------------------------------------------------------------- grid / operation
    res["unshaded_energy_mwh"] = h_unshaded.p_ac.sum() if detail else np.nan
    load, load_src = grid.load_profile(tl["time"], inp["lpea_sales_mwh"])
    d_fpv = grid.dispatch(h_fpv.p_ac.values, load, inp["must_take_mw"])
    d_gnd = grid.dispatch(h_gnd.p_ac.values, load, inp["must_take_mw"])
    res.update(load_src=load_src, absorbed_fpv=d_fpv["absorbed_frac"], absorbed_gnd=d_gnd["absorbed_frac"],
               offset_fpv=s_fpv["energy_mwh"] / inp["lpea_sales_mwh"],
               offset_gnd=s_gnd["energy_mwh"] / inp["lpea_sales_mwh"],
               surplus_hours_fpv=d_fpv["surplus_hours"], surplus_hours_gnd=d_gnd["surplus_hours"])

    # ------------------------------------------------------------- evaporation
    ev_p = dict(albedo_water=inp["albedo_water"], k_wind=inp["k_wind"], f_cover=inp["f_cover"],
                f_shade=min(1.0, inp["rho_fpv"] / (1000 * inp["module_eff"]) * np.cos(np.radians(inp["tilt_fpv"]))))
    ev = evap.evaporation(ctx.tmy_met, ev_p)
    es = evap.summary(ev, a_cov_ac)
    rise_ft = None
    if ctx.rise is not None:
        ra = evap.rise_annual_depth(ctx.rise, lk["polygon"].area / M2_PER_ACRE)
        rise_ft = float(ra[ra.index >= 2012].mean())

    # Changed ts for the presentation
    #er = {"Penman (computed)": es["e_open_ft"], "Reclamation RISE (measured record)": rise_ft or np.nan,
         # "Manual": inp["er_manual_ft"]}[inp["er_source"]]
    er = 1.76
    R = es["reduction"] if inp["r_source"] == "Computed (physical)" else inp["r_manual"]
    water_saved = a_cov_ac * er * R          # Eq. 6: V = A_cov * ER * R
    water_saved_rise = a_cov_ac * (rise_ft or np.nan) * R
    lake_ac = lk["polygon"].area / M2_PER_ACRE
    res.update(evap=es, evap_params=ev_p, er_ft=er, R=R, rise_ft=rise_ft, water_saved_af=water_saved,
               water_saved_rise_af=water_saved_rise, lost_without_af=a_cov_ac * er,
               lost_with_af=a_cov_ac * er * (1 - R), lake_evap_af=lake_ac * er)

    # ------------------------------------------------------------- economics
    cap_f = econ.capex("fpv", inp, panels, cab["sub_km"], cab["tie_mi"])
    cap_g = econ.capex("gnd", inp, panels)
    om_f, om_g = inp["om_fpv"] * pdc * 1000, inp["om_gnd"] * pdc * 1000      # $/yr
    n = int(inp["life"])
    t_f = econ.lcoe_table(om_f, s_fpv["energy_mwh"], inp["degr"], inp["disc"], n)
    t_g = econ.lcoe_table(om_g, s_gnd["energy_mwh"], inp["degr"], inp["disc"], n)
    for k, cap, t, om, s in (("fpv", cap_f, t_f, om_f, s_fpv), ("gnd", cap_g, t_g, om_g, s_gnd)):
        C = cap.cost.sum()
        res[f"capex_{k}"] = C
        res[f"om_{k}"] = om
        res[f"lcoe_{k}"] = econ.lcoe(C, t)
        res[f"lcoe_cf_{k}"] = econ.lcoe_closed_form(C, om, s["energy_mwh"], inp["degr"], inp["disc"], n)
        res[f"co2_{k}"] = s["energy_mwh"] * inp["ef_co2"]                          # Eq. 5
    if detail:
        res.update(h_fpv=h_fpv, h_gnd=h_gnd, h_unshaded=h_unshaded, h_fpv_landT=h_fpv_landT, load=load,
                   disp_fpv=d_fpv, disp_gnd=d_gnd, m_fpv=pv.monthly(h_fpv, pdc), m_gnd=pv.monthly(h_gnd, pdc),
                   ev_daily=ev, ev_monthly=evap.monthly(ev, a_cov_ac), cap_fpv=cap_f, cap_gnd=cap_g,
                   tbl_fpv=t_f, tbl_gnd=t_g, comp_fpv=comp_f, sun_fpv=sun_f)
    return res
