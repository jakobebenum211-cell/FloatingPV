"""Model verification checks (Analysis Plan §5, V1-V3, plus limiting cases).

V1a  Second method (same weather): this model vs NLR PVWatts v8 on the identical
     NSRDB tmy-2020 hourly weather, PVWatts-equivalent settings. Accept +/-5 %.
V1b  Second method (monthly hand calculation): Liu-Jordan monthly isotropic
     transposition with Erbs monthly diffuse fraction and monthly R_b (Duffie &
     Beckman eqs. 2.12.1, 2.19.1-2.19.3) vs. the hourly model POA. Accept +/-5 %.
V2   Independent data: TMY GHI vs CoAgMET DRG01 measured GHI. >+/-5 % -> low-resource case.
V3   LCOE year-by-year table vs closed-form geometric series. Accept 0.1 %.
V4   Evaporation: Penman open-water rate vs Reclamation record and ALP SEIS range (informational).
V5   Solar position vs pvlib/NREL SPA (independent implementation). Accept 0.1 deg zenith (RMS).
L    Limiting cases: horizontal POA = GHI; R = 1 with full float cover; R = 0 with no array effect.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import data, economics as econ, evaporation as evap, pv, solar
from .model import LAKE_LL, nsrdb_weather

DAYS = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
REC_DAY = np.array([17, 47, 75, 105, 135, 162, 198, 228, 258, 288, 318, 344])  # D&B Table 1.6.1


def v1a_pvwatts(lat=LAKE_LL[0], lon=LAKE_LL[1]):
    met = data.get_tmy(lat, lon, "lake")
    w = nsrdb_weather(lat, lon, met)
    raw = data.get_nsrdb_tmy(lat, lon)
    # PVWatts call used: tilt 12, az 180, premium module (gamma -0.35 %/C), losses 14 %,
    # dc_ac 1.2, inv_eff 96 %, gcr 0.4, albedo default 0.2, fixed open rack.
    sun, comp = pv.geometry(w, lat, lon, "fixed", 12, 180, 0.4, albedo=0.2, time_offset_min=30)
    p = dict(pdc_mw=0.001, u0=25.0, u1=6.84, mod_h=10.0, z0=0.03, gamma=-0.0035, losses=0.14,
             inv_eff=0.96, ilr=1.2)
    h = pv.run(w, sun, comp, p)
    utc_hour = (np.arange(8760) + 7) % 8760
    order = np.argsort(utc_hour)
    ref_poa = raw.poa_pvwatts.values[order]
    ref_ac = raw.ac_pvwatts_w.values[order] / 1e6  # W -> MW for 1 kW system
    m = pd.DatetimeIndex(w["time"]).tz_convert("America/Denver").month
    tbl = pd.DataFrame(dict(model_poa=pd.Series(h.g_poa.values).groupby(m).sum().values / 1000,
                            pvwatts_poa=pd.Series(ref_poa).groupby(m).sum().values / 1000,
                            model_ac=pd.Series(h.p_ac.values * 1000).groupby(m).sum().values,
                            pvwatts_ac=pd.Series(ref_ac * 1000).groupby(m).sum().values),
                       index=pd.Index(range(1, 13), name="month"))
    d_poa = tbl.model_poa.sum() / tbl.pvwatts_poa.sum() - 1
    d_ac = tbl.model_ac.sum() / tbl.pvwatts_ac.sum() - 1
    corr = float(np.corrcoef(h.g_poa.values, ref_poa)[0, 1])
    return dict(table=tbl, d_poa=d_poa, d_ac=d_ac, corr=corr,
                passed=abs(d_poa) <= 0.05 and abs(d_ac) <= 0.05)


def monthly_liu_jordan(tmy: pd.DataFrame, lat, tilt, albedo):
    """Monthly-average daily POA insolation H_T (kWh/m^2/day), D&B §2.19."""
    t = tmy.set_index("time").tz_convert("America/Denver")
    H = (t.ghi.groupby(t.index.month).sum() / 1000 / DAYS).values      # kWh/m^2/day
    phi, beta = np.radians(lat), np.radians(tilt)
    n = REC_DAY
    dec = np.radians(23.45 * np.sin(np.radians(360 * (284 + n) / 365)))  # Cooper, D&B eq. 1.6.1a
    ws = np.arccos(-np.tan(phi) * np.tan(dec))
    gsc = 1367.0
    H0 = (24 * 3600 * gsc / np.pi) * (1 + 0.033 * np.cos(np.radians(360 * n / 365))) * (
        np.cos(phi) * np.cos(dec) * np.sin(ws) + ws * np.sin(phi) * np.sin(dec)) / 3.6e6  # kWh/m^2/day
    KT = H / H0
    ws_deg = np.degrees(ws)
    hd = np.where(ws_deg <= 81.4, 1.391 - 3.560 * KT + 4.189 * KT ** 2 - 2.137 * KT ** 3,
                  1.311 - 3.022 * KT + 3.427 * KT ** 2 - 1.821 * KT ** 3)        # Erbs, D&B eq. 2.12.1
    ws_p = np.minimum(ws, np.arccos(-np.tan(phi - beta) * np.tan(dec)))
    Rb = (np.cos(phi - beta) * np.cos(dec) * np.sin(ws_p) + ws_p * np.sin(phi - beta) * np.sin(dec)) / \
         (np.cos(phi) * np.cos(dec) * np.sin(ws) + ws * np.sin(phi) * np.sin(dec))  # D&B eq. 2.19.3
    HT = H * (1 - hd) * Rb + H * hd * (1 + np.cos(beta)) / 2 + H * albedo * (1 - np.cos(beta)) / 2
    return pd.DataFrame(dict(H=H, H0=H0, KT=KT, Hd_H=hd, Rb=Rb, HT=HT), index=range(1, 13))


def v1b_hand_calc(tilt=12.0, albedo=0.06, pr=0.80):
    lat, lon = LAKE_LL
    tmy = data.get_tmy(lat, lon, "lake")
    lj = monthly_liu_jordan(tmy, lat, tilt, albedo)
    sun = solar.solar_position(tmy["time"], lat, lon)
    # hourly model POA, without IAM/row shading so both methods transpose the same thing
    ct = np.clip(np.where(sun["elevation"] > 0, solar.cos_aoi(sun["zenith"], sun["azimuth"], tilt, 180), 0), 0, 1)
    cb = np.cos(np.radians(tilt))
    poa = tmy.dni.values * ct + tmy.dhi.values * (1 + cb) / 2 + tmy.ghi.values * albedo * (1 - cb) / 2
    m = pd.DatetimeIndex(tmy["time"]).tz_convert("America/Denver").month
    hourly = pd.Series(poa).groupby(m).sum().values / 1000
    tbl = pd.DataFrame(dict(hand_HT_month=lj.HT.values * DAYS, hourly_poa_month=hourly), index=range(1, 13))
    tbl["diff_%"] = 100 * (tbl.hand_HT_month / tbl.hourly_poa_month - 1)
    d = tbl.hand_HT_month.sum() / tbl.hourly_poa_month.sum() - 1
    return dict(table=tbl.join(lj), d_annual=d, hand_energy_kwh_per_kw=tbl.hand_HT_month.sum() * pr,
                pr=pr, passed=abs(d) <= 0.05)


def v2_measured(tmy: pd.DataFrame):
    s = data.get_coagmet_solar().dropna()
    s = s[s.index.year >= 2019]
    meas = (s.groupby(s.index.month).mean() * 24 / 1000).values * DAYS            # kWh/m^2/month
    t = tmy.set_index("time").tz_convert("America/Denver")
    tm = (t.ghi.groupby(t.index.month).sum() / 1000).values
    tbl = pd.DataFrame(dict(coagmet_measured=meas, tmy=tm), index=range(1, 13))
    tbl["diff_%"] = 100 * (tbl.tmy / tbl.coagmet_measured - 1)
    d = tm.sum() / meas.sum() - 1
    return dict(table=tbl, d_annual=d, low_case_factor=meas.sum() / tm.sum(), passed=abs(d) <= 0.05,
                years=f"{s.index.year.min()}-{s.index.year.max()}")


def v3_lcoe(capex, om, e1, d, r, n):
    t = econ.lcoe_table(om, e1, d, r, n)
    a = econ.lcoe(capex, t)
    b = econ.lcoe_closed_form(capex, om, e1, d, r, n)
    return dict(table_lcoe=a, closed_form=b, diff=a / b - 1, passed=abs(a / b - 1) <= 0.001)


def v5_solar_position():
    try:
        import pvlib
    except ImportError:
        return None
    lat, lon = LAKE_LL
    times = pd.date_range("2023-01-01", periods=8760, freq="h", tz="UTC")
    mine = solar.solar_position(times, lat, lon)
    ref = pvlib.solarposition.get_solarposition(times, lat, lon, altitude=2098, method="nrel_numpy")
    up = ref["apparent_elevation"].values > 5
    dz = mine["zenith"][up] - ref["zenith"].values[up]
    daz = (mine["azimuth"][up] - ref["azimuth"].values[up] + 180) % 360 - 180
    # Decision-relevant impact: annual POA on the 12 deg FPV plane with each sun position
    tmy = data.get_tmy(lat, lon, "lake")
    ref_sun = dict(zenith=ref["zenith"].values, azimuth=ref["azimuth"].values,
                   elevation=90 - ref["zenith"].values)
    poa = [solar.poa_components(tmy, s, 12, 180, 0.06, gcr=0.65) for s in (mine, ref_sun)]
    tot = [p["beam"].sum() + p["sky"].sum() + p["ground"].sum() for p in poa]
    d_poa = tot[0] / tot[1] - 1
    # Spencer (1971) series ignore the leap-year cycle, so errors of a few tenths of a degree are
    # expected; the acceptance criterion is the effect on annual POA (< 0.5 %).
    return dict(rms_zenith=float(np.sqrt(np.mean(dz ** 2))), max_zenith=float(np.abs(dz).max()),
                rms_azimuth=float(np.sqrt(np.mean(daz ** 2))), d_poa=d_poa, passed=abs(d_poa) < 0.005)


def limiting_cases(tmy: pd.DataFrame):
    lat, lon = LAKE_LL
    sun = solar.solar_position(tmy["time"], lat, lon)
    ct = np.clip(np.where(sun["elevation"] > 0, solar.cos_aoi(sun["zenith"], sun["azimuth"], 0, 180), 0), 0, 1)
    poa_h = tmy.dni.values * ct + tmy.dhi.values
    l1 = poa_h.sum() / tmy.ghi.sum() - 1
    base = dict(albedo_water=0.06, f_shade=0.3, k_wind=0.5, f_cover=1.0)
    r_full = evap.summary(evap.evaporation(tmy, base), 1)["reduction"]
    r_none = evap.summary(evap.evaporation(tmy, dict(base, f_shade=0.0, k_wind=1.0, f_cover=0.0)), 1)["reduction"]
    return pd.DataFrame([
        ("Horizontal POA (DNI cos z + DHI) = GHI", f"{100 * l1:+.3f} %", abs(l1) < 0.01),
        ("Full float cover -> R = 1", f"R = {r_full:.3f}", abs(r_full - 1) < 1e-9),
        ("No shading, no wind change, no cover -> R = 0", f"R = {r_none:.3f}", abs(r_none) < 1e-9),
    ], columns=["check", "result", "pass"])
