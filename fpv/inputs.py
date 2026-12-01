"""Inputs and assumptions register.

Every numerical input used by the model lives here with its value, low/high range
(literature bounds), units, source/basis, and status:
  Sourced     - taken from a cited primary/secondary source
  Calculated  - derived by this model or from data it downloads
  Assumed     - engineering judgement; PROVISIONAL flag marks values that still
                need better evidence.
"""
from __future__ import annotations

import copy

import pandas as pd

# fmt: off
REGISTER = [
    # key, group, label, value, low, high, units, source, status, provisional
    # ---------------------------------------------------------------- System
    ("pdc_mw", "System", "Desired array size", 100.0, 50.0, 150.0, "MWdc", "Analysis Plan §1 decision (100 MWdc)", "Assumed", False),
    ("ilr", "System", "DC/AC (inverter loading) ratio", 1.34, 1.15, 1.45, "-", "DOE/NREL Q1 2025 utility benchmark system (ILR 1.34) [13]", "Sourced", False),
    ("panel_w", "System", "Panel (module) rating", 600.0, 400.0, 700.0, "W", "DOE/NREL Q1 2025 benchmark module 600 W [13]", "Sourced", False),
    ("module_eff", "System", "Module STC efficiency", 0.219, 0.21, 0.235, "-", "DOE/NREL Q1 2025 benchmark module 21.9% [13]", "Sourced", False),
    ("gamma", "System", "Pmax temperature coefficient", -0.003, -0.0035, -0.0026, "1/°C", "TOPCon -0.29 to -0.26 %/°C (Jinko Tiger Neo datasheets); PERC ~-0.35", "Sourced", False),
    ("losses_fpv", "System", "FPV system losses (soiling, wiring, mismatch, LID, availability)", 0.14, 0.10, 0.18, "-", "PVWatts v8 default [11]", "Assumed", False),
    ("losses_gnd", "System", "Ground system losses", 0.14, 0.10, 0.18, "-", "PVWatts v8 default [11]", "Assumed", False),
    ("inv_eff", "System", "Inverter efficiency", 0.96, 0.95, 0.985, "-", "PVWatts v8 default [11]", "Assumed", False),
    ("degr", "System", "Module degradation rate", 0.005, 0.003, 0.008, "1/yr", "Jordan & Kurtz 2013 [15]; team documentation and Revised Analysis Plan (0.5 %/yr)", "Sourced", False),
    # ---------------------------------------------------------------- FPV array
    ("tilt_fpv", "FPV array", "FPV tilt", 12.0, 5.0, 20.0, "deg", "Analysis Plan task table (12° fixed FPV)", "Assumed", False),
    ("az_fpv", "FPV array", "FPV azimuth", 180.0, 150.0, 210.0, "deg from N", "Due south", "Assumed", False),
    ("gcr_fpv", "FPV array", "FPV in-block ground-coverage ratio (row shading)", 0.65, 0.5, 0.8, "-", "Typical low-tilt float rows", "Assumed", True),
    ("rho_fpv", "FPV array", "FPV power density (per water area covered)", 60.0, 47.0, 100.0, "Wdc/m²", "Analysis Plan 60 (47-70); Spencer et al. 2019 median of 51 FPV plants = 100 W/m² [21]", "Assumed", False),
    ("u0_fpv", "FPV array", "FPV heat-loss coeff. U0 (Faiman)", 33.9, 25.0, 46.0, "W/m²K", "Faiman land U0 x Dörenkämper 2021 closed-float/land ratio 25.2/18.6 [22]; low = no cooling, high ~ open structure", "Sourced", True),
    ("u1_fpv", "FPV array", "FPV heat-loss coeff. U1 (Faiman)", 5.75, 3.7, 10.1, "W/m²K/(m/s)", "Faiman land U1 x Dörenkämper 2021 closed-float/land ratio 3.7/4.4 [22]", "Sourced", True),
    ("h_fpv", "FPV array", "FPV module height above water", 0.5, 0.3, 1.0, "m", "Typical float systems", "Assumed", False),
    ("z0_water", "FPV array", "Water surface roughness length", 0.0002, 0.0001, 0.001, "m", "Standard open-water value (WMO)", "Sourced", False),
    ("albedo_water", "FPV array", "Water albedo", 0.06, 0.05, 0.10, "-", "Duffie & Beckman [19]", "Sourced", False),
    ("thermal_mode", "FPV array", "FPV cooling treatment", "Thermal model (computed)", None, None, "-", "Model option", "Assumed", False),
    ("dfpv_fixed", "FPV array", "Fixed FPV cooling gain (plan mode)", 0.03, 0.0, 0.07, "-", "NREL FPV benchmark [12]; [9]", "Sourced", False),
    # ---------------------------------------------------------------- Ground array
    ("gnd_weather", "Ground array", "Ground-array weather", "Ignacio site (own TMY)", None, None, "-", "Model option: 'Same as lake' isolates technology from site resource", "Assumed", False),
    ("gnd_mount", "Ground array", "Ground mounting", "Single-axis tracker", None, None, "-", "Model option", "Assumed", False),
    ("tilt_gnd", "Ground array", "Ground fixed tilt", 25.0, 12.0, 37.0, "deg", "Utility fixed-tilt practice", "Assumed", False),
    ("gcr_gnd", "Ground array", "Ground fixed-tilt GCR", 0.45, 0.35, 0.6, "-", "Utility fixed-tilt practice", "Assumed", False),
    ("gcr_tracker", "Ground array", "Tracker GCR", 0.35, 0.3, 0.45, "-", "Utility tracker practice", "Assumed", False),
    ("tracker_max", "Ground array", "Tracker rotation limit", 60.0, 45.0, 60.0, "deg", "Typical tracker spec", "Assumed", False),
    ("u0_gnd", "Ground array", "Land heat-loss coeff. U0 (Faiman)", 25.0, 20.0, 30.0, "W/m²K", "Faiman 2008 (open rack)", "Sourced", False),
    ("u1_gnd", "Ground array", "Land heat-loss coeff. U1 (Faiman)", 6.84, 4.0, 8.0, "W/m²K/(m/s)", "Faiman 2008 (open rack)", "Sourced", False),
    ("h_gnd", "Ground array", "Ground module height", 1.5, 1.0, 2.5, "m", "Typical rack/tracker hub height", "Assumed", False),
    ("z0_land", "Ground array", "Land roughness length (rangeland)", 0.03, 0.01, 0.1, "m", "WMO short-grass class", "Sourced", False),
    ("albedo_land", "Ground array", "Ground albedo", 0.20, 0.15, 0.30, "-", "Duffie & Beckman [19]", "Sourced", False),
    ("rho_fixed", "Ground array", "Fixed-tilt site power density", 88.0, 43.0, 100.0, "Wdc/m² site", "Bolinger & Bolinger 2022: 2.8 ac/MWdc (2019 median) [23]; low = Ong et al. 2013 total area", "Sourced", False),
    ("rho_tracker", "Ground array", "Tracker site power density", 59.0, 40.0, 65.0, "Wdc/m² site", "Bolinger & Bolinger 2022: 4.2 ac/MWdc [23]; DOE Q1 2025 benchmark 155 ha/100 MWdc = 64.5", "Sourced", False),
    # ---------------------------------------------------------------- Placement
    ("shore_buffer_m", "Placement", "Shoreline setback", 75.0, 25.0, 200.0, "m", "Anchoring / drawdown / boat lane allowance", "Assumed", True),
    ("poi_lat", "Placement", "LPEA point of interconnection latitude", 37.2434, None, None, "deg", "Nearest 115 kV substation (OpenStreetMap; name inferred, likely Bodo)", "Assumed", True),
    ("poi_lon", "Placement", "LPEA point of interconnection longitude", -107.8991, None, None, "deg", "Nearest 115 kV substation (OpenStreetMap)", "Assumed", True),
    ("route_factor", "Placement", "Overland route / straight-line ratio", 1.3, 1.1, 1.6, "-", "Engineering judgement", "Assumed", False),
    ("fp_aspect", "Placement", "Array footprint aspect ratio (E-W : N-S)", 1.5, 0.5, 3.0, "-", "Layout choice", "Assumed", False),
    ("fp_rot", "Placement", "Array footprint rotation", 0.0, -90.0, 90.0, "deg", "Layout choice", "Assumed", False),
    ("move_cost", "Placement", "Cost per seasonal relocation", 0.40, 0.1, 1.5, "$M/move", "Engineering judgement (tug, re-anchoring, crew)", "Assumed", True),
    ("move_downtime", "Placement", "Downtime per relocation", 5.0, 2.0, 15.0, "days", "Engineering judgement", "Assumed", True),
    # ---------------------------------------------------------------- Evaporation
    ("er_source", "Evaporation", "Open-water evaporation rate source", "Penman (computed)", None, None, "-", "Model option", "Calculated", False),
    ("er_manual_ft", "Evaporation", "Manual evaporation rate", 3.0, 1.2, 4.5, "ft/yr", "ALP SEIS allowance [17]", "Sourced", True),
    ("r_source", "Evaporation", "Evaporation reduction source", "Computed (physical)", None, None, "-", "Model option", "Calculated", False),
    ("r_manual", "Evaporation", "Manual evaporation reduction R", 0.50, 0.40, 0.70, "-", "Berlioux et al. 2025 [18]", "Sourced", False),
    ("f_cover", "Evaporation", "Water surface physically covered by floats (within footprint)", 0.4, 0.25, 0.8, "-", "No primary value found; set so computed R falls in measured 50-60 % (dos Santos 2022 [24]; Berlioux 2025 [18])", "Assumed", True),
    ("k_wind", "Evaporation", "Wind-speed ratio under array", 0.5, 0.3, 0.8, "-", "No primary value found; engineering judgement (calibrated with f_cover)", "Assumed", True),
    ("c_tie_per_mi", "Placement", "Overhead tie line (115 kV)", 1.8, 1.5, 2.2, "$M/mi", "MISO MTEP24 cost guide Table 4.1-1, 115 kV single circuit [26]; Plan assumed 1.5", "Sourced", True),
    # ---------------------------------------------------------------- Costs
    ("c_gnd_per_panel", "Costs", "Ground array installed cost per panel", 672.0, 630.0, 750.0, "$/panel", "DOE/NREL Q1 2025 utility benchmark $1.12/Wdc x 600 W panel, incl. racking, site prep, labour, interconnection; land leased within O&M (NREL method) [13]; fixed tilt ~ $630", "Sourced", False),
    ("c_fpv_per_panel", "Costs", "Floating array installed cost per panel (excl. export cable)", 702.0, 672.0, 1008.0, "$/panel", "Bottom-up from NREL FPV benchmark line items scaled to 2024$ [12],[25]; high = plan's 50 % premium. Likely optimistic: excludes Durango snow/ice loads and federal-reservoir permitting", "Calculated", True),
    ("c_sub_cable_per_km", "Costs", "FPV export cable rate (length set by array position)", 1.0, 0.4, 2.0, "$M/km", "No primary source found; FPV inter-array cable ~EUR 0.36M/km (MDPI JMSE 2025 review)", "Assumed", True),
    ("om_fpv", "Costs", "FPV fixed O&M", 18.0, 15.5, 25.0, "$/kWdc-yr", "Analysis Plan; NREL FPV benchmark FPV 15.5 vs GM 18 [12]", "Sourced", False),
    ("om_gnd", "Costs", "Ground fixed O&M", 20.0, 16.0, 23.0, "$/kWdc-yr", "DOE/NREL Q1 2025 benchmark $20/kWdc-yr [13]", "Sourced", False),
    # ---------------------------------------------------------------- Finance & grid
    ("disc", "Finance & grid", "Real discount rate", 0.05, 0.03, 0.07, "1/yr", "Analysis Plan", "Assumed", False),
    ("life", "Finance & grid", "Analysis period", 25.0, 20.0, 30.0, "yr", "Module warranty; Analysis Plan", "Assumed", False),
    ("avoided_cost", "Finance & grid", "LPEA estimated purchase cost (fixed)", 57.0, 40.0, 71.0, "$/MWh", "LPEA 2023 purchased power ~$71/MWh (Annual Report/EIA-861) less ~20 % Mercuria reduction (Colorado Sun 2026)", "Calculated", True),
    ("ef_co2", "Finance & grid", "Grid CO2 emission factor", 0.47, 0.35, 0.74, "t CO2/MWh", "EPA eGRID2023 rev2 RMPA 1,036.6 lb/MWh [16]; high = non-baseload rate", "Sourced", False),
    ("lpea_sales_mwh", "Finance & grid", "LPEA annual sales", 847336.0, None, None, "MWh/yr", "LPEA 2025 [1]", "Sourced", False),
    ("must_take_mw", "Finance & grid", "Other must-take generation during PV hours", 0.0, 0.0, 30.0, "MW", "Assumed (existing contracts)", "Assumed", True),
    ("resource_scale", "Finance & grid", "Solar resource scale factor (V2 low case)", 1.0, 0.946, 1.0, "-", "CoAgMET/TMY ratio (V2)", "Calculated", False),
]
# fmt: on

EXCLUSIONS = [  # recreation keep-out circles (lat, lon, radius m)
    dict(name="Boat ramp, swim beach & parking", lat=37.2296, lon=-107.9052, radius_m=500.0, active=True),
    dict(name="Entrance cove (north)", lat=37.2380, lon=-107.9030, radius_m=250.0, active=False),
]

COLUMNS = ["key", "group", "label", "value", "low", "high", "units", "source", "status", "provisional"]


def register_df() -> pd.DataFrame:
    return pd.DataFrame(REGISTER, columns=COLUMNS)


def defaults() -> dict:
    d = {r[0]: r[3] for r in REGISTER}
    d["exclusions"] = copy.deepcopy(EXCLUSIONS)
    return d


# Inputs shown in the dashboard sidebar; every other input stays at its register value
# (all are listed with sources in the "Inputs & sources" tab).
SIDEBAR = {
    "Array design": ["pdc_mw", "panel_w", "tilt_fpv", "gnd_mount", "tilt_gnd"],
    "Costs": ["c_gnd_per_panel", "c_fpv_per_panel", "c_sub_cable_per_km", "om_gnd", "om_fpv"],
    "Finance & emissions": ["disc", "life", "ef_co2"],
}

avoided_cost = 70
