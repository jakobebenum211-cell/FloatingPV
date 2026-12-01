"""Lake Nighthorse Floating PV feasibility dashboard.

Run:  ./floatingSolar-env/bin/streamlit run app.py
"""
from __future__ import annotations


import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from fpv import data, inputs, model, solar, terrain
from fpv import economics as econ
from fpv import placement as pl
from fpv import verification as ver

st.set_page_config(page_title="Lake Nighthorse FPV", layout="wide", page_icon="☀️")

# ----------------------------------------------------------------------------- style constants
C_FPV, C_GND, C_REF, C_LOAD = "#2a78d6", "#eb6834", "#1baf7a", "#6b6a66"
SEQ_LOSS = [[0, "#fdf1e6"], [0.25, "#f9c9a3"], [0.5, "#f1945f"], [0.75, "#d95926"], [1, "#8a3210"]]
SEQ_BLUE = [[0, "#cde2fb"], [0.33, "#6da7ec"], [0.66, "#256abf"], [1, "#0d366b"]]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
WEATHER = ["PVGIS-NSRDB (2005-2015)", "NSRDB tmy-2020"]
CHOICES = {"gnd_mount": ["Single-axis tracker", "Fixed tilt"]}
SHORT_LABEL = {  # shorter sidebar labels than the register's
    "pdc_mw": "Desired array size [MWdc]",
    "c_gnd_per_panel": "Ground installed cost [$/panel]",
    "c_fpv_per_panel": "Floating installed cost [$/panel]",
    "c_sub_cable_per_km": "FPV export cable [$M/km]",
    "tilt_gnd": "Ground fixed tilt [deg]",
}


def fig_layout(fig, h=380, **kw):
    kw.setdefault("hovermode", "x unified")
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=1.08), **kw)
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="rgba(128,128,128,0.18)")
    return fig


# ----------------------------------------------------------------------------- cached resources
@st.cache_resource(show_spinner="Loading weather, lake, DEM and terrain horizons (first run downloads data)...")
def get_ctx(weather: str):
    return model.build_context(weather)


@st.cache_resource(show_spinner=False)
def get_hillshade():
    xs, ys, hs, z = terrain.hillshade("near", step=5)
    return xs, ys, hs, z


@st.cache_data(show_spinner="Running verification checks...")
def run_verification():
    tmy = data.get_tmy(*model.LAKE_LL, "lake")
    return dict(v1a=ver.v1a_pvwatts(), v1b=ver.v1b_hand_calc(), v2=ver.v2_measured(tmy),
                v5=ver.v5_solar_position(), lim=ver.limiting_cases(tmy))


# ----------------------------------------------------------------------------- sidebar inputs
reg = inputs.register_df()
reg_by_key = reg.set_index("key")
if "inp" not in st.session_state:
    st.session_state.inp = inputs.defaults()
inp = st.session_state.inp

# Always use the latest avoided cost from inputs.py
# inp["avoided_cost"] = inputs.defaults()["avoided_cost"]

weather = WEATHER[0]  # PVGIS-NSRDB: closest to measured CoAgMET data (V2) and supplies evaporation met data
ctx = get_ctx(weather)
lk = ctx.lk

st.sidebar.title("Inputs")
if st.sidebar.button("Reset all inputs to defaults"):
    st.session_state.inp = inputs.defaults()
    for k in list(st.session_state.keys()):
        if k.startswith("w_"):
            del st.session_state[k]
    st.rerun()

for gi, (group, keys) in enumerate(inputs.SIDEBAR.items()):
    if gi:
        st.sidebar.divider()
    st.sidebar.subheader(group)
    with st.sidebar:
        for key in keys:
            if key == "tilt_gnd" and inp["gnd_mount"] != "Fixed tilt":
                continue
            r = reg_by_key.loc[key]
            lbl = SHORT_LABEL.get(key, f"{r['label']} [{r['units']}]") + (" ⚠" if r["provisional"] else "")
            hlp = f"{r['label']}. Source: {r['source']} · Status: {r['status']}" + \
                  (f" · Range {r['low']:g}–{r['high']:g}" if pd.notna(r["low"]) else "") + \
                  (" · PROVISIONAL" if r["provisional"] else "")
            if key in CHOICES:
                inp[key] = st.radio(lbl, CHOICES[key], index=CHOICES[key].index(inp[key]),
                                    key=f"w_{key}", help=hlp, horizontal=True)
            else:
                v = float(inp[key])
                lo, hi = r["low"], r["high"]
                span = (hi - lo) if pd.notna(lo) and pd.notna(hi) and hi != lo else abs(v) or 1.0
                step = float(10 ** np.floor(np.log10(span / 20))) if span > 0 else 0.01
                fmt = "%.0f" if step >= 1 else f"%.{int(min(5, max(0, -np.floor(np.log10(step)))))}f"
                inp[key] = st.number_input(lbl, value=v, step=step, format=fmt, key=f"w_{key}", help=hlp)

st.sidebar.caption(f"⚠ = provisional value. Hover the ? for source and range. LPEA's estimated purchase cost is "
                   f"fixed at ${inp['avoided_cost']:.0f}/MWh; all other inputs are fixed at sourced values listed in "
                   f"the Model documentation tab.")

# ----------------------------------------------------------------------------- placement state
lake_x0, lake_y0 = lk["cx"], lk["cy"]
xmin, ymin, xmax, ymax = lk["polygon"].bounds
if "cx_km" not in st.session_state:
    st.session_state.cx_km, st.session_state.cy_km = 0.0, 0.3
center = (lake_x0 + st.session_state.cx_km * 1000, lake_y0 + st.session_state.cy_km * 1000)

R = model.evaluate(inp, ctx, center)
f, g = R["fpv"], R["gnd"]
gnd_name = "single-axis tracking" if R["gnd_mount"] == "tracker" else "fixed tilt"

st.title("Lake Nighthorse Floating PV: Feasibility Model")
st.caption(f"{inp['pdc_mw']:.0f} MWdc floating PV on Lake Nighthorse vs. an equal-capacity ground-mounted array "
           f"({gnd_name}) near Ignacio, with LPEA purchased power as the baseline · "
           f"{int(inp['life'])}-yr real-$ analysis")

tabs = st.tabs(["Summary", "Placement & shading", "Energy & cost", "Evaporation", "Model documentation"])

# ============================================================================= SUMMARY
with tabs[0]:
    c = st.columns(5)
    c[0].metric("FPV energy (GWh/yr)", f"{f['energy_mwh'] / 1000:,.1f}",
                f"{(f['energy_mwh'] / g['energy_mwh'] - 1) * 100:+.1f}% vs ground")
    c[1].metric("FPV LCOE ($/MWh)", f"{R['lcoe_fpv']:.1f}", f"{R['lcoe_fpv'] - R['lcoe_gnd']:+.1f} vs ground",
                delta_color="inverse")
    c[2].metric("Water saved (acre-ft/yr)", f"{R['water_saved_af']:,.0f}", f"{R['R']:.0%} less under array",
                delta_color="off")
    c[3].metric("Lake covered (acres)", f"{R['fpv_area_acres']:,.0f}", f"{R['lake_frac']:.0%} of lake",
                delta_color="off")
    c[4].metric("CO₂ avoided by FPV (kt/yr)", f"{R['co2_fpv'] / 1000:,.1f}", f"{R['offset_fpv']:.1%} of LPEA sales",
                delta_color="off")

    rows = [
        ("Annual energy, year 1", "MWh/yr", f["energy_mwh"], g["energy_mwh"]),
        ("Energy per panel", "kWh/panel/yr", f["kwh_per_panel"], g["kwh_per_panel"]),
        ("Capacity factor", "%", 100 * f["cf_dc"], 100 * g["cf_dc"]),
        ("Panel operating temperature (sunlight-weighted)", "°C", f["t_cell_weighted"], g["t_cell_weighted"]),
        ("Site area (water / land)", "acres", R["fpv_area_acres"], R["gnd_area_acres"]),
        ("Share of LPEA sales offset (Eq. 2)", "%", 100 * R["offset_fpv"], 100 * R["offset_gnd"]),
        ("Installed cost", "$M", R["capex_fpv"] / 1e6, R["capex_gnd"] / 1e6),
        ("Annual O&M", "$M/yr", R["om_fpv"] / 1e6, R["om_gnd"] / 1e6),
        ("LCOE (Eq. 4)", "$/MWh", R["lcoe_fpv"], R["lcoe_gnd"]),
        ("CO₂ avoided (Eq. 5)", "t/yr", R["co2_fpv"], R["co2_gnd"]),
        ("Water saved (Eq. 6)", "acre-ft/yr", R["water_saved_af"], 0.0),
    ]
    tbl = pd.DataFrame([(f"{m} ({u})", fv, gv) for m, u, fv, gv in rows],
                       columns=["Metric", "Floating PV", "Ground PV"])
    tbl["Difference"] = tbl["Floating PV"] - tbl["Ground PV"]
    left, right = st.columns([3.2, 2])
    with left:
        st.subheader("Floating vs. ground-mounted (same MWdc)")
        st.caption(f"Both arrays: {R['n_panels']:,} panels × {inp['panel_w']:.0f} W = {R['pdc_mw']:.2f} MWdc "
                   f"(the panel count needed to reach the desired {inp['pdc_mw']:g} MWdc).")
        st.dataframe(tbl.style.format({"Floating PV": "{:,.1f}", "Ground PV": "{:,.1f}", "Difference": "{:+,.1f}"}),
                     hide_index=True, width="stretch", height=35 * (len(tbl) + 1) + 3)
    with right:
        st.subheader("Reading the result")
        best = "Floating" if R["lcoe_fpv"] < R["lcoe_gnd"] else "Ground-mounted"
        beats = [n for n, k in (("floating PV", "lcoe_fpv"), ("ground PV", "lcoe_gnd")) if R[k] < inp["avoided_cost"]]
        pv_e = R["tbl_fpv"].pv_energy.sum()
        pv_w = R["water_saved_af"] * R["tbl_fpv"].disc.sum()
        be = max(0.0, (R["lcoe_fpv"] - R["lcoe_gnd"]) * pv_e / pv_w) if pv_w > 0 else np.nan
        st.markdown(f"""
- **{best} PV has the lower LCOE** (${min(R['lcoe_fpv'], R['lcoe_gnd']):.1f}/MWh).
- **Against buying power** at ${inp['avoided_cost']:.0f}/MWh ⚠: {' and '.join(beats) if beats else 'neither array'}
  {'is' if len(beats) == 1 else 'are'} cheaper.
- **Water cooling** makes the floating panels {g['t_cell_weighted'] - f['t_cell_weighted']:.1f} °C cooler than the
  ground panels, worth **{R['cooling_gain']:+.1%}** energy (plan assumed 3%).
- **Water value needed to close the cost gap:** about **${be:,.0f} per acre-ft** saved.
""")
        if not R["fits"]:
            st.error("The array does not fit in the allowed water area (setbacks + exclusions). "
                     "All allowed cells are used; reduce the array size.")
    st.subheader("System diagram and boundary")
    st.graphviz_chart("""
digraph G { rankdir=LR; node[shape=box, style="rounded,filled", fillcolor="#f4f4f2", fontname=Helvetica, fontsize=10];
 edge[fontname=Helvetica, fontsize=9];
 subgraph cluster_in {label="Resources (enter boundary)"; style=dashed; color="#888888";
   sun[label="Solar resource\\n(TMY GHI/DNI/DHI)"]; met[label="Air temp, wind, RH,\\nlong-wave"]; dem[label="LiDAR DEM\\n(terrain horizon)"]; }
 subgraph cluster_sys {label="SYSTEM BOUNDARY"; style=bold; color="#2a78d6";
   fpv[label="PV modules on floats\\n(Faiman thermal, water cooled)"]; moor[label="Floats, mooring\\n& anchors"];
   inv[label="Inverters\\n(η, DC/AC clipping)"]; cab[label="Submarine / MV\\nexport cable"]; ss[label="Shore substation"];
   tie[label="Overhead tie line"]; om[label="O&M"]; water[label="Lake surface\\n(evaporation)"]; }
 poi[label="LPEA POI\\n(AC energy delivered)", fillcolor="#e7f0fb"]; load[label="LPEA load\\n(hourly)"];
 mkt[label="Purchased power\\n(baseline)"]; out2[label="Water saved\\n(acre-ft/yr)", fillcolor="#e6f6ef"];
 out3[label="CO₂ avoided"];
 sun->fpv; met->fpv; dem->fpv[label="shading"]; met->water; fpv->water[label="shade, wind\\nshelter, cover", style=dashed];
 moor->fpv[style=dotted, arrowhead=none]; fpv->inv[label="DC"]; inv->cab[label="AC"]; cab->ss->tie->poi; om->fpv[style=dotted];
 poi->load; mkt->load[label="remaining load"]; water->out2; poi->out3[style=dashed]; }
""")

# ============================================================================= PLACEMENT
with tabs[1]:
    comp = R["comp_fpv"]
    cell_poa, ref_poa = pl.cell_monthly_poa(lk, ctx.vis, comp, ctx.months)
    ann_loss = 1 - cell_poa.sum(1) / ref_poa.sum()
    mon_loss = 1 - cell_poa / ref_poa[None, :]
    cell = lk["cell_m"]
    gx0, gy0 = xmin - cell, ymin - cell
    nx, ny = int((xmax - gx0) / cell) + 2, int((ymax - gy0) / cell) + 2
    ix = ((lk["x"] - gx0) / cell).astype(int)
    iy = ((lk["y"] - gy0) / cell).astype(int)
    gxs = (gx0 + (np.arange(nx) + 0.5) * cell - lake_x0) / 1000
    gys = (gy0 + (np.arange(ny) + 0.5) * cell - lake_y0) / 1000

    def raster(v):
        a = np.full((ny, nx), np.nan)
        a[iy, ix] = v
        return a

    ctrl, mapcol = st.columns([1, 2.6])
    with ctrl:
        st.markdown("**Array position** (km from lake centroid)")
        st.slider("East–west", float((xmin - lake_x0) / 1000), float((xmax - lake_x0) / 1000), step=0.02,
                  key="cx_km")
        st.slider("North–south", float((ymin - lake_y0) / 1000), float((ymax - lake_y0) / 1000), step=0.02,
                  key="cy_km")
        layer = st.radio("Map layer", ["Annual terrain-shading loss", "Monthly terrain-shading loss",
                                       "Shade snapshot (month + hour)", "Export-cable cost to POI",
                                       "Optimizer: net annual value by array centre"], index=0)
        month = st.select_slider("Month", options=list(range(1, 13)), value=12, format_func=lambda m: MONTHS[m - 1])
        hour = st.slider("Local solar hour (snapshot)", 6.0, 18.0, 9.0, 0.25)
        st.markdown(f"Footprint: **{R['fpv_area_acres']:,.0f} acres** ({R['n_cells']} cells of {cell:.0f} m) · "
                    f"aspect {inp['fp_aspect']}, rotation {inp['fp_rot']}°")
        st.markdown(f"Shading loss at this position: **{R['terrain_beam_loss']:.2%}** of beam, sky-view "
                    f"factor {R['svf']:.3f}. Export cable {R['cable']['sub_km']:.2f} km on water + "
                    f"{R['cable']['tie_mi']:.2f} mi overland (${R['cable']['cost']:.2f}M).")

    # values for the selected layer
    sun_snap = None
    if layer == "Annual terrain-shading loss":
        vals, title, cs, unit = 100 * ann_loss, "Annual POA loss from terrain shading", SEQ_LOSS, "%"
    elif layer == "Monthly terrain-shading loss":
        vals, title, cs, unit = 100 * mon_loss[:, month - 1], f"{MONTHS[month - 1]} POA loss from terrain shading", SEQ_LOSS, "%"
    elif layer == "Shade snapshot (month + hour)":
        doy = pd.Timestamp(2023, month, 21).dayofyear
        lon = model.LAKE_LL[1]
        B = (doy - 1) * 2 * np.pi / 365
        eot = 229.2 * (0.000075 + 0.001868 * np.cos(B) - 0.032077 * np.sin(B) - 0.014615 * np.cos(2 * B) - 0.04089 * np.sin(2 * B))
        utc = hour - lon / 15 - eot / 60
        t = pd.DatetimeIndex([pd.Timestamp(2023, month, 21, tz="UTC") + pd.Timedelta(hours=utc)])
        s = solar.solar_position(t, *model.LAKE_LL)
        sun_snap = (float(s["elevation"][0]), float(s["azimuth"][0]))
        hor = terrain.horizon_at(lk["hz"], np.array([sun_snap[1]]))[:, 0]
        vals = np.where(sun_snap[0] > hor, 0.0, 1.0) if sun_snap[0] > 0 else np.ones(lk["x"].size)
        title = (f"Terrain shade on {MONTHS[month - 1]} 21, solar time {int(hour):02d}:{int(60 * (hour % 1)):02d} — "
                 f"sun elevation {sun_snap[0]:.1f}°, azimuth {sun_snap[1]:.0f}°")
        cs, unit = [[0, "#fdf1e6"], [1, "#5a5a5a"]], "shaded"
    elif layer == "Export-cable cost to POI":
        vals, title, cs, unit = R["cab_cells"]["cost"], "Export cable + tie-line cost if the array starts here", SEQ_BLUE, "$M"
    else:
        opt = st.session_state.get("opt")
        if opt is None:
            vals, title, cs, unit = 100 * ann_loss, "Run the optimizer below to see the value surface", SEQ_LOSS, "%"
        else:
            v = np.full(lk["x"].size, np.nan)
            v[opt["cand"]] = opt["annual_value"] / 1e6
            # fill gaps between stride candidates with nearest candidate value for display
            from scipy.spatial import cKDTree
            k = cKDTree(np.c_[lk["x"][opt["cand"]], lk["y"][opt["cand"]]]).query(np.c_[lk["x"], lk["y"]])[1]
            vals = np.where(R["allowed"], (opt["annual_value"] / 1e6)[k], np.nan)
            title, cs, unit = "Net annual value ($M/yr) if the array is centred here", SEQ_BLUE, "$M/yr"

    hx, hy, hs, hz_dem = get_hillshade()
    sel = (hx > xmin - 7000) & (hx < xmax + 7000)
    sely = (hy > ymin - 7000) & (hy < ymax + 7000)
    fig = go.Figure()
    fig.add_trace(go.Heatmap(x=(hx[sel] - lake_x0) / 1000, y=(hy[sely] - lake_y0) / 1000, z=hs[np.ix_(sely, sel)],
                             customdata=hz_dem[np.ix_(sely, sel)], colorscale="Greys", reversescale=True,
                             showscale=False, opacity=0.6,
                             hovertemplate="Terrain elevation %{customdata:,.0f} m<extra></extra>"))
    fig.add_trace(go.Heatmap(x=gxs, y=gys, z=raster(vals), colorscale=cs, colorbar=dict(title=unit, len=0.7),
                             hovertemplate="E %{x:.2f} km, N %{y:.2f} km<br>%{z:.2f} " + unit + "<extra></extra>",
                             showscale=layer != "Shade snapshot (month + hour)"))
    fpmask = np.zeros(lk["x"].size)
    fpmask[R["footprint"]] = 1
    fig.add_trace(go.Heatmap(x=gxs, y=gys, z=np.where(raster(fpmask) == 1, 1, np.nan),
                             colorscale=[[0, "rgba(42,120,214,0.35)"], [1, "rgba(42,120,214,0.35)"]],
                             showscale=False, hoverinfo="skip", name="Array footprint"))
    blocked = ~R["allowed"]
    fig.add_trace(go.Scatter(x=(lk["x"][blocked] - lake_x0) / 1000, y=(lk["y"][blocked] - lake_y0) / 1000,
                             mode="markers", marker=dict(size=2, color="rgba(90,90,90,0.5)"),
                             name="Setback / exclusion", hoverinfo="skip"))
    sx, sy = lk["polygon"].exterior.xy
    fig.add_trace(go.Scatter(x=(np.array(sx) - lake_x0) / 1000, y=(np.array(sy) - lake_y0) / 1000, mode="lines",
                             line=dict(color="#0b0b0b", width=1), name="Shoreline (NHD)", hoverinfo="skip"))
    for z in inp["exclusions"]:
        if z.get("active", True):
            ex, ey = data.lonlat_to_utm(z["lon"], z["lat"])
            th = np.linspace(0, 2 * np.pi, 60)
            fig.add_trace(go.Scatter(x=(ex + z["radius_m"] * np.cos(th) - lake_x0) / 1000,
                                     y=(ey + z["radius_m"] * np.sin(th) - lake_y0) / 1000, mode="lines",
                                     line=dict(color="#e34948", width=1.5, dash="dot"), name=z["name"],
                                     hoverinfo="name", showlegend=False))
    cb = R["cable"]
    st_cell = cb["start_cell"]
    land = lk["shore"][cb["landing"]]
    px_, py_ = R["poi_xy"]
    fig.add_trace(go.Scatter(x=(np.array([lk["x"][st_cell], land[0], px_]) - lake_x0) / 1000,
                             y=(np.array([lk["y"][st_cell], land[1], py_]) - lake_y0) / 1000,
                             mode="lines+markers", line=dict(color="#6250d6", width=2),
                             marker=dict(size=[6, 8, 12], symbol=["circle", "square", "star"]),
                             name="Export route → POI", hovertext=["Cable start", "Shore landing", "POI"]))
    fig.add_trace(go.Scatter(x=[st.session_state.cx_km], y=[st.session_state.cy_km], mode="markers",
                             marker=dict(symbol="x", size=11, color="#0b0b0b"), name="Array centre"))
    vx = [(xmin - lake_x0) / 1000 - 3.0, (xmax - lake_x0) / 1000 + 3.0]  # zoom out with the mouse to see more terrain
    vy = [(ymin - lake_y0) / 1000 - 2.5, (ymax - lake_y0) / 1000 + 2.5]
    fig.update_layout(title=title, height=640, margin=dict(l=10, r=10, t=50, b=90),
                      legend=dict(orientation="h", y=-0.2, x=0),
                      xaxis=dict(title="km east of lake centroid", range=vx, showgrid=False),
                      yaxis=dict(title="km north", range=vy, scaleanchor="x", showgrid=False))
    mapcol.plotly_chart(fig, width="stretch")

    # ---- sun path + horizon at the array centre
    sp_col, opt_col = st.columns([1.3, 1])
    with sp_col:
        st.subheader("Sun paths vs. terrain horizon")
        k_c = R["footprint"][np.argmin(np.hypot(lk["x"][R["footprint"]] - center[0], lk["y"][R["footprint"]] - center[1]))]
        k_s = int(np.argmax(ann_loss))
        f2 = go.Figure()
        az = np.r_[terrain.AZ, 360]
        f2.add_trace(go.Scatter(x=az, y=np.r_[lk["hz"][k_c], lk["hz"][k_c][0]], fill="tozeroy", mode="lines",
                                line=dict(color=C_FPV, width=2), fillcolor="rgba(42,120,214,0.25)",
                                name="Horizon at array centre"))
        f2.add_trace(go.Scatter(x=az, y=np.r_[lk["hz"][k_s], lk["hz"][k_s][0]], mode="lines",
                                line=dict(color=C_GND, width=2, dash="dash"), name="Horizon at worst lake cell"))
        for mth, lab in ((12, "Dec 21"), (2, "Feb/Oct 21"), (3, "Mar/Sep 21"), (4, "Apr/Aug 21"), (6, "Jun 21")):
            t = pd.date_range(f"2023-{mth:02d}-21 11:00", periods=16 * 12, freq="5min", tz="UTC")
            s = solar.solar_position(t, *model.LAKE_LL)
            up = s["elevation"] > 0
            f2.add_trace(go.Scatter(x=s["azimuth"][up], y=s["elevation"][up], mode="lines",
                                    line=dict(color="#52514e", width=1.2), name=lab, showlegend=False,
                                    hovertemplate=lab + ": az %{x:.0f}°, el %{y:.1f}°<extra></extra>"))
            i = np.argmax(s["elevation"])
            f2.add_annotation(x=s["azimuth"][i], y=s["elevation"][i], text=lab, showarrow=False, yshift=9,
                              font=dict(size=10))
        if sun_snap and sun_snap[0] > 0:
            f2.add_trace(go.Scatter(x=[sun_snap[1]], y=[sun_snap[0]], mode="markers",
                                    marker=dict(size=13, color="#eda100", line=dict(color="#0b0b0b", width=1)),
                                    name="Snapshot sun"))
        f2.update_layout(xaxis=dict(title="Azimuth (° from north)", range=[45, 315], tickvals=[90, 135, 180, 225, 270],
                                    ticktext=["E 90", "SE 135", "S 180", "SW 225", "W 270"]),
                         yaxis=dict(title="Elevation (°)", range=[0, 80]))
        st.plotly_chart(fig_layout(f2, 400, hovermode="closest"), width="stretch")
        st.caption("Sun is blocked whenever its path falls below the shaded horizon. Horizons come from rays cast "
                   "over the USGS 3DEP DEM (10 m near field from the 2018 1 m LiDAR over 36 × 36 km, 100 m far field "
                   "out to 90 km, with earth curvature and refraction).")

    with opt_col:
        st.subheader("Optimise position")
        strat = st.selectbox("Relocation strategy", list(pl.PERIODS.keys()), index=0)
        st.caption("Objective per period: energy value at the avoided cost − annualised export-cable cost. "
                   "Energy uses each candidate footprint's monthly terrain-shaded POA.")
        if st.button("Run optimiser", type="primary"):
            yld = R["m_fpv"]["energy_mwh"].values / np.maximum(cell_poa[R["footprint"]].mean(0), 1e-9)
            crf = econ.crf(inp["disc"], int(inp["life"]))
            n_cells = R["footprint"].size
            base = pl.optimise(lk, R["allowed"], cell_poa, yld, n_cells, R["cab_cells"], inp["avoided_cost"], crf,
                               inp["fp_aspect"], inp["fp_rot"], stride=2)
            per = pl.optimise(lk, R["allowed"], cell_poa, yld, n_cells, R["cab_cells"], inp["avoided_cost"], crf,
                              inp["fp_aspect"], inp["fp_rot"], stride=2, periods=pl.PERIODS[strat])
            st.session_state.opt = dict(cand=base["cand"], annual_value=base["annual_value"], best=base["best"],
                                        per=per["best"], strat=strat, yld=yld)
        opt = st.session_state.get("opt")
        if opt:
            b0 = opt["best"][0]
            e_fixed = b0["energy"]
            moves = 0 if len(opt["per"]) == 1 else len(opt["per"])
            e_move = sum(p["energy"] for p in opt["per"])
            e_move -= moves * inp["move_downtime"] * e_move / 365
            cable_move = max(p["cable"] for p in opt["per"])
            crf = econ.crf(inp["disc"], int(inp["life"]))
            d_val = (e_move - e_fixed) * inp["avoided_cost"] - moves * inp["move_cost"] * 1e6 - \
                    crf * (cable_move - b0["cable"]) * 1e6
            rows = [(", ".join(MONTHS[m - 1] for m in p["months"]),
                     (p["center"][0] - lake_x0) / 1000, (p["center"][1] - lake_y0) / 1000, p["energy"], p["cable"])
                    for p in opt["per"]]
            st.dataframe(pd.DataFrame(rows, columns=["Months", "E (km)", "N (km)", "Energy (MWh)", "Cable ($M)"])
                         .style.format({"E (km)": "{:.2f}", "N (km)": "{:.2f}", "Energy (MWh)": "{:,.0f}",
                                        "Cable ($M)": "{:.2f}"}), hide_index=True, width="stretch")
            st.markdown(f"""
**Best fixed position:** E {(b0['center'][0] - lake_x0) / 1000:.2f} km, N {(b0['center'][1] - lake_y0) / 1000:.2f} km,
{e_fixed:,.0f} MWh/yr, cable ${b0['cable']:.2f}M.

**{opt['strat']}:** {e_move:,.0f} MWh/yr after {moves} moves × {inp['move_downtime']:.0f} days downtime
(**{e_move - e_fixed:+,.0f} MWh/yr**). Net value vs. fixed after relocation and longer-cable costs:
**${d_val / 1e6:+.2f}M/yr**.
""")

            def apply_best():
                st.session_state.cx_km = round(float((b0["center"][0] - lake_x0) / 1000), 2)
                st.session_state.cy_km = round(float((b0["center"][1] - lake_y0) / 1000), 2)
            st.button("Move array to best fixed position", on_click=apply_best)

        st.subheader("Recreation exclusion zones")
        ex_df = st.data_editor(pd.DataFrame(inp["exclusions"]), num_rows="dynamic", width="stretch",
                               key="w_exclusions",
                               column_config={"radius_m": st.column_config.NumberColumn("radius (m)", min_value=0)})
        new_ex = ex_df.dropna(subset=["lat", "lon", "radius_m"]).to_dict("records")
        if new_ex != inp["exclusions"]:
            inp["exclusions"] = new_ex
            st.rerun()

# ============================================================================= ENERGY & COST
with tabs[2]:
    c = st.columns(4)
    c[0].metric("FPV installed cost ($M)", f"{R['capex_fpv'] / 1e6:,.1f}",
                f"{R['capex_fpv'] / R['capex_gnd'] - 1:+.1%} vs ground", delta_color="inverse")
    c[1].metric("Ground installed cost ($M)", f"{R['capex_gnd'] / 1e6:,.1f}")
    c[2].metric("Energy per panel, FPV (kWh/yr)", f"{f['kwh_per_panel']:,.0f}",
                f"{f['kwh_per_panel'] - g['kwh_per_panel']:+,.0f} vs ground")
    c[3].metric("Water-cooling energy gain", f"{R['cooling_gain']:+.1%}",
                help="FPV energy with floating-panel heat-loss coefficients vs. the same array with land coefficients.")

    a, b = st.columns(2)
    with a:
        mf, mg = R["m_fpv"], R["m_gnd"]
        f1 = go.Figure()
        f1.add_bar(x=MONTHS, y=mf.energy_mwh / 1000, name="Floating PV", marker_color=C_FPV)
        f1.add_bar(x=MONTHS, y=mg.energy_mwh / 1000, name=f"Ground PV ({gnd_name})", marker_color=C_GND)
        f1.update_layout(title="Monthly energy (GWh)", barmode="group", bargap=0.25, bargroupgap=0.08,
                         yaxis_title="GWh")
        st.plotly_chart(fig_layout(f1), width="stretch")
    with b:
        f1 = go.Figure()
        f1.add_bar(x=["Floating PV", "Ground PV"], y=[R["lcoe_fpv"], R["lcoe_gnd"]], marker_color=[C_FPV, C_GND],
                   text=[f"${R['lcoe_fpv']:.1f}", f"${R['lcoe_gnd']:.1f}"], textposition="inside",
                   insidetextanchor="middle", textfont=dict(color="white", size=16))
        f1.add_hline(y=inp["avoided_cost"], line=dict(color="green", dash="dash"),
                     annotation_text=f"Cost to buy power: ${inp['avoided_cost']:.0f}/MWh ⚠",
                     annotation_position="top right", annotation_bgcolor="rgba(50,175,50,0.85)")
        f1.update_layout(title=f"Levelized cost of energy, {int(inp['life'])}-yr ($/MWh)", yaxis_title="$/MWh",
                         showlegend=False, bargap=0.5)
        st.plotly_chart(fig_layout(f1, hovermode="closest"), width="stretch")

    # ---- why one array is cheaper: split the LCOE gap into an energy part and a cost part
    tf, tg = R["tbl_fpv"], R["tbl_gnd"]
    lcoe_mix = (R["capex_fpv"] + tf.pv_om.sum()) / tg.pv_energy.sum()   # FPV costs, ground energy
    gap = R["lcoe_fpv"] - R["lcoe_gnd"]
    gap_energy, gap_cost = R["lcoe_fpv"] - lcoe_mix, lcoe_mix - R["lcoe_gnd"]
    more_e = g["energy_mwh"] / f["energy_mwh"] - 1
    poa_gain = g["poa_kwh_m2"] / f["poa_kwh_m2"] - 1
    site_sun = ctx.tmy_ground["ghi"].sum() / ctx.tmy_lake["ghi"].sum() - 1
    mount_txt = ("single-axis trackers turn the panels to follow the sun through the day"
                 if R["gnd_mount"] == "tracker" else f"the panels sit at a steeper {inp['tilt_gnd']:.0f}° tilt "
                 f"(floating panels are kept at {inp['tilt_fpv']:.0f}° to limit wind loads on the floats)")
    route = R["capex_fpv"] - R["n_panels"] * inp["c_fpv_per_panel"]
    if gap > 0:
        st.markdown(f"""
**Why the land-based array is cheaper per MWh** (${gap:.1f}/MWh lower)
- **It makes {more_e:.0%} more energy from the same panels, which accounts for ${gap_energy:.1f}/MWh of the gap.**
  On land, {mount_txt}, and Ignacio is a sunnier site ({site_sun:.0%} more sunlight than the lake). Together these
  give the land panels {poa_gain:.0%} more sunlight. Water cooling gives the floating panels back only
  {R['cooling_gain']:+.1%}.
- **It costs less to build, which accounts for ${gap_cost:.1f}/MWh.** Floating panels need floats and mooring
  instead of racking, land and grading (${inp['c_fpv_per_panel']:,.0f} vs ${inp['c_gnd_per_panel']:,.0f} per panel),
  plus ${route / 1e6:.1f}M of export cable and tie line to reach shore. Slightly lower O&M on the water offsets a
  little of this.
""")
    else:
        st.markdown(f"**With the current inputs the floating array is cheaper per MWh** (${-gap:.1f}/MWh lower).")

    a, b = st.columns([2, 1])
    with a:
        mm = st.select_slider("Month shown", options=list(range(1, 13)), value=6,
                              format_func=lambda m: MONTHS[m - 1], key="op_month")
        t = pd.DatetimeIndex(R["h_fpv"]["time"])
        t = (t.tz_localize("UTC") if t.tz is None else t).tz_convert("America/Denver")
        sel = t.month == mm
        prof = pd.DataFrame(dict(h=t.hour[sel], fpv=R["h_fpv"].p_ac.values[sel], gnd=R["h_gnd"].p_ac.values[sel],
                                 load=R["load"][sel])).groupby("h").mean()
        f1 = go.Figure()
        f1.add_scatter(x=prof.index, y=prof.load, name="LPEA load (estimated ⚠)",
                       line=dict(color=C_LOAD, width=2, dash="dot"))
        f1.add_scatter(x=prof.index, y=prof.fpv, name="Floating PV", line=dict(color=C_FPV, width=2),
                       fill="tozeroy", fillcolor="rgba(42,120,214,0.15)")
        f1.add_scatter(x=prof.index, y=prof.gnd, name="Ground PV", line=dict(color=C_GND, width=2))
        f1.update_layout(title=f"Average {MONTHS[mm - 1]} day: output vs. LPEA load (MW)", xaxis_title="Hour (local)",
                         yaxis_title="MW")
        st.plotly_chart(fig_layout(f1), width="stretch")
    with b:
        st.markdown("**How the energy is used**")
        st.markdown(f"""
Solar output is used first and displaces purchased power; any shortfall is still bought (no storage).
The floating array's output never exceeds LPEA's load, so **{R['absorbed_fpv']:.0%}** of it is used locally.
""")
        st.markdown("**Cost build-up**")
        cap_f = R["cap_fpv"].cost.values / 1e6
        cost = pd.DataFrame([
            (f"Panels: {R['n_panels']:,} × $/panel", cap_f[0], R["capex_gnd"] / 1e6),
            ("Export cable (water)", cap_f[1], np.nan),
            ("Tie line to POI", cap_f[2], np.nan),
            ("Total installed", R["capex_fpv"] / 1e6, R["capex_gnd"] / 1e6),
            ("O&M per year", R["om_fpv"] / 1e6, R["om_gnd"] / 1e6),
        ], columns=["$M", "Floating", "Ground"])
        for col in ("Floating", "Ground"):
            cost[col] = cost[col].map(lambda v: "incl." if pd.isna(v) else f"{v:,.1f}")
        st.dataframe(cost, hide_index=True, width="stretch")
        st.caption("Export cable and tie-line lengths come from the array position on the Placement tab.")

# ============================================================================= EVAPORATION
with tabs[3]:
    c = st.columns(3)
    c[0].metric("Water saved", f"{R['water_saved_af']:,.0f} acre-ft/yr")
    c[1].metric("Evaporation cut under the panels", f"{R['R']:.0%}")
    c[2].metric("Share of the whole lake's evaporation", f"{R['water_saved_af'] / R['lake_evap_af']:.0%}",
                help="Water saved ÷ evaporation from the entire lake surface.")
    a, b = st.columns(2)
    with a:
        f1 = go.Figure()
        f1.add_bar(x=["Without panels", "With panels"], y=[R["lost_without_af"], R["lost_with_af"]],
                   marker_color=[C_REF, C_FPV], text=[f"{R['lost_without_af']:,.0f}", f"{R['lost_with_af']:,.0f}"],
                   textposition="outside")
        f1.update_layout(title=f"Water evaporated each year from the array's {R['fpv_area_acres']:,.0f} acres (acre-ft)",
                         yaxis_title="acre-ft/yr", showlegend=False, bargap=0.45,
                         yaxis_range=[0, R["lost_without_af"] * 1.18])
        st.plotly_chart(fig_layout(f1, 400, hovermode="closest"), width="stretch")
    with b:
        evm = R["ev_monthly"]
        f1 = go.Figure()
        f1.add_bar(x=MONTHS, y=evm.e_open / 25.4, name="Open water", marker_color=C_REF)
        f1.add_bar(x=MONTHS, y=evm.e_cov / 25.4, name="Under the panels", marker_color=C_FPV)
        f1.update_layout(title="Evaporation by month (inches of water)", barmode="group", yaxis_title="inches",
                         bargap=0.25, bargroupgap=0.08)
        st.plotly_chart(fig_layout(f1, 400), width="stretch")
    st.info(f"These numbers use an open-water evaporation rate of **{R['er_ft']:.1f} ft/yr** calculated from local "
            f"weather. Reclamation's lake record implies only **{R['rise_ft']:.1f} ft/yr**; with that rate the water "
            f"saved would be **{R['water_saved_rise_af']:,.0f} acre-ft/yr**.")
    with st.expander("How this is calculated"):
        ep = R["evap_params"]
        st.markdown(f"""
Daily evaporation is calculated with the Penman equation from the lake's typical-year weather (sun, air
temperature, humidity, wind). Under the array the same weather is changed in three ways: the panels block
{ep['f_shade']:.0%} of the sunlight, wind over the water drops to {ep['k_wind']:.0%} of normal, and floats cover
{ep['f_cover']:.0%} of the water surface. Water saved = covered area × evaporation rate × reduction (Eq. 6).
""")

# ============================================================================= MODEL DOCUMENTATION
with tabs[4]:
    def fmt_val(v):
        if isinstance(v, str):
            return v
        return f"{v:,.4g}" if abs(v) < 1e5 else f"{v:,.0f}"

    def md_cell(t):
        return str(t).replace("|", "/").replace("\n", " ")

    sections = []
    for group, gdf in reg.groupby("group", sort=False):
        lines = [f"**{group}**", "", "| Input | Value | Units | Source / basis | Status |", "|---|---|---|---|---|"]
        for _, r in gdf.iterrows():
            flag = " ⚠" if r["provisional"] else ""
            lines.append(f"| {md_cell(r['label'])}{flag} | {fmt_val(inp[r['key']])} | {md_cell(r['units'])} | "
                         f"{md_cell(r['source'])} | {r['status']} |")
        sections.append("\n".join(lines))
    vv = run_verification()
    v3 = ver.v3_lcoe(R["capex_fpv"], R["om_fpv"], f["energy_mwh"], inp["degr"], inp["disc"], int(inp["life"]))
    v1a, v1b, v2, v5 = vv["v1a"], vv["v1b"], vv["v2"], vv["v5"]
    ok = lambda b: "Pass" if b else "Fail"  # noqa: E731

    st.markdown(f"""
## Lake Nighthorse Floating PV — Model Documentation

### 1. Purpose and scope
The model compares a floating PV (FPV) array on Lake Nighthorse with an equal-size ground-mounted array near
Ignacio, using LPEA's purchased power as the baseline. Both arrays are built from the number of panels needed to
reach the desired size (currently {R['n_panels']:,} panels of {inp['panel_w']:.0f} W). The system boundary runs
from the panels through floats and mooring, inverters, the export cable, the substation and the tie line, up to
LPEA's point of interconnection, and includes O&M. Storage, LPEA's network beyond the interconnection point,
manufacturing emissions and decommissioning are excluded. Panel output degrades by {inp['degr']:.1%} per year,
and costs are in constant (real) dollars.

### 2. How the model works
1. **Sun and weather.** Hourly typical-year weather for the lake and Ignacio (PVGIS-NSRDB). The sun's position
   is computed for every hour (Duffie & Beckman).
2. **Sunlight on the panels.** Direct sunlight is counted only when the sun is above the local terrain horizon.
   The horizons come from rays cast over the USGS LiDAR terrain model in 72 directions out to 90 km.
   Diffuse light is reduced by the share of sky the terrain blocks.

   $$G_{{POA}} = B\\,\\cos\\theta\\cdot \\text{{visible}} + D\\,\\tfrac{{1+\\cos\\beta}}{{2}}\\cdot SVF + \\rho\\,G\\,\\tfrac{{1-\\cos\\beta}}{{2}}$$
3. **Panel temperature and power.** Floating panels lose more heat to the air above the water, which is captured
   by larger heat-loss coefficients:

   $$T_c = T_a + \\frac{{G_{{POA}}}}{{U_0 + U_1 u}},\\qquad P = P_{{dc}}\\,\\frac{{G_{{POA}}}}{{1000}}\\,[1+\\gamma (T_c-25)](1-L)\\,\\eta_{{inv}}$$
4. **Annual energy (Eq. 1)** is the sum of the 8,760 hourly outputs. Share of LPEA sales (Eq. 2) = annual energy ÷
   {inp['lpea_sales_mwh']:,.0f} MWh.
5. **Cost.** Installed cost = number of panels × cost per panel. For FPV, the export cable and tie line are added
   based on where the array sits on the lake.

   $$LCOE = \\frac{{C_{{cap}} + \\sum_t C_{{O\\&M}}/(1+r)^t}}{{\\sum_t E(1-d)^{{t-1}}/(1+r)^t}}\\quad\\text{{(Eq. 4)}},\\qquad CO_2 = E\\cdot EF\\quad\\text{{(Eq. 5)}}$$
6. **Evaporation (Eq. 6).** Open-water evaporation comes from the daily Penman equation. Under the array, the same
   weather is applied with less sunlight, less wind and part of the surface covered by floats. Water saved =
   covered area × evaporation rate × reduction.

### 3. Inputs and assumptions
Values shown are the current values. ⚠ marks provisional values that still need better evidence.

{(chr(10) * 2).join(sections)}

### 4. Data sources
- PVGIS 5.2 typical meteorological year (EU JRC): radiation from PVGIS-NSRDB, meteorology from ERA5.
- USGS 3DEP elevation: the 2018 CO Southwest 1 m LiDAR, resampled to 10 m over 36 × 36 km, plus a 100 m DEM
  over 200 × 200 km.
- USGS National Hydrography Dataset: the Lake Nighthorse shoreline (1,485 acres).
- U.S. Bureau of Reclamation RISE item 506: daily Lake Nighthorse evaporation.
- CoAgMET station DRG01 (Durango): measured solar radiation.
- NLR PVWatts v8: independent energy check.

### 5. Verification
| Check | Result | Outcome |
|---|---|---|
| Energy vs. NLR PVWatts on the same weather (accept ±5%) | AC energy {v1a['d_ac']:+.1%} | {ok(v1a['passed'])} |
| Hourly sunlight vs. monthly hand calculation (accept ±5%) | {v1b['d_annual']:+.2%} | {ok(v1b['passed'])} |
| Weather data vs. measured Durango sunlight (±5%) | {v2['d_annual']:+.1%} | Slightly high; a {v2['low_case_factor']:.3f} low-sunlight case is available |
| LCOE table vs. closed-form equation (accept 0.1%) | {v3['diff']:+.1e} | {ok(v3['passed'])} |
| Sun position vs. NREL-SPA (pvlib) | {f"{v5['d_poa']:+.3%} effect on sunlight" if v5 else "pvlib not installed"} | {ok(v5['passed']) if v5 else "—"} |

### 6. References
Numbering continues the project reference list [1]–[20].

[21] S. Spencer et al., "Floating photovoltaic systems: assessing the technical potential of photovoltaic systems on man-made water bodies in the continental U.S.," *Environ. Sci. Technol.*, 53(3):1680–1689, 2019.  
[22] M. Dörenkämper et al., "The cooling effect of floating PV in two different climate zones," *Solar Energy*, 214:239–247, 2021, doi:10.1016/j.solener.2020.11.029.  
[23] M. Bolinger and G. Bolinger, "Land requirements for utility-scale PV: an empirical update on power and energy density," *IEEE J. Photovoltaics*, 12(2):589–594, 2022, doi:10.1109/JPHOTOV.2021.3136805.  
[24] M. dos Santos et al., "Evaporation reduction under floating PV, Passaúna reservoir," *Energies*, 15:6274, 2022.  
[25] V. Ramasamy et al., "U.S. solar photovoltaic system and energy storage cost benchmarks: Q1 2024," NREL/TP-7A40-92536, 2025.  
[26] MISO, "Transmission cost estimation guide for MTEP24," May 2024, Table 4.1-1.  
[27] V. Ramasamy et al., "U.S. solar PV system and energy storage cost benchmarks: Q1 2021," NREL/TP-7A40-80694, 2021.  
[28] USDA NASS, "Land Values 2026 Summary," Jul. 2026.  
[29] D. Faiman, "Assessing the outdoor operating temperature of photovoltaic modules," *Prog. Photovolt.*, 16:307–315, 2008.  
[30] W. J. Shuttleworth, "Evaporation," ch. 4 in *Handbook of Hydrology*, D. R. Maidment, ed., McGraw-Hill, 1993.
""")
