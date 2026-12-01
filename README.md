# Lake Nighthorse Floating PV: Feasibility Model

A transparent, first-principles Python model with a Streamlit dashboard comparing a ~100 MWdc
floating PV (FPV) array on Lake Nighthorse (Durango, CO) against an equal-capacity ground-mounted
array near Ignacio. LPEA purchased power is the baseline.

## Run

```bash
./floatingSolar-env/bin/streamlit run app.py
```

The first run downloads and caches about 70 MB of public data in `data/`. After that the model works offline.
Delete a file in `data/` to force it to be re-downloaded.

## Standalone model (for submission)

`FloatingPV_Model_v1.py` is a single-file, GUI-free copy of the full calculation chain: inputs, data loading,
solar geometry, terrain shading and placement, hourly PV, evaporation, economics, and the report's verification
checks. Run it with `./floatingSolar-env/bin/python FloatingPV_Model_v1.py` to print the Model Check results. It
uses the same `data/` cache. The dashboard-only position optimiser and seasonal relocation are not included.

## Model structure (`fpv/`)

| Module | What it computes | Key equations / sources |
|---|---|---|
| `data.py` | Downloads and caches all external data | PVGIS TMY, USGS 3DEP DEM, USGS NHD shoreline, Reclamation RISE, CoAgMET, NLR PVWatts |
| `solar.py` | Sun position, angle of incidence, POA irradiance, tracker and backtracking, row shading | Duffie & Beckman ch. 1–2 (Spencer, Liu–Jordan isotropic sky) |
| `terrain.py` | Horizon profile for every 40 m lake cell (72 azimuths), sky-view factor | Ray-casting over a 36 × 36 km, 10 m LiDAR DEM plus a 200 × 200 km, 100 m DEM out to 90 km, with curvature and refraction |
| `pv.py` | Hourly cell temperature, DC/AC power, monthly and annual summaries | Faiman (2008) thermal model, log-law wind, temperature coefficient, clipping (Plan Eq. 1) |
| `placement.py` | Constant-area array footprint, setbacks and exclusions, export-cable routing, position optimiser, seasonal relocation | — |
| `evaporation.py` | Daily Penman open-water evaporation, plus under-array evaporation computed physically | Penman (1948) / Shuttleworth (1993); Plan Eq. 6 |
| `grid.py` | Synthetic LPEA hourly load and dispatch (absorbed, surplus, purchased) | Plan Eq. 2 |
| `economics.py` | Installed cost (single totals, plus the FPV export route from placement), LCOE, CO₂ | Plan Eqs. 3–5 |
| `inputs.py` | Inputs register (value, range, units, source, status, provisional flag) and the sidebar selection (`SIDEBAR`) | — |
| `model.py` | Orchestrates one full evaluation, FPV vs ground | — |
| `verification.py` | V1a/V1b/V2/V3/V5 checks and limiting cases | Plan §5 |

## Key modelling choices

- **The FPV cooling gain is computed, not assumed.** FPV and ground arrays differ in their heat-loss coefficients,
  module height, surface roughness and albedo. The plan's fixed 3% gain is available as an option.
- **Placement.** Solar geometry is effectively identical everywhere on the lake. Horizon shading from the
  surrounding terrain is the only solar factor that varies with location, and it matters mainly along the south
  shore. Cable distance to the POI and the recreation exclusions are the other placement drivers.
- **The evaporation reduction R is an output.** Shading, long-wave exchange, wind sheltering and float cover are
  applied to the same weather that drives the open-water Penman calculation.
- **Ground site comparison.** The ground array can use the Ignacio site's own weather or the lake's weather.
  Using the lake's weather isolates the technology difference from the difference in site resource.
- **LPEA hourly load.** If `data/lpea_hourly_load.csv` exists (columns `hour_of_year`, `load_mw`), it replaces
  the synthetic load profile.

## Dashboard

- **Sidebar:** the editable constants are grouped under three headings: Array design, Costs, and Finance & emissions. Every other input is fixed at its
  sourced value and listed in the *Model documentation* tab. LPEA's estimated purchase cost is fixed at
  $57/MWh. To expose more inputs, add their keys to `SIDEBAR` in `fpv/inputs.py`.
- **Costs:** you enter a desired array size. The model works out the number of panels needed (rounded up) and
  multiplies it by an installed cost per panel. The floating array's export cable and tie line are added
  separately, based on its position on the map.
- **Degradation:** 0.5%/yr, per the team documentation (fixed input).
- **Tabs:** Summary · Placement & shading · Energy & cost · Evaporation · Model documentation (a document-style
  page with the inputs register, method, verification results and references).
