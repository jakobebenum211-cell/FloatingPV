"""
Lake Nighthorse Floating PV Feasibility Model
ENGR 410
Travis Boucher, Jacob Bynum, Sebastian Farrell, Jessica Goff
11/10/26
"""

"""
This code compares a ~100 MWdc floating PV (FPV) array on Lake Nighthorse with an equal-size, 
land-mounted array near Ignacio. LPEA's purchased power is the baseline.
"""

# Importing libraries
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import shapely
from pyproj import Transformer
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
from shapely import contains_xy
from shapely.geometry import shape

#%% Inputs: model constants...
INPUTS = {
    # --- Array design
    "arraySizeMw": 100.0,         # MWdc   desired array size (Analysis Plan)
    "panelWatts": 600.0,          # W      panel rating, DOE/NREL Q1 2025 benchmark [8]
    "panelEfficiency": 0.219,     # -      panel STC efficiency [8]
    "dcAcRatio": 1.34,            # -      DC/AC (inverter loading) ratio [8]
    "tempCoeff": -0.0030,         # 1/°C   power temperature coefficient (TOPCon datasheets)
    "systemLosses": 0.14,         # -      soiling, wiring, mismatch, availability (PVWatts default [13])
    "inverterEff": 0.96,          # -      inverter efficiency [13]
    "degradation": 0.005,         # 1/yr   panel output loss per year [4]
    # --- Floating array (Lake Nighthorse)
    "fpvTilt": 12.0,              # deg    low tilt limits wind load on floats (Analysis Plan)
    "fpvAzimuth": 180.0,          # deg    due south
    "fpvGcr": 0.65,               # -      panel rows ground-coverage ratio (row shading)
    "fpvPowerDensity": 60.0,      # W/m²   array power per m² of water covered (Analysis Plan)
    "fpvU0": 33.9,                # W/m²K  heat-loss coefficient, Faiman U0 scaled by Dörenkämper water/land ratio [7]
    "fpvU1": 5.75,                # W/m²K/(m/s) wind heat-loss coefficient [7]
    "fpvHeight": 0.5,             # m      panel height above water
    "waterRoughness": 0.0002,     # m      surface roughness of open water (wind profile)
    "waterAlbedo": 0.06,          # -      water reflectance [15]
    # --- Land array (Ignacio)
    "landMount": "tracker",       # "tracker" (single-axis) or "fixed"
    "landTilt": 25.0,             # deg    fixed-tilt option only
    "landGcr": 0.45,              # -      fixed-tilt option only
    "trackerGcr": 0.35,           # -      tracker row spacing (backtracking)
    "trackerMaxAngle": 60.0,      # deg    tracker rotation limit
    "landU0": 25.0,               # W/m²K  Faiman open-rack heat-loss coefficient
    "landU1": 6.84,               # W/m²K/(m/s)
    "landHeight": 1.5,            # m      panel height above ground
    "landRoughness": 0.03,        # m      rangeland roughness (wind profile)
    "landAlbedo": 0.20,           # -      ground reflectance [15]
    "trackerPowerDensity": 59.0,  # W/m²   land use, trackers (Bolinger & Bolinger 2022)
    "fixedPowerDensity": 88.0,    # W/m²   land use, fixed tilt
    # --- Placement on the lake
    "arrayCenterKm": (0.0, 0.3),  # km     array centre east/north of the lake centroid
    "footprintAspect": 1.5,       # -      east-west : north-south stretch of the array outline
    "shoreSetbackM": 75.0,        # m      keep-out distance from shore and islands
    "exclusionZones": [(37.2296, -107.9052, 500.0)],  # (lat, lon, radius m): boat ramp & swim beach
    "poiLatLon": (37.2434, -107.8991),                # nearest 115 kV substation (OpenStreetMap)
    "routeFactor": 1.3,           # -      overland route length / straight-line distance
    # --- Evaporation
    "floatCover": 0.40,           # -      share of water surface covered by floats (provisional)
    "windReduction": 0.50,        # -      wind speed under the array / open lake (provisional)
    # --- Costs ($)
    "fpvCostPerPanel": 702.0,     # $/panel installed on floats, excl. export cable [9] (provisional)
    "landCostPerPanel": 672.0,    # $/panel installed on land = $1.12/W x 600 W [8]
    "cableCostPerKm": 1.0e6,      # $/km   submarine / floating export cable (provisional)
    "tieLineCostPerMi": 1.8e6,    # $/mi   115 kV overhead tie line (MISO cost guide)
    "fpvOmPerKw": 18.0,           # $/kW-yr FPV operations & maintenance [9]
    "landOmPerKw": 20.0,          # $/kW-yr land operations & maintenance [8]
    # --- Finance and grid
    "discountRate": 0.05,         # 1/yr   real discount rate (Analysis Plan)
    "lifeYears": 25,              # yr     analysis period [1]
    "purchaseCost": 57.0,         # $/MWh  LPEA purchase cost: 2023 ~$71/MWh less ~20 % new contract (provisional)
    "emissionFactor": 0.470,      # t CO2/MWh  EPA eGRID2023, Rocky Mountain region [12]
    "lpeaSalesMwh": 847336.0,     # MWh/yr LPEA 2025 annual sales
    "resourceScale": 1.0,         # -      sunlight multiplier (0.946 = low-sunlight case for check V2)
}

# Location of datasets for evaluation
DATA_DIR = Path(__file__).resolve().parent / "data"
LAKE_LATLON = (37.225, -107.918)       # Lake Nighthorse position
IGNACIO_LATLON = (37.13, -107.64)      # land-array site
UTM_EPSG = 26913                       # NAD83 / UTM zone 13N, metres
# Basic unit conversions
M2_PER_ACRE = 4046.856
KM_PER_MI = 1.609344
MM_PER_FT = 304.8
# Gathering files from public services (PVGIS, USGS, Reclamation, CoAgMET, PVWatts)
HTTP_HEADERS = {"User-Agent": "ENGR410-FPV-feasibility-model/1.0"}
toUtm = Transformer.from_crs(4326, UTM_EPSG, always_xy=True)

#%% Gathering data...from public data sets, caching in ./data
def getTmy(name, lat, lon):
    """Hourly typical-year weather from PVGIS 5.2 [6] (8,760 rows, UTC time).
    Columns: ghi, dni, dhi (W/m²), t_air (°C), rh (%), ws10 (m/s at 10 m), lw_down (W/m²), pressure (Pa)."""
    path = DATA_DIR / f"tmy_{name}.csv"
    if not path.exists():
        reply = requests.get("https://re.jrc.ec.europa.eu/api/v5_2/tmy", headers=HTTP_HEADERS, timeout=120,
                             params={"lat": lat, "lon": lon, "usehorizon": 0,  # terrain shading is applied below
                                         "outputformat": "json"})
        rows = pd.DataFrame(reply.json()["outputs"]["tmy_hourly"]).rename(columns={
            "time(UTC)": "time", "T2m": "t_air", "RH": "rh", "G(h)": "ghi", "Gb(n)": "dni", "Gd(h)": "dhi",
            "IR(h)": "lw_down", "WS10m": "ws10", "SP": "pressure"})
        stamps = pd.to_datetime(rows["time"], format="%Y%m%d:%H%M")       # TMY months come from different years:
        rows["time"] = pd.to_datetime({"year": 2023, "month": stamps.dt.month,  # re-stamp them onto one year
                                           "day": stamps.dt.day, "hour": stamps.dt.hour})
        rows.sort_values("time").to_csv(path, index=False)
    weather = pd.read_csv(path, parse_dates=["time"])
    weather["time"] = weather["time"].dt.tz_localize("UTC")
    return weather

def getLakePolygon():
    """Lake Nighthorse shoreline (USGS National Hydrography Dataset) in UTM metres."""
    path = DATA_DIR / "lake_nighthorse_nhd.geojson"
    if not path.exists():
        reply = requests.get("https://hydro.nationalmap.gov/arcgis/rest/services/nhd/MapServer/12/query",
                             headers=HTTP_HEADERS, timeout=120,
                             params={"geometry": "-107.97,37.20,-107.87,37.27", "geometryType": "esriGeometryEnvelope",
                                         "inSR": 4326, "spatialRel": "esriSpatialRelIntersects", "outFields": "*",
                                         "returnGeometry": "true", "outSR": 4326, "f": "geojson"})
        lake = max(reply.json()["features"], key=lambda f: f["properties"].get("AREASQKM") or 0)
        path.write_text(json.dumps(lake))
    lonLatPolygon = shape(json.loads(path.read_text())["geometry"])
    polygon = shapely.transform(lonLatPolygon, lambda xy: np.c_[toUtm.transform(xy[:, 0], xy[:, 1])])
    return max(polygon.geoms, key=lambda g: g.area) if polygon.geom_type == "MultiPolygon" else polygon

def getDem(name, centerX, centerY, halfWidthM, resolutionM):
    """Square elevation grid (m) from the USGS 3DEP service (1 m LiDAR, resampled). Row 0 = north edge."""
    gridPath, infoPath = DATA_DIR / f"dem_{name}.npy", DATA_DIR / f"dem_{name}.json"
    if not gridPath.exists():
        import tifffile
        size = round(2 * halfWidthM / resolutionM)
        xMin, yMax = centerX - halfWidthM, centerY - halfWidthM + size * resolutionM
        elevation = np.full((size, size), np.nan, dtype=np.float32)
        tile = 1200                                                   # the service limits request size
        for row in range(0, size, tile):
            for col in range(0, size, tile):
                rows, cols = min(tile, size - row), min(tile, size - col)
                left, top = xMin + col * resolutionM, yMax - row * resolutionM
                reply = requests.get(
                    "https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer/exportImage",
                    headers=HTTP_HEADERS, timeout=600,
                    params={"bbox": f"{left},{top - rows * resolutionM},{left + cols * resolutionM},{top}",
                                "bboxSR": UTM_EPSG, "imageSR": UTM_EPSG, "size": f"{cols},{rows}", "format": "tiff",
                                "pixelType": "F32", "interpolation": "RSP_BilinearInterpolation", "noData": -9999, "f": "image"})
                elevation[row:row + rows, col:col + cols] = tifffile.imread(io.BytesIO(reply.content))
        elevation[elevation < -1000] = np.nan
        np.save(gridPath, elevation)
        infoPath.write_text(json.dumps({"x0": xMin, "y0_top": yMax, "res": resolutionM}))
    info = json.loads(infoPath.read_text())
    return np.load(gridPath), info["x0"], info["y0_top"], info["res"]

def getReclamationEvaporation():
    """Daily Lake Nighthorse evaporation (acre-ft/day), U.S. Bureau of Reclamation RISE item 506 [11]."""
    path = DATA_DIR / "rise_506_evaporation.csv"
    if not path.exists():
        records, page = [], 1
        while True:
            reply = requests.get("https://data.usbr.gov/rise/api/result", timeout=120,
                                 headers={**HTTP_HEADERS, "Accept": "application/vnd.api+json"},
                                 params={"itemId": 506, "itemsPerPage": 1000, "page": page,
                                         "order[dateTime]": "ASC"}).json()
            records += [(r["attributes"]["dateTime"], r["attributes"]["result"]) for r in reply["data"]]
            if page * 1000 >= reply["meta"]["totalItems"]:
                break
            page += 1
        daily = pd.DataFrame(records, columns=["date", "evap_af"])
        daily["date"] = pd.to_datetime(daily["date"], utc=True).dt.tz_convert("America/Denver").dt.date
        daily.to_csv(path, index=False)
    daily = pd.read_csv(path, parse_dates=["date"])
    return daily.groupby("date")["evap_af"].sum()

def getMeasuredSunlight():
    """Measured daily-mean sunlight (W/m²) at CoAgMET station DRG01, Durango [14]."""
    path = DATA_DIR / "coagmet_drg01_daily.csv"
    if not path.exists():
        reply = requests.get("https://coagmet.colostate.edu/data/daily/drg01.csv", headers=HTTP_HEADERS, timeout=180,
                             params={"from": "2012-01-01", "to": "2025-12-31", "header": "yes", "units": "m"})
        path.write_text(reply.text)
    daily = pd.read_csv(path, skiprows=[1])                           # second row holds units
    sunlight = pd.Series(daily["Solar Rad"].values, index=pd.to_datetime(daily["Date"], format="%m/%d/%Y"))
    return sunlight.where(sunlight > -900)                            # -999 = missing

def getPvwattsWeather(lat, lon):
    """NSRDB tmy-2020 weather and the NREL PVWatts v8 hourly result [13] for a 1 kW, 12° system (check V1a)."""
    path = DATA_DIR / f"nsrdb_tmy2020_{lat:.3f}_{lon:.3f}.csv"
    if not path.exists():
        out = requests.get("https://developer.nlr.gov/api/pvwatts/v8.json", headers=HTTP_HEADERS, timeout=120,
                           params={"lat": lat, "lon": lon, "system_capacity": 1, "module_type": 1, "losses": 14, "array_type": 0,
                                       "tilt": 12, "azimuth": 180, "timeframe": "hourly", "dataset": "nsrdb",
                                       "api_key": "DEMO_KEY"}).json()["outputs"]
        pd.DataFrame({"dni": out["dn"], "dhi": out["df"], "t_air": out["tamb"], "ws": out["wspd"],
                          "poa_pvwatts": out["poa"], "ac_pvwatts_w": out["ac"]}).to_csv(path, index=False)
    return pd.read_csv(path)

#%% Defining geometry for solar calcs...angles in degrees, azimuth from north
def solarPosition(timesUtc, lat, lon, offsetMinutes=0.0):
    """Sun zenith, elevation and azimuth for each time (Spencer declination and equation of time)."""
    times = pd.DatetimeIndex(timesUtc) + pd.Timedelta(minutes=offsetMinutes)
    dayAngle = (times.day_of_year.values - 1) * 2 * np.pi / 365
    declination = (0.006918 - 0.399912 * np.cos(dayAngle) + 0.070257 * np.sin(dayAngle)
                   - 0.006758 * np.cos(2 * dayAngle) + 0.000907 * np.sin(2 * dayAngle)
                   - 0.002697 * np.cos(3 * dayAngle) + 0.00148 * np.sin(3 * dayAngle))            # rad
    equationOfTime = 229.2 * (0.000075 + 0.001868 * np.cos(dayAngle) - 0.032077 * np.sin(dayAngle)
                              - 0.014615 * np.cos(2 * dayAngle) - 0.04089 * np.sin(2 * dayAngle))  # min
    solarTime = times.hour.values + times.minute.values / 60 + lon / 15 + equationOfTime / 60
    hourAngle = np.radians((solarTime - 12) * 15)
    latRad = np.radians(lat)
    cosZenith = np.clip(np.cos(latRad) * np.cos(declination) * np.cos(hourAngle)
                        + np.sin(latRad) * np.sin(declination), -1, 1)
    zenith = np.degrees(np.arccos(cosZenith))
    azimuth = np.degrees(np.arctan2(np.sin(hourAngle), np.cos(hourAngle) * np.sin(latRad)
                                    - np.tan(declination) * np.cos(latRad))) + 180
    return {"zenith": zenith, "elevation": 90 - zenith, "azimuth": np.mod(azimuth, 360)}

def cosIncidence(zenith, azimuth, tilt, surfaceAzimuth):
    """Cosine of the angle between the sun and the panel's normal."""
    z, a, t, s = (np.radians(np.asarray(v, float)) for v in (zenith, azimuth, tilt, surfaceAzimuth))
    return np.cos(z) * np.cos(t) + np.sin(z) * np.sin(t) * np.cos(a - s)

def trackerAngles(zenith, azimuth, maxAngle, gcr):
    """Single-axis (north-south) tracker that follows the sun, with backtracking to avoid row shading."""
    z, a = np.radians(zenith), np.radians(azimuth)
    rotation = np.arctan2(np.sin(z) * np.sin(a), np.cos(z))           # ideal rotation toward the sun
    backtrack = np.clip(np.cos(rotation) / gcr, -1, 1)
    rotation = rotation - np.where(backtrack < 1, np.sign(rotation) * np.arccos(backtrack), 0.0)
    rotation = np.where(np.cos(z) > 0, np.clip(rotation, -np.radians(maxAngle), np.radians(maxAngle)), 0.0)
    return np.degrees(np.abs(rotation)), np.where(rotation >= 0, 90.0, 270.0)

def rowShadingFraction(elevation, azimuth, tilt, surfaceAzimuth, gcr):
    """Share of a fixed row shaded by the row in front (2-D infinite rows)."""
    elev, t = np.radians(elevation), np.radians(tilt)
    facing = np.cos(np.radians(azimuth - surfaceAzimuth))
    with np.errstate(divide="ignore", invalid="ignore"):
        profileAngle = np.arctan2(np.tan(np.clip(elev, 1e-6, None)), facing)
        shaded = np.clip(1 - np.sin(profileAngle) / (gcr * np.sin(profileAngle + t)), 0, 1)
    return np.where((elev > 0) & (facing > 0), shaded, 0.0)

def planeOfArray(weather, sun, tilt, surfaceAzimuth, albedo, gcr=None):
    """Sunlight on the panel, split into beam, sky-diffuse and ground-reflected parts (W/m²).
    Liu-Jordan isotropic sky:  G_POA = B·cosθ + D·(1+cosβ)/2 + rho·G·(1-cosβ)/2."""
    sunUp = sun["elevation"] > 0
    cosTheta = np.clip(np.where(sunUp, cosIncidence(sun["zenith"], sun["azimuth"], tilt, surfaceAzimuth), 0), 0, 1)
    glassLoss = np.clip(1 - 0.05 * (1 / np.clip(cosTheta, 1e-6, 1) - 1), 0, 1)  # reflection at low sun (ASHRAE)
    beam = weather["dni"].values * cosTheta * glassLoss
    if gcr:                                                            # fixed rows shade each other
        beam *= 1 - rowShadingFraction(sun["elevation"], sun["azimuth"], tilt, surfaceAzimuth, gcr)
    cosTilt = np.cos(np.radians(tilt))
    return {"beam": np.where(sunUp, beam, 0.0),
                "sky": weather["dhi"].values * (1 + cosTilt) / 2,
                "ground": weather["ghi"].values * albedo * (1 - cosTilt) / 2}

#%% Terrain shading and array placement...
AZIMUTHS = np.arange(72) * 5.0                                         # horizon directions, deg
NEAR_DEM = ("near18k", 241100, 4123900, 18000, 10)                     # 36 x 36 km at 10 m (LiDAR)
FAR_DEM = ("far100k", 241100, 4123900, 100000, 100)                    # 200 x 200 km at 100 m

def demSampler(dem):
    """Bilinear elevation lookup at UTM points; also returns whether points fall inside the grid."""
    grid, x0, yTop, res = dem

    def sample(x, y):
        col, row = (x - x0) / res - 0.5, (yTop - y) / res - 0.5
        inside = (col >= 0) & (col <= grid.shape[1] - 1) & (row >= 0) & (row <= grid.shape[0] - 1)
        values = map_coordinates(grid, [row.ravel(), col.ravel()], order=1, mode="nearest")
        return values.reshape(x.shape), inside
    return sample

def lakeHorizons(lakePolygon, cellM=40.0, panelHeightM=0.7):
    """Lake cells on a 40 m grid and the terrain horizon angle seen from each in 72 directions.
    h(az) = max over distance d of atan[(z(d) - curvature(d) - z_observer) / d], rays out to 90 km."""
    path = DATA_DIR / f"lake_horizons_{int(cellM)}m_v2.npz"
    if not path.exists():
        xMin, yMin, xMax, yMax = lakePolygon.bounds
        gridX, gridY = np.meshgrid(np.arange(np.floor(xMin / cellM) * cellM + cellM / 2, xMax, cellM),
                                   np.arange(np.floor(yMin / cellM) * cellM + cellM / 2, yMax, cellM))
        inLake = contains_xy(lakePolygon, gridX, gridY)
        cellX, cellY = gridX[inLake], gridY[inLake]
        near, far = demSampler(getDem(*NEAR_DEM)), demSampler(getDem(*FAR_DEM))
        waterLevel = float(np.median(near(cellX, cellY)[0]))           # LiDAR water surface
        distances = 10.0 * 1.035 ** np.arange(int(np.ceil(np.log(90000 / 10) / np.log(1.035))) + 1)
        curvature = (1 - 0.13) * distances ** 2 / (2 * 6.371e6)         # earth curvature less refraction
        horizon = np.zeros((cellX.size, AZIMUTHS.size), np.float32)
        for i, az in enumerate(np.radians(AZIMUTHS)):
            rayX = cellX[:, None] + distances * np.sin(az)
            rayY = cellY[:, None] + distances * np.cos(az)
            zNear, inNear = near(rayX, rayY)
            terrain = np.where(inNear, zNear, far(rayX, rayY)[0]) - curvature
            horizon[:, i] = np.degrees(np.arctan2(terrain - waterLevel - panelHeightM, distances)).max(axis=1)
        np.savez_compressed(path, x=cellX, y=cellY, hz=np.maximum(horizon, 0), z_water=waterLevel, cell_m=cellM)
    saved = np.load(path)
    return saved["x"], saved["y"], saved["hz"], float(saved["cell_m"])

def horizonAt(horizon, sunAzimuth):
    """Horizon angle of every cell in the sun's direction (linear interpolation between 5° bins)."""
    position = np.mod(sunAzimuth, 360) / 5.0
    low = np.floor(position).astype(int) % 72
    weight = (position - np.floor(position)).astype(np.float32)
    return horizon[:, low] * (1 - weight) + horizon[:, (low + 1) % 72] * weight

def shorelinePoints(ring, spacingM=25.0):
    return np.array([ring.interpolate(d).coords[0] for d in np.arange(0, ring.length, spacingM)])

def placeArray(lake, cellX, cellY, cellAcres, arrayAcres, inputs):
    """Pick the lake cells the array covers and its cheapest export route to the substation (POI).
    The array keeps a constant area: it takes the allowed cells closest to the chosen centre."""
    shore = shorelinePoints(lake.exterior)
    distanceToShore = cKDTree(shore).query(np.c_[cellX, cellY])[0]
    for island in lake.interiors:                                      # islands also count as shore
        distanceToShore = np.minimum(distanceToShore, cKDTree(shorelinePoints(island)).query(np.c_[cellX, cellY])[0])
    allowed = distanceToShore >= inputs["shoreSetbackM"]
    for lat, lon, radius in inputs["exclusionZones"]:                  # recreation keep-out circles
        zoneX, zoneY = toUtm.transform(lon, lat)
        allowed &= np.hypot(cellX - zoneX, cellY - zoneY) > radius

    centroid = lake.centroid
    centerX = centroid.x + inputs["arrayCenterKm"][0] * 1000
    centerY = centroid.y + inputs["arrayCenterKm"][1] * 1000
    stretch = np.sqrt(inputs["footprintAspect"])                       # elongate east-west
    allowedIdx = np.flatnonzero(allowed)
    scaledCells = np.c_[cellX[allowedIdx] / stretch, cellY[allowedIdx] * stretch]
    nCells = round(arrayAcres / cellAcres)
    footprint = allowedIdx[cKDTree(scaledCells).query([centerX / stretch, centerY * stretch], k=nCells)[1]]

    # Export route: cable over water to a shore landing, then an overland tie line to the POI.
    poiX, poiY = toUtm.transform(inputs["poiLatLon"][1], inputs["poiLatLon"][0])
    tieMi = inputs["routeFactor"] * np.hypot(shore[:, 0] - poiX, shore[:, 1] - poiY) / 1000 / KM_PER_MI
    cableKm = np.hypot(cellX[footprint, None] - shore[None, :, 0], cellY[footprint, None] - shore[None, :, 1]) / 1000
    routeCost = inputs["cableCostPerKm"] * cableKm + inputs["tieLineCostPerMi"] * tieMi[None, :]
    best = np.unravel_index(np.argmin(routeCost), routeCost.shape)
    return {"footprint": footprint, "cableKm": cableKm[best], "tieMi": tieMi[best[1]], "routeCost": routeCost[best]}

#%% Hourly PV performance...
def hourlyPower(weather, poa, panel, arrayMw, inputs, sunVisible=1.0, skyView=1.0):
    """Hourly AC power (MW) and panel temperature for one array.
    Wind at panel height (log law):  u = u10·ln(h/z0)/ln(10/z0)
    Panel temperature (Faiman):      Tc = Ta + G_POA/(U0 + U1·u)
    DC power:                        Pdc = P·(G_POA/1000)·[1 + gamma(Tc - 25)]·(1 - losses)
    AC power (inverter limit):       Pac = min(η·Pdc, P/(DC/AC ratio))"""
    sunlight = poa["beam"] * sunVisible + poa["sky"] * skyView + poa["ground"]
    wind = weather["ws10"].values * np.log(panel["height"] / panel["roughness"]) / np.log(10 / panel["roughness"])
    cellTemp = weather["t_air"].values + sunlight / (panel["u0"] + panel["u1"] * wind)
    dcPower = np.clip(arrayMw * sunlight / 1000 * (1 + inputs["tempCoeff"] * (cellTemp - 25))
                      * (1 - inputs["systemLosses"]), 0, None)
    acPower = np.minimum(inputs["inverterEff"] * dcPower, arrayMw / inputs["dcAcRatio"])
    return pd.DataFrame({"time": weather["time"].array, "sunlight": sunlight, "cellTemp": cellTemp, "acPower": acPower})

def energySummary(hourly, arrayMw, nPanels):
    energy = hourly["acPower"].sum()                                   # Eq. 1: MWh/yr (1-hour steps)
    return {"energyMwh": energy,
                "capacityFactor": energy / (arrayMw * 8760),               # DC basis
                "kwhPerPanel": energy * 1000 / nPanels,
                "cellTemp": np.average(hourly["cellTemp"], weights=hourly["sunlight"] + 1e-9),
                "monthlyGwh": hourly.groupby(pd.DatetimeIndex(hourly["time"]).month)["acPower"].sum().values / 1000}

def estimatedLoad(timesUtc, annualMwh):
    """Estimated LPEA hourly load (real hourly data not yet available): monthly and daily shapes
    (winter-peaking mountain utility), scaled so the year sums to LPEA's annual sales."""
    monthShape = np.array([1.15, 1.08, 1.00, 0.92, 0.88, 0.95, 1.05, 1.02, 0.92, 0.93, 1.03, 1.15])
    hourShape = np.array([0.80, 0.77, 0.76, 0.76, 0.78, 0.85, 0.95, 1.04, 1.05, 1.02, 1.00, 0.98,
                          0.97, 0.96, 0.96, 0.98, 1.03, 1.12, 1.20, 1.21, 1.16, 1.06, 0.95, 0.86])
    local = pd.DatetimeIndex(timesUtc).tz_convert("America/Denver")
    weight = monthShape[local.month - 1] * hourShape[local.hour]
    return annualMwh * weight / weight.sum()

#%% Determining evaporation savings...with daily Penman equation
def penman(airTemp, humidity, wind2m, pressureKpa, solarMj, longwaveMj, albedo):
    """Open-water evaporation (mm/day):
    E = [Δ·Rn + gamma·6.43(1 + 0.536·u2)(es - ea)] / [λ(Δ + gamma)],  Rn = (1-alpha)Rs + L↓ - εsigmaT⁴"""
    satPressure = 0.6108 * np.exp(17.27 * airTemp / (airTemp + 237.3))                # kPa
    vapourPressure = satPressure * humidity / 100
    slope = 4098 * satPressure / (airTemp + 237.3) ** 2                                 # kPa/°C
    psychrometric = 0.000665 * pressureKpa                                              # kPa/°C
    latentHeat = 2.501 - 0.002361 * airTemp                                             # MJ/kg
    netRadiation = (1 - albedo) * solarMj + longwaveMj - 0.97 * 4.903e-9 * (airTemp + 273.15) ** 4
    windTerm = psychrometric * 6.43 * (1 + 0.536 * wind2m) * (satPressure - vapourPressure)
    evaporation = (slope * netRadiation + windTerm) / (latentHeat * (slope + psychrometric))
    return np.clip(evaporation, 0, None)

def evaporationSaved(weather, inputs, arrayAcres):
    """Evaporation with and without the array. Under the panels the same weather is changed:
    panels block a share of sunlight (and replace that much sky with the panel underside at air
    temperature), wind slows, and floats cover part of the water."""
    local = weather.set_index("time").tz_convert("America/Denver")
    daily = pd.DataFrame({
        "airTemp": local["t_air"].resample("D").mean(), "humidity": local["rh"].resample("D").mean(),
        "wind10m": local["ws10"].resample("D").mean(), "pressureKpa": local["pressure"].resample("D").mean() / 1000,
        "solarMj": local["ghi"].resample("D").sum() * 3600 / 1e6,          # W/m² hours -> MJ/m²/day
        "longwaveMj": local["lw_down"].resample("D").sum() * 3600 / 1e6,
    }).dropna()
    roughness = inputs["waterRoughness"]
    wind2m = daily.wind10m * np.log(2 / roughness) / np.log(10 / roughness)
    shadeShare = min(1.0, inputs["fpvPowerDensity"] / (1000 * inputs["panelEfficiency"])
                     * np.cos(np.radians(inputs["fpvTilt"])))           # panel area seen from the water
    panelLongwave = 4.903e-9 * (daily.airTemp + 273.15) ** 4
    openWater = penman(daily.airTemp, daily.humidity, wind2m, daily.pressureKpa, daily.solarMj,
                       daily.longwaveMj, inputs["waterAlbedo"])
    underArray = (1 - inputs["floatCover"]) * penman(
        daily.airTemp, daily.humidity, inputs["windReduction"] * wind2m, daily.pressureKpa,
        (1 - shadeShare) * daily.solarMj, (1 - shadeShare) * daily.longwaveMj + shadeShare * panelLongwave,
        inputs["waterAlbedo"])
    openFt, underFt = openWater.sum() / MM_PER_FT, underArray.sum() / MM_PER_FT
    reduction = 1 - underFt / openFt
    return {"openFtPerYr": openFt, "underFtPerYr": underFt, "reduction": reduction,
                "waterSavedAf": arrayAcres * openFt * reduction}                # Eq. 6: V = A·ER·R

#%% Economics...
def lcoe(capitalCost, omPerYear, energyMwh, inputs):
    """Eqs. 3-4: LCOE = [C + Σ O&M/(1+r)^t] / Σ E(1−d)^(t−1)/(1+r)^t  ($/MWh)."""
    years = np.arange(1, inputs["lifeYears"] + 1)
    discount = (1 + inputs["discountRate"]) ** -years
    energyPv = (energyMwh * (1 - inputs["degradation"]) ** (years - 1) * discount).sum()
    return (capitalCost + (omPerYear * discount).sum()) / energyPv, energyPv, discount.sum()

def lcoeClosedForm(capitalCost, omPerYear, energyMwh, inputs):
    """Same LCOE from the geometric-series formulas (verification check)."""
    r, d, n = inputs["discountRate"], inputs["degradation"], inputs["lifeYears"]
    ratio = (1 - d) / (1 + r)
    omPv = omPerYear * (1 - (1 + r) ** -n) / r
    energyPv = energyMwh / (1 + r) * (1 - ratio ** n) / (1 - ratio)
    return (capitalCost + omPv) / energyPv

#%% Model run...
def scaleSunlight(weather, factor):
    if factor == 1.0:
        return weather
    scaled = weather.copy()
    scaled[["ghi", "dni", "dhi"]] *= factor
    return scaled

def runModel(inputs):
    lakeWeather = getTmy("lake", *LAKE_LATLON)
    landWeather = getTmy("ignacio", *IGNACIO_LATLON)
    lakeSun = scaleSunlight(lakeWeather, inputs["resourceScale"])
    landSun = scaleSunlight(landWeather, inputs["resourceScale"])

    # --- Sizing: panels needed to reach the desired size, and the water area they cover
    nPanels = int(np.ceil(inputs["arraySizeMw"] * 1e6 / inputs["panelWatts"] - 1e-9))
    arrayMw = nPanels * inputs["panelWatts"] / 1e6
    arrayAcres = arrayMw * 1e6 / inputs["fpvPowerDensity"] / M2_PER_ACRE
    lake = getLakePolygon()
    lakeAcres = lake.area / M2_PER_ACRE

    # --- Placement and terrain shading of the floating array
    cellX, cellY, horizon, cellM = lakeHorizons(lake)
    placement = placeArray(lake, cellX, cellY, cellM ** 2 / M2_PER_ACRE, arrayAcres, inputs)
    cells = placement["footprint"]
    sun = solarPosition(lakeSun["time"], *LAKE_LATLON)
    visible = (sun["elevation"] > horizonAt(horizon[cells], sun["azimuth"])) & (sun["elevation"] > 0)
    sunVisible = visible.mean(axis=0)                                   # share of array cells in sun, per hour
    skyView = float(np.mean(np.cos(np.radians(horizon[cells])) ** 2))   # share of sky not blocked by terrain

    # --- Floating array, hourly
    fpvPoa = planeOfArray(lakeSun, sun, inputs["fpvTilt"], inputs["fpvAzimuth"],
                          inputs["waterAlbedo"], inputs["fpvGcr"])
    waterPanel = {"u0": inputs["fpvU0"], "u1": inputs["fpvU1"],
                      "height": inputs["fpvHeight"], "roughness": inputs["waterRoughness"]}
    landPanel = {"u0": inputs["landU0"], "u1": inputs["landU1"],
                     "height": inputs["landHeight"], "roughness": inputs["landRoughness"]}
    fpvHourly = hourlyPower(lakeSun, fpvPoa, waterPanel, arrayMw, inputs, sunVisible, skyView)
    fpvLandCooled = hourlyPower(lakeSun, fpvPoa, landPanel, arrayMw, inputs, sunVisible, skyView)
    coolingGain = fpvHourly["acPower"].sum() / fpvLandCooled["acPower"].sum() - 1

    # --- Land array, hourly (Ignacio weather, no terrain shading)
    landSunPos = solarPosition(landSun["time"], *IGNACIO_LATLON)
    if inputs["landMount"] == "tracker":
        tilt, surfaceAz = trackerAngles(landSunPos["zenith"], landSunPos["azimuth"],
                                        inputs["trackerMaxAngle"], inputs["trackerGcr"])
        landPoa = planeOfArray(landSun, landSunPos, tilt, surfaceAz, inputs["landAlbedo"])
        landDensity = inputs["trackerPowerDensity"]
    else:
        landPoa = planeOfArray(landSun, landSunPos, inputs["landTilt"], 180.0, inputs["landAlbedo"], inputs["landGcr"])
        landDensity = inputs["fixedPowerDensity"]
    landHourly = hourlyPower(landSun, landPoa, landPanel, arrayMw, inputs)

    fpv, land = energySummary(fpvHourly, arrayMw, nPanels), energySummary(landHourly, arrayMw, nPanels)

    # --- Operating strategy: PV is used first; any shortfall is still purchased (no storage)
    load = estimatedLoad(lakeSun["time"], inputs["lpeaSalesMwh"])
    for result, hourly in ((fpv, fpvHourly), (land, landHourly)):
        result["shareUsed"] = np.minimum(hourly["acPower"].values, load).sum() / hourly["acPower"].sum()
        result["lpeaOffset"] = result["energyMwh"] / inputs["lpeaSalesMwh"]          # Eq. 2
        result["co2Tonnes"] = result["energyMwh"] * inputs["emissionFactor"]         # Eq. 5

    # --- Costs and LCOE
    fpv["capitalCost"] = nPanels * inputs["fpvCostPerPanel"] + placement["routeCost"]
    land["capitalCost"] = nPanels * inputs["landCostPerPanel"]
    fpv["omPerYear"] = inputs["fpvOmPerKw"] * arrayMw * 1000
    land["omPerYear"] = inputs["landOmPerKw"] * arrayMw * 1000
    for result in (fpv, land):
        result["lcoe"], result["energyPv"], result["discountSum"] = lcoe(
            result["capitalCost"], result["omPerYear"], result["energyMwh"], inputs)

    # --- Evaporation (unscaled weather: the low-sunlight case is a solar-data check only)
    evaporation = evaporationSaved(lakeWeather, inputs, arrayAcres)
    reclamation = getReclamationEvaporation()
    reclamation.index = pd.to_datetime(reclamation.index)
    yearly = reclamation.groupby(reclamation.index.year).agg(["sum", "count"])
    yearly = yearly[(yearly["count"] >= 360) & (yearly.index >= 2012)]          # full years only
    evaporation["reclamationFtPerYr"] = (yearly["sum"] / lakeAcres).mean()
    evaporation["waterSavedReclamationAf"] = arrayAcres * evaporation["reclamationFtPerYr"] * evaporation["reduction"]

    # --- Why one array is cheaper: split the LCOE gap into an energy part and a cost part
    lcoeFpvCostLandEnergy = (fpv["capitalCost"] + fpv["omPerYear"] * fpv["discountSum"]) / land["energyPv"]
    lcoeGap = fpv["lcoe"] - land["lcoe"]
    breakEvenWaterValue = lcoeGap * fpv["energyPv"] / (evaporation["waterSavedAf"] * fpv["discountSum"])

    terrainLoss = 1 - (fpvPoa["beam"] * sunVisible).sum() / fpvPoa["beam"].sum()
    return {"nPanels": nPanels, "arrayMw": arrayMw, "arrayAcres": arrayAcres, "lakeAcres": lakeAcres,
                "landAcres": arrayMw * 1e6 / landDensity / M2_PER_ACRE, "placement": placement, "terrainLoss": terrainLoss,
                "coolingGain": coolingGain, "fpv": fpv, "land": land, "evaporation": evaporation, "lcoeGap": lcoeGap,
                "gapFromEnergy": fpv["lcoe"] - lcoeFpvCostLandEnergy, "gapFromCost": lcoeFpvCostLandEnergy - land["lcoe"],
                "breakEvenWaterValue": breakEvenWaterValue, "peakLoadRatio": fpvHourly["acPower"].max() / load.mean(),
                "lakeSunlight": lakeWeather["ghi"].sum() / 1000, "landSunlight": landWeather["ghi"].sum() / 1000}

#%% Verification checks...
def checkAgainstPvwatts():
    """V1a: run this model on the same NSRDB weather PVWatts used, with PVWatts' settings
    (12° tilt, 14 % losses, DC/AC 1.2, γ = −0.35 %/°C, albedo 0.2). Accept ±5 %."""
    lat, lon = LAKE_LATLON
    data = getPvwattsWeather(lat, lon)
    order = np.argsort((np.arange(8760) + 7) % 8760)                   # local standard time -> UTC
    times = pd.Timestamp("2023-01-01", tz="UTC") + pd.to_timedelta(np.sort((np.arange(8760) + 7) % 8760), unit="h")
    weather = pd.DataFrame({"time": times, "dni": data.dni.values[order], "dhi": data.dhi.values[order],
                                "t_air": data.t_air.values[order], "ws10": data.ws.values[order]})
    sun = solarPosition(weather["time"], lat, lon, offsetMinutes=30)    # NSRDB values are mid-hour
    weather["ghi"] = weather.dni * np.clip(np.cos(np.radians(sun["zenith"])), 0, None) + weather.dhi
    settings = dict(INPUTS, tempCoeff=-0.0035, dcAcRatio=1.2)
    poa = planeOfArray(weather, sun, 12, 180, 0.2, gcr=0.4)
    panel = {"u0": 25.0, "u1": 6.84, "height": 10.0, "roughness": 0.03}        # wind used as given
    hourly = hourlyPower(weather, poa, panel, 0.001, settings)
    sunlightDiff = hourly["sunlight"].sum() / data.poa_pvwatts.sum() - 1
    energyDiff = hourly["acPower"].sum() * 1e6 / data.ac_pvwatts_w.sum() - 1
    return energyDiff, sunlightDiff

def checkHandCalculation(tilt=12.0, albedo=0.06):
    """V1b: monthly Liu–Jordan hand calculation of sunlight on the panel (Duffie & Beckman §2.19)
    vs the hourly model. Accept ±5 %."""
    lat, lon = LAKE_LATLON
    weather = getTmy("lake", lat, lon)
    days = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
    typicalDay = np.array([17, 47, 75, 105, 135, 162, 198, 228, 258, 288, 318, 344])      # D&B Table 1.6.1
    localMonth = pd.DatetimeIndex(weather["time"]).tz_convert("America/Denver").month
    dailyGhi = weather["ghi"].groupby(localMonth).sum().values / 1000 / days               # kWh/m²/day
    phi, beta = np.radians(lat), np.radians(tilt)
    decl = np.radians(23.45 * np.sin(np.radians(360 * (284 + typicalDay) / 365)))
    sunset = np.arccos(-np.tan(phi) * np.tan(decl))
    extraterrestrial = 24 * 3600 * 1367 / np.pi * (1 + 0.033 * np.cos(np.radians(360 * typicalDay / 365))) * (
        np.cos(phi) * np.cos(decl) * np.sin(sunset) + sunset * np.sin(phi) * np.sin(decl)) / 3.6e6
    clearness = dailyGhi / extraterrestrial
    diffuseShare = np.where(np.degrees(sunset) <= 81.4,                                    # Erbs correlation
                            1.391 - 3.560 * clearness + 4.189 * clearness ** 2 - 2.137 * clearness ** 3,
                            1.311 - 3.022 * clearness + 3.427 * clearness ** 2 - 1.821 * clearness ** 3)
    tiltedSunset = np.minimum(sunset, np.arccos(-np.tan(phi - beta) * np.tan(decl)))
    beamTilted = np.cos(phi - beta) * np.cos(decl) * np.sin(tiltedSunset) + tiltedSunset * np.sin(phi - beta) * np.sin(decl)
    beamFlat = np.cos(phi) * np.cos(decl) * np.sin(sunset) + sunset * np.sin(phi) * np.sin(decl)
    beamRatio = beamTilted / beamFlat                                                       # R_b, D&B eq. 2.19.3
    handPoa = dailyGhi * ((1 - diffuseShare) * beamRatio + diffuseShare * (1 + np.cos(beta)) / 2
                          + albedo * (1 - np.cos(beta)) / 2)
    sun = solarPosition(weather["time"], lat, lon)                     # hourly model, same simple optics
    cosTheta = np.clip(np.where(sun["elevation"] > 0, cosIncidence(sun["zenith"], sun["azimuth"], tilt, 180), 0), 0, 1)
    hourlyPoa = (weather.dni * cosTheta + weather.dhi * (1 + np.cos(beta)) / 2
                 + weather.ghi * albedo * (1 - np.cos(beta)) / 2)
    return (handPoa * days).sum() / (hourlyPoa.sum() / 1000) - 1

def checkMeasuredSunlight():
    """V2: typical-year sunlight vs CoAgMET Durango measurements (2019-2025). Beyond ±5 %, carry a low-sunlight case."""
    measured = getMeasuredSunlight().dropna()
    measured = measured[measured.index.year >= 2019]
    days = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
    measuredYear = (measured.groupby(measured.index.month).mean() * 24 / 1000).values @ days   # kWh/m²/yr
    typicalYear = getTmy("lake", *LAKE_LATLON)["ghi"].sum() / 1000
    return typicalYear / measuredYear - 1, measuredYear / typicalYear

#%% Printing report...
def main():
    r = runModel(INPUTS)
    fpv, land, ev, pl = r["fpv"], r["land"], r["evaporation"], r["placement"]
    print("LAKE NIGHTHORSE FLOATING PV — MODEL RESULTS (year 1)\n")
    print(f"Array: {r['nPanels']:,} panels x {INPUTS['panelWatts']:.0f} W = {r['arrayMw']:.2f} MWdc")
    print(f"Floating area: {r['arrayAcres']:.0f} acres ({r['arrayAcres'] / r['lakeAcres']:.0%} of the "
          f"{r['lakeAcres']:,.0f}-acre lake); land area: {r['landAcres']:.0f} acres")
    print(f"Terrain shading loss at this position: {r['terrainLoss']:.2%} of direct sunlight")
    print(f"Export route: {pl['cableKm']:.2f} km cable + {pl['tieMi']:.2f} mi tie line "
          f"= ${pl['routeCost'] / 1e6:.2f}M\n")

    rows = [("Annual energy (GWh/yr)", fpv["energyMwh"] / 1000, land["energyMwh"] / 1000, "{:.1f}"),
            ("Capacity factor, DC basis (%)", 100 * fpv["capacityFactor"], 100 * land["capacityFactor"], "{:.1f}"),
            ("Energy per panel (kWh/yr)", fpv["kwhPerPanel"], land["kwhPerPanel"], "{:,.0f}"),
            ("Panel temperature, sunlight-weighted (°C)", fpv["cellTemp"], land["cellTemp"], "{:.1f}"),
            ("Share of LPEA sales offset (%)", 100 * fpv["lpeaOffset"], 100 * land["lpeaOffset"], "{:.1f}"),
            ("Share of output used by LPEA load (%)", 100 * fpv["shareUsed"], 100 * land["shareUsed"], "{:.0f}"),
            ("Installed cost ($M)", fpv["capitalCost"] / 1e6, land["capitalCost"] / 1e6, "{:.1f}"),
            ("LCOE, 25-yr ($/MWh)", fpv["lcoe"], land["lcoe"], "{:.1f}"),
            ("CO2 avoided (t/yr)", fpv["co2Tonnes"], land["co2Tonnes"], "{:,.0f}")]
    print(f"{'Output':44s}{'Floating':>12s}{'Land':>12s}")
    for label, a, b, fmt in rows:
        print(f"{label:44s}{fmt.format(a):>12s}{fmt.format(b):>12s}")
    print(f"\nMonthly floating energy (GWh): {np.round(fpv['monthlyGwh'], 1).tolist()}")
    print(f"Water-cooling energy gain: {r['coolingGain']:+.1%}")
    print(f"Sunlight: lake {r['lakeSunlight']:,.0f}, Ignacio {r['landSunlight']:,.0f} kWh/m²/yr; "
          f"peak FPV output / average load = {r['peakLoadRatio']:.2f}")
    print(f"LCOE gap ${r['lcoeGap']:.1f}/MWh = ${r['gapFromEnergy']:.1f} (less energy) "
          f"+ ${r['gapFromCost']:.1f} (higher cost)")
    print(f"Purchase cost to beat: ${INPUTS['purchaseCost']:.0f}/MWh")

    print(f"\nEvaporation: open water {ev['openFtPerYr']:.2f} ft/yr, under array {ev['underFtPerYr']:.2f} ft/yr "
          f"(R = {ev['reduction']:.0%})")
    print(f"Water saved: {ev['waterSavedAf']:,.0f} acre-ft/yr (Reclamation rate {ev['reclamationFtPerYr']:.2f} ft/yr "
          f"-> {ev['waterSavedReclamationAf']:,.0f} acre-ft/yr)")
    print(f"Water value needed to close the cost gap: ${r['breakEvenWaterValue']:,.0f}/acre-ft")

    print("\nVERIFICATION")
    energyDiff, sunlightDiff = checkAgainstPvwatts()
    print(f"V1a PVWatts, same weather:      energy {energyDiff:+.2%}, panel sunlight {sunlightDiff:+.2%}  (accept ±5%)")
    print(f"V1b Liu-Jordan hand calc:       {checkHandCalculation():+.2%}  (accept ±5%)")
    measuredDiff, lowFactor = checkMeasuredSunlight()
    lowCase = runModel(dict(INPUTS, resourceScale=lowFactor))
    print(f"V2  Measured sunlight (CoAgMET): typical year {measuredDiff:+.1%}; low-sunlight case "
          f"(x{lowFactor:.3f}) LCOE ${lowCase['fpv']['lcoe']:.1f} floating / ${lowCase['land']['lcoe']:.1f} land")
    closedForm = lcoeClosedForm(fpv["capitalCost"], fpv["omPerYear"], fpv["energyMwh"], INPUTS)
    print(f"V3  LCOE closed form:           {fpv['lcoe'] / closedForm - 1:+.1e}  (accept ±0.1%)")
    landAcFactor = land["energyMwh"] / (r["arrayMw"] / INPUTS["dcAcRatio"] * 8760)
    print(f"V4  Land AC capacity factor:    {landAcFactor:.1%} vs 26.3% U.S. average [5]")

    premium = runModel(dict(INPUTS, fpvCostPerPanel=1.25 * INPUTS["landCostPerPanel"]))
    print(f"\nUncertainty: with the plan's 25% FPV cost premium, floating LCOE = ${premium['fpv']['lcoe']:.1f}/MWh")


if __name__ == "__main__":
    main()