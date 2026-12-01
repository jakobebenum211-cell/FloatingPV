"""Data acquisition and on-disk caching.

Every external dataset the model uses is fetched here, once, and cached under
``data/``. After the first run the model works offline. Each loader returns plain
numpy / pandas / shapely objects so the calculation modules never touch the network.

Sources
-------
* PVGIS 5.2 TMY (JRC): hourly GHI, DNI, DHI, air temperature, RH, 10 m wind,
  downwelling long-wave, pressure. Radiation from PVGIS-NSRDB, meteorology ERA5.
  Requested with ``usehorizon=0`` so terrain shading is applied by *this* model.
* USGS 3DEP elevation ImageServer: bare-earth DEM (1 m LiDAR where available,
  CO_Southwest_NRCS_2018) resampled to the requested grid.
* USGS NHD (National Map) waterbody layer: Lake Nighthorse shoreline polygon.
* U.S. Bureau of Reclamation RISE item 506: daily Lake Nighthorse evaporation (acre-ft).
* CoAgMET station DRG01 (Durango): measured daily solar radiation (verification V2).
* NLR (formerly NREL) PVWatts v8 API: independent energy estimate (verification V1).
"""
from __future__ import annotations

import io
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from pyproj import Transformer
from shapely.geometry import shape, mapping
from shapely.ops import transform as shp_transform

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR.mkdir(exist_ok=True)

UTM_EPSG = 26913  # NAD83 / UTM zone 13N (metres)
_to_utm = Transformer.from_crs(4326, UTM_EPSG, always_xy=True)
_to_ll = Transformer.from_crs(UTM_EPSG, 4326, always_xy=True)
HEADERS = {"User-Agent": "ENGR410-FPV-feasibility-model/1.0"}


def lonlat_to_utm(lon, lat):
    return _to_utm.transform(lon, lat)


def utm_to_lonlat(x, y):
    return _to_ll.transform(x, y)


# --------------------------------------------------------------------------- TMY
def get_tmy(lat: float, lon: float, name: str) -> pd.DataFrame:
    """Hourly typical meteorological year (8760 rows), UTC timestamps mapped to 2023."""
    path = DATA_DIR / f"tmy_{name}.csv"
    if not path.exists():
        url = "https://re.jrc.ec.europa.eu/api/v5_2/tmy"
        r = requests.get(url, params=dict(lat=lat, lon=lon, usehorizon=0, outputformat="json"),
                         headers=HEADERS, timeout=120)
        r.raise_for_status()
        d = r.json()
        df = pd.DataFrame(d["outputs"]["tmy_hourly"])
        df = df.rename(columns={"time(UTC)": "time", "T2m": "t_air", "RH": "rh", "G(h)": "ghi",
                                "Gb(n)": "dni", "Gd(h)": "dhi", "IR(h)": "lw_down",
                                "WS10m": "ws10", "WD10m": "wd10", "SP": "pressure"})
        # TMY months come from different years: re-stamp onto one non-leap year.
        t = pd.to_datetime(df["time"], format="%Y%m%d:%H%M")
        df["time"] = pd.to_datetime(dict(year=2023, month=t.dt.month, day=t.dt.day, hour=t.dt.hour))
        df = df.sort_values("time").reset_index(drop=True)
        meta = d["inputs"]
        df.attrs["meta"] = meta
        df.to_csv(path, index=False)
        (DATA_DIR / f"tmy_{name}_meta.json").write_text(json.dumps(meta, indent=1))
    df = pd.read_csv(path, parse_dates=["time"])
    df["time"] = df["time"].dt.tz_localize("UTC")
    return df


# --------------------------------------------------------------------------- DEM
def get_dem(name: str, cx: float, cy: float, half_width_m: float, res_m: float):
    """Square DEM centred on UTM (cx, cy). Returns (z[m] array, x0, y0_top, res).

    Row 0 is the northern edge; pixel (i, j) centre = (x0 + (j+0.5)res, y0_top - (i+0.5)res).
    """
    npy, js = DATA_DIR / f"dem_{name}.npy", DATA_DIR / f"dem_{name}.json"
    if not npy.exists():
        import tifffile
        n = int(round(2 * half_width_m / res_m))
        xmin, ymin = cx - half_width_m, cy - half_width_m
        xmax, ymax = xmin + n * res_m, ymin + n * res_m
        url = "https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer/exportImage"
        tile = 1200  # the service rejects very large single requests, so fetch in tiles
        z = np.full((n, n), np.nan, dtype=np.float32)
        for r0 in range(0, n, tile):
            for c0 in range(0, n, tile):
                nr, nc = min(tile, n - r0), min(tile, n - c0)
                tx0, ty1 = xmin + c0 * res_m, ymax - r0 * res_m
                params = dict(bbox=f"{tx0},{ty1 - nr * res_m},{tx0 + nc * res_m},{ty1}", bboxSR=UTM_EPSG,
                              imageSR=UTM_EPSG, size=f"{nc},{nr}", format="tiff", pixelType="F32",
                              interpolation="RSP_BilinearInterpolation", noData=-9999, f="image")
                r = requests.get(url, params=params, headers=HEADERS, timeout=600)
                r.raise_for_status()
                z[r0:r0 + nr, c0:c0 + nc] = tifffile.imread(io.BytesIO(r.content)).astype(np.float32)
        z[z < -1000] = np.nan
        np.save(npy, z)
        js.write_text(json.dumps(dict(x0=xmin, y0_top=ymax, res=res_m, source=url, tile_px=tile)))
    z = np.load(npy)
    m = json.loads(js.read_text())
    return z, m["x0"], m["y0_top"], m["res"]


# --------------------------------------------------------------------------- Lake
def get_lake_polygon():
    """Lake Nighthorse shoreline (NHD reservoir polygon) in UTM metres."""
    path = DATA_DIR / "lake_nighthorse_nhd.geojson"
    if not path.exists():
        url = "https://hydro.nationalmap.gov/arcgis/rest/services/nhd/MapServer/12/query"
        params = dict(geometry="-107.97,37.20,-107.87,37.27", geometryType="esriGeometryEnvelope",
                      inSR=4326, spatialRel="esriSpatialRelIntersects", outFields="*",
                      returnGeometry="true", outSR=4326, f="geojson")
        r = requests.get(url, params=params, headers=HEADERS, timeout=120)
        r.raise_for_status()
        feats = r.json()["features"]
        lake = max(feats, key=lambda f: f["properties"].get("AREASQKM") or 0)
        path.write_text(json.dumps(lake))
    lake = json.loads(path.read_text())
    geom_ll = shape(lake["geometry"])
    geom = shp_transform(lambda x, y, z=None: _to_utm.transform(x, y), geom_ll)
    if geom.geom_type == "MultiPolygon":
        geom = max(geom.geoms, key=lambda g: g.area)
    return geom


# --------------------------------------------------------------------------- RISE
def get_rise_evaporation() -> pd.Series:
    """Daily Lake Nighthorse evaporation, acre-ft/day (Reclamation RISE item 506)."""
    path = DATA_DIR / "rise_506_evaporation.csv"
    if not path.exists():
        rows, page = [], 1
        while True:
            r = requests.get("https://data.usbr.gov/rise/api/result",
                             params={"itemId": 506, "itemsPerPage": 1000, "page": page,
                                     "order[dateTime]": "ASC"},
                             headers={**HEADERS, "Accept": "application/vnd.api+json"}, timeout=120)
            r.raise_for_status()
            d = r.json()
            rows += [(a["attributes"]["dateTime"], a["attributes"]["result"]) for a in d["data"]]
            if page * 1000 >= d["meta"]["totalItems"]:
                break
            page += 1
        df = pd.DataFrame(rows, columns=["date", "evap_af"])
        df["date"] = pd.to_datetime(df["date"], utc=True).dt.tz_convert("America/Denver").dt.date
        df.to_csv(path, index=False)
    df = pd.read_csv(path, parse_dates=["date"])
    return df.groupby("date")["evap_af"].sum()


# --------------------------------------------------------------------------- CoAgMET
def get_coagmet_solar(start="2012-01-01", end="2025-12-31") -> pd.Series:
    """Measured daily-mean global horizontal irradiance at CoAgMET DRG01 (W/m^2)."""
    path = DATA_DIR / "coagmet_drg01_daily.csv"
    if not path.exists():
        r = requests.get("https://coagmet.colostate.edu/data/daily/drg01.csv",
                         params=dict(**{"from": start, "to": end}, header="yes", units="m"),
                         headers=HEADERS, timeout=180)
        r.raise_for_status()
        path.write_text(r.text)
    df = pd.read_csv(path, skiprows=[1])
    s = pd.Series(df["Solar Rad"].values, index=pd.to_datetime(df["Date"], format="%m/%d/%Y"))
    return s.where(s > -900)


# --------------------------------------------------------------------------- NSRDB via PVWatts
def get_nsrdb_tmy(lat: float, lon: float) -> pd.DataFrame:
    """NSRDB PSM3 tmy-2020 hourly DNI/DHI/T/wind as served inside PVWatts v8 hourly output.

    Rows are local standard time hours (UTC-7) 0..8759. Used as the alternative
    weather dataset and for verification V1 (same weather as PVWatts).
    """
    path = DATA_DIR / f"nsrdb_tmy2020_{lat:.3f}_{lon:.3f}.csv"
    if not path.exists():
        args = dict(lat=lat, lon=lon, system_capacity=1, module_type=1, losses=14, array_type=0,
                    tilt=12, azimuth=180, timeframe="hourly", dataset="nsrdb",
                    api_key=os.environ.get("NLR_API_KEY", "DEMO_KEY"))
        r = requests.get("https://developer.nlr.gov/api/pvwatts/v8.json", params=args,
                         headers=HEADERS, timeout=120)
        r.raise_for_status()
        o = r.json()["outputs"]
        pd.DataFrame(dict(dni=o["dn"], dhi=o["df"], t_air=o["tamb"], ws=o["wspd"],
                          poa_pvwatts=o["poa"], ac_pvwatts_w=o["ac"])).to_csv(path, index=False)
    return pd.read_csv(path)


# --------------------------------------------------------------------------- PVWatts
def get_pvwatts(lat, lon, tilt, azimuth, array_type, losses, dc_ac_ratio, inv_eff, gcr,
                module_type=1, albedo=None) -> dict:
    """NLR PVWatts v8 result for a 1 kWdc system (cached by arguments).

    Uses env var NLR_API_KEY if set, otherwise the rate-limited DEMO_KEY.
    """
    args = dict(lat=lat, lon=lon, system_capacity=1, module_type=module_type, losses=losses,
                array_type=array_type, tilt=tilt, azimuth=azimuth, dc_ac_ratio=dc_ac_ratio,
                inv_eff=inv_eff, gcr=gcr, timeframe="monthly", dataset="nsrdb")
    if albedo is not None:
        args["albedo"] = albedo
    key = "_".join(f"{k}{v}" for k, v in sorted(args.items()))
    cache = DATA_DIR / "pvwatts_cache.json"
    store = json.loads(cache.read_text()) if cache.exists() else {}
    if key not in store:
        r = requests.get("https://developer.nlr.gov/api/pvwatts/v8.json",
                         params=dict(api_key=os.environ.get("NLR_API_KEY", "DEMO_KEY"), **args),
                         headers=HEADERS, timeout=60)
        r.raise_for_status()
        d = r.json()
        if d.get("errors"):
            raise RuntimeError(d["errors"])
        store[key] = dict(outputs=d["outputs"], station=d["station_info"], inputs=args)
        cache.write_text(json.dumps(store, indent=1))
    return store[key]
