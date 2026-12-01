"""Terrain horizon shading over Lake Nighthorse from the USGS 3DEP (LiDAR) DEM.

For every grid cell on the lake the horizon elevation angle h(az) is found by
marching rays outward over the DEM in N_AZ directions:

    h(az) = max_d atan( (z(d) - c(d) - z_obs) / d ),   c(d) = (1 - k) d^2 / (2 R_E)

where c(d) is the earth-curvature drop corrected for atmospheric refraction
(k = 0.13). A near-field 10 m DEM (36 x 36 km, from the 1 m LiDAR) is used within its extent
and a 100 m far-field DEM (200 x 200 km) out to 90 km, which captures the La Plata
Mountains and the San Juan peaks. From h(az):

* beam visibility: sun visible when solar elevation > h(sun azimuth)
* sky-view factor for isotropic diffuse: SVF = mean_az cos^2 h(az)
"""
from __future__ import annotations

import json

import numpy as np
from scipy.ndimage import map_coordinates
from shapely import contains_xy

from . import data

N_AZ = 72                    # 5 deg azimuth bins
AZ = np.arange(N_AZ) * 360.0 / N_AZ
R_EARTH, K_REFR = 6.371e6, 0.13
NEAR = dict(name="near18k", cx=241100, cy=4123900, half=18000, res=10)
FAR = dict(name="far100k", cx=241100, cy=4123900, half=100000, res=100)


def _sampler(dem):
    z, x0, y0, res = dem
    def sample(x, y):
        col = (x - x0) / res - 0.5
        row = (y0 - y) / res - 0.5
        inside = (col >= 0) & (col <= z.shape[1] - 1) & (row >= 0) & (row <= z.shape[0] - 1)
        out = map_coordinates(z, [row.ravel(), col.ravel()], order=1, mode="nearest").reshape(x.shape)
        return out, inside
    return sample


def lake_grid(cell_m: float = 40.0):
    """Cell centres (x, y) inside the lake polygon on a regular UTM grid."""
    lake = data.get_lake_polygon()
    xmin, ymin, xmax, ymax = lake.bounds
    xs = np.arange(np.floor(xmin / cell_m) * cell_m + cell_m / 2, xmax, cell_m)
    ys = np.arange(np.floor(ymin / cell_m) * cell_m + cell_m / 2, ymax, cell_m)
    X, Y = np.meshgrid(xs, ys)
    m = contains_xy(lake, X, Y)
    return X[m], Y[m], lake


def horizon_profiles(x, y, z_obs, max_dist=90000.0, d0=10.0, growth=1.035):
    """Horizon elevation angle (deg) for points (x, y) at observer elevation z_obs. Shape (n, N_AZ)."""
    near = _sampler(data.get_dem(NEAR["name"], NEAR["cx"], NEAR["cy"], NEAR["half"], NEAR["res"]))
    far = _sampler(data.get_dem(FAR["name"], FAR["cx"], FAR["cy"], FAR["half"], FAR["res"]))
    k = int(np.ceil(np.log(max_dist / d0) / np.log(growth))) + 1
    d = d0 * growth ** np.arange(k)
    drop = (1 - K_REFR) * d ** 2 / (2 * R_EARTH)
    x, y = np.atleast_1d(x).astype(float), np.atleast_1d(y).astype(float)
    hz = np.full((x.size, N_AZ), -90.0, dtype=np.float32)
    for i, az in enumerate(AZ):
        sx, sy = np.sin(np.radians(az)), np.cos(np.radians(az))
        px = x[:, None] + d[None, :] * sx
        py = y[:, None] + d[None, :] * sy
        zn, inn = near(px, py)
        zf, _ = far(px, py)
        zz = np.where(inn, zn, zf)
        ang = np.degrees(np.arctan2(zz - drop[None, :] - z_obs, d[None, :]))
        hz[:, i] = ang.max(axis=1)
    return np.maximum(hz, 0.0)  # a horizon below 0 deg is treated as flat


def sky_view_factor(hz):
    """Isotropic sky-view factor for a horizontal surface: mean cos^2(h)."""
    return np.mean(np.cos(np.radians(hz)) ** 2, axis=-1)


def horizon_at(hz, sun_az):
    """Interpolate horizon profiles hz (n, N_AZ) at solar azimuths sun_az (T,) -> (n, T)."""
    pos = np.mod(sun_az, 360) / (360.0 / N_AZ)
    i0 = np.floor(pos).astype(int) % N_AZ
    i1 = (i0 + 1) % N_AZ
    w = (pos - np.floor(pos)).astype(np.float32)
    return hz[:, i0] * (1 - w) + hz[:, i1] * w


def get_lake_horizons(cell_m: float = 40.0, module_height_m: float = 0.7):
    """Cached lake grid + horizon profiles. Returns dict(x, y, hz, svf, z_water, cell_m)."""
    path = data.DATA_DIR / f"lake_horizons_{int(cell_m)}m_v2.npz"
    if not path.exists():
        x, y, _ = lake_grid(cell_m)
        dem = data.get_dem(NEAR["name"], NEAR["cx"], NEAR["cy"], NEAR["half"], NEAR["res"])
        zs, _ = _sampler(dem)(x, y)
        z_water = float(np.median(zs))  # LiDAR water surface (2018 survey)
        hz = horizon_profiles(x, y, z_water + module_height_m)
        np.savez_compressed(path, x=x, y=y, hz=hz, z_water=z_water, cell_m=cell_m)
    f = np.load(path)
    hz = f["hz"]
    return dict(x=f["x"], y=f["y"], hz=hz, svf=sky_view_factor(hz), z_water=float(f["z_water"]),
                cell_m=float(f["cell_m"]))


def hillshade(name="near", az=315.0, alt=45.0, step=4):
    """Simple hillshade of a DEM (decimated by ``step``) for map backgrounds."""
    cfg = NEAR if name == "near" else FAR
    z, x0, y0, res = data.get_dem(cfg["name"], cfg["cx"], cfg["cy"], cfg["half"], cfg["res"])
    z = z[::step, ::step]
    r = res * step
    gy, gx = np.gradient(z, r)
    slope = np.arctan(np.hypot(gx, gy))
    aspect = np.arctan2(-gx, gy)
    a, e = np.radians(az), np.radians(alt)
    hs = np.sin(e) * np.cos(slope) + np.cos(e) * np.sin(slope) * np.cos(a - aspect)
    xs = x0 + (np.arange(z.shape[1]) + 0.5) * r
    ys = y0 - (np.arange(z.shape[0]) + 0.5) * r
    return xs, ys, np.clip(hs, 0, 1), z
