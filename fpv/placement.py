"""Array placement on Lake Nighthorse.

The lake is discretised into square cells (terrain.py). An array of fixed area
A_cov occupies the N = A_cov / A_cell allowed cells closest to a chosen centre
(optionally stretched by an aspect ratio and rotated), so the array keeps a
constant size and conforms to the shoreline as it is moved.

Allowed cells exclude a shoreline buffer and recreation keep-out circles.

For each cell the hourly beam visibility (terrain) and the sky-view factor give
cell-level POA irradiance; the array's irradiance is the mean over its cells.

Export-cable cost for each cell is the cheapest route over shore landing points L:
    C(cell) = min_L [ c_sub * |cell - L| + c_tie * k_route * |L - POI| ]
and the array's cable cost is the minimum over its cells.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree
from shapely import contains_xy

from . import terrain

KM_PER_MI = 1.609344


def build_lake(cell_m=40.0, landing_spacing_m=25.0):
    h = terrain.get_lake_horizons(cell_m)
    _, _, lake = terrain.lake_grid(cell_m)
    # shoreline (outer ring only: islands are not landing points)
    ring = lake.exterior
    s = np.arange(0, ring.length, landing_spacing_m)
    pts = np.array([ring.interpolate(v).coords[0] for v in s])
    tree = cKDTree(pts)
    dshore, _ = tree.query(np.c_[h["x"], h["y"]])
    # islands also count as shore for the buffer
    for hole in lake.interiors:
        hp = np.array([hole.interpolate(v).coords[0] for v in np.arange(0, hole.length, landing_spacing_m)])
        dh, _ = cKDTree(hp).query(np.c_[h["x"], h["y"]])
        dshore = np.minimum(dshore, dh)
    c = lake.centroid
    return dict(**h, polygon=lake, shore=pts, dshore=dshore, cx=c.x, cy=c.y,
                cell_area_acres=cell_m ** 2 / 4046.856)


def visibility(lk, sun_el, sun_az):
    """Beam visibility (n_cells, T) bool: sun above terrain horizon."""
    hor = terrain.horizon_at(lk["hz"], sun_az)
    return (sun_el[None, :] > hor) & (sun_el[None, :] > 0)


def cell_monthly_poa(lk, vis, comp, months):
    """Per-cell monthly POA (kWh/m^2) and unshaded reference (12,)."""
    onehot = np.zeros((len(months), 12), np.float32)
    onehot[np.arange(len(months)), months - 1] = 1
    beam_m = (vis * comp["beam"][None, :].astype(np.float32)) @ onehot
    sky_m = (comp["sky"].astype(np.float32) @ onehot)
    gnd_m = (comp["ground"].astype(np.float32) @ onehot)
    cell = (beam_m + lk["svf"][:, None] * sky_m[None, :] + gnd_m[None, :]) / 1000
    ref = (comp["beam"] @ onehot + sky_m + gnd_m) / 1000
    return cell, ref


def allowed_mask(lk, buffer_m, exclusions):
    """exclusions: iterable of (x, y, radius_m) in UTM."""
    ok = lk["dshore"] >= buffer_m
    for ex, ey, r in exclusions:
        ok &= np.hypot(lk["x"] - ex, lk["y"] - ey) > r
    return ok


def _transformed(x, y, aspect, rot_deg):
    t = np.radians(rot_deg)
    u = x * np.cos(t) + y * np.sin(t)
    v = -x * np.sin(t) + y * np.cos(t)
    a = np.sqrt(aspect)
    return np.c_[u / a, v * a]


def footprint(lk, allowed, center_xy, n_cells, aspect=1.0, rot_deg=0.0):
    """Indices (into lake cells) of the n_cells allowed cells nearest the centre."""
    idx_allowed = np.flatnonzero(allowed)
    if n_cells > idx_allowed.size:
        return None
    P = _transformed(lk["x"][idx_allowed], lk["y"][idx_allowed], aspect, rot_deg)
    c = _transformed(np.array([center_xy[0]]), np.array([center_xy[1]]), aspect, rot_deg)
    _, k = cKDTree(P).query(c, k=n_cells)
    return idx_allowed[np.atleast_1d(k).ravel()]


def footprints_batch(lk, allowed, centers, n_cells, aspect=1.0, rot_deg=0.0):
    idx_allowed = np.flatnonzero(allowed)
    P = _transformed(lk["x"][idx_allowed], lk["y"][idx_allowed], aspect, rot_deg)
    C = _transformed(centers[:, 0], centers[:, 1], aspect, rot_deg)
    _, k = cKDTree(P).query(C, k=n_cells)
    return idx_allowed[k.reshape(len(centers), -1)]


def cell_cable_cost(lk, poi_xy, c_sub_per_km, c_tie_per_mi, route_factor):
    """Cheapest export route per cell. Returns cost ($M), sub km, tie mi, landing index."""
    shore = lk["shore"]
    tie_mi = route_factor * np.hypot(shore[:, 0] - poi_xy[0], shore[:, 1] - poi_xy[1]) / 1000 / KM_PER_MI
    d_km = np.hypot(lk["x"][:, None] - shore[None, :, 0], lk["y"][:, None] - shore[None, :, 1]) / 1000
    cost = c_sub_per_km * d_km + c_tie_per_mi * tie_mi[None, :]
    j = cost.argmin(axis=1)
    i = np.arange(len(j))
    return dict(cost=cost[i, j], sub_km=d_km[i, j], tie_mi=tie_mi[j], landing=j)


def footprint_cable(cab, idx):
    k = idx[np.argmin(cab["cost"][idx])]
    return dict(cost=cab["cost"][k], sub_km=cab["sub_km"][k], tie_mi=cab["tie_mi"][k],
                landing=cab["landing"][k], start_cell=k)


PERIODS = {
    "Fixed (1 position)": [list(range(1, 13))],
    "2 seasons (Apr-Sep / Oct-Mar)": [[4, 5, 6, 7, 8, 9], [10, 11, 12, 1, 2, 3]],
    "4 seasons": [[3, 4, 5], [6, 7, 8], [9, 10, 11], [12, 1, 2]],
    "Monthly": [[m] for m in range(1, 13)],
}


def optimise(lk, allowed, cell_poa, yield_mwh_per_kwhm2, n_cells, cab, price, crf,
             aspect=1.0, rot_deg=0.0, stride=2, periods=None):
    """Grid-search the array centre over allowed cells.

    Objective per period P: value = sum_{m in P} E_m * price - CRF * C_cable  (annualised, $)
    where E_m = mean footprint POA_m * yield_m (MWh per kWh/m^2, from the unshaded run).
    Returns dict with per-candidate annual value and the best centre per period.
    """
    periods = periods or PERIODS["Fixed (1 position)"]
    cand = np.flatnonzero(allowed)[::stride]
    centers = np.c_[lk["x"][cand], lk["y"][cand]]
    fp = footprints_batch(lk, allowed, centers, n_cells, aspect, rot_deg)       # (C, N)
    fpoa = cell_poa[fp].mean(axis=1)                                            # (C, 12)
    e_month = fpoa * yield_mwh_per_kwhm2[None, :]                               # (C, 12) MWh
    cable = cab["cost"][fp].min(axis=1)                                         # (C,) $M
    best = []
    for P in periods:
        cols = np.array(P) - 1
        val = e_month[:, cols].sum(axis=1) * price - crf * cable * 1e6 * (len(P) / 12)
        b = int(np.argmax(val))
        best.append(dict(months=P, center=centers[b], idx=fp[b], energy=e_month[b, cols].sum(),
                         cable=cable[b]))
    annual_val = e_month.sum(axis=1) * price - crf * cable * 1e6
    return dict(cand=cand, centers=centers, e_annual=e_month.sum(axis=1), cable=cable,
                annual_value=annual_val, best=best)
