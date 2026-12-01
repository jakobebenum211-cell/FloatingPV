"""Solar geometry and plane-of-array irradiance from first principles.

References: J. A. Duffie & W. A. Beckman, *Solar Engineering of Thermal Processes*,
4th ed. (2013), ch. 1-2 (Spencer 1971 declination / equation of time, angle of
incidence, Liu-Jordan isotropic-sky transposition); single-axis tracking and
backtracking geometry after Lorenzo et al. (2011) / Marion & Dobos (2013).

Angle conventions: degrees; azimuth measured clockwise from north (S = 180 deg).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

D2R = np.pi / 180.0


def solar_position(times_utc: pd.DatetimeIndex | pd.Series, lat: float, lon: float,
                   offset_min: float = 0.0) -> dict:
    """Solar zenith, elevation, azimuth (deg) and extraterrestrial normal irradiance (W/m^2).

    ``offset_min`` shifts the evaluation instant (e.g. +30 for hour-centred averages).
    """
    t = pd.DatetimeIndex(times_utc) + pd.Timedelta(minutes=offset_min)
    n = t.dayofyear.values.astype(float)
    hour_utc = t.hour.values + t.minute.values / 60.0
    B = (n - 1) * 2 * np.pi / 365.0
    # Spencer (1971) declination [rad]  (D&B eq. 1.6.1b)
    dec = (0.006918 - 0.399912 * np.cos(B) + 0.070257 * np.sin(B) - 0.006758 * np.cos(2 * B)
           + 0.000907 * np.sin(2 * B) - 0.002697 * np.cos(3 * B) + 0.00148 * np.sin(3 * B))
    # Equation of time [min]  (D&B eq. 1.5.3)
    eot = 229.2 * (0.000075 + 0.001868 * np.cos(B) - 0.032077 * np.sin(B)
                   - 0.014615 * np.cos(2 * B) - 0.04089 * np.sin(2 * B))
    solar_time = hour_utc + lon / 15.0 + eot / 60.0
    omega = (solar_time - 12.0) * 15.0 * D2R  # hour angle [rad]
    phi = lat * D2R
    cosz = np.cos(phi) * np.cos(dec) * np.cos(omega) + np.sin(phi) * np.sin(dec)
    cosz = np.clip(cosz, -1, 1)
    zen = np.arccos(cosz)
    az = np.arctan2(np.sin(omega), np.cos(omega) * np.sin(phi) - np.tan(dec) * np.cos(phi)) / D2R + 180.0
    g_on = 1367.0 * (1 + 0.033 * np.cos(2 * np.pi * n / 365.0))  # D&B eq. 1.4.1a
    return dict(zenith=zen / D2R, elevation=90 - zen / D2R, azimuth=np.mod(az, 360),
                declination=dec / D2R, g_on=g_on)


def cos_aoi(zenith, azimuth, tilt, surf_az):
    """Cosine of angle of incidence on a surface (D&B eq. 1.6.3, azimuth form)."""
    z, a, b, g = (np.asarray(v, float) * D2R for v in (zenith, azimuth, tilt, surf_az))
    return np.cos(z) * np.cos(b) + np.sin(z) * np.sin(b) * np.cos(a - g)


def single_axis_tracker(zenith, azimuth, max_angle=60.0, gcr=0.35, backtrack=True):
    """Horizontal N-S axis tracker. Returns (surface tilt, surface azimuth) in deg.

    Ideal rotation R = atan2(sin z sin a, cos z) in the E-Up plane; backtracking
    reduces |R| so rows never shade each other (Lorenzo et al. 2011).
    """
    z, a = np.asarray(zenith) * D2R, np.asarray(azimuth) * D2R
    sx, sz = np.sin(z) * np.sin(a), np.cos(z)          # east and up components of the sun vector
    R = np.arctan2(sx, sz)
    if backtrack:
        temp = np.clip(np.cos(R) / gcr, -1, 1)
        corr = np.where(temp < 1, -np.sign(R) * np.arccos(temp), 0.0)
        R = R + corr
    R = np.clip(R, -max_angle * D2R, max_angle * D2R)
    R = np.where(sz > 0, R, 0.0)
    tilt = np.abs(R) / D2R
    surf_az = np.where(R >= 0, 90.0, 270.0)
    return tilt, surf_az


def row_shading_fraction(elevation, azimuth, tilt, surf_az, gcr):
    """Fraction of a fixed-tilt row's beam area shaded by the row in front.

    Infinite-row 2-D geometry: profile angle ap = atan(tan(el)/cos(az - surf_az));
    shaded fraction fs = 1 - sin(ap)/(gcr * sin(ap + tilt)), clipped to [0, 1].
    """
    el, b = np.asarray(elevation) * D2R, np.asarray(tilt) * D2R
    rel = np.cos((np.asarray(azimuth) - surf_az) * D2R)
    with np.errstate(divide="ignore", invalid="ignore"):
        ap = np.arctan2(np.tan(np.clip(el, 1e-6, None)), rel)  # profile angle, (0, pi)
        unshaded = np.sin(ap) / (gcr * np.sin(ap + b))
    fs = np.clip(1 - unshaded, 0, 1)
    return np.where((el > 0) & (rel > 0), fs, 0.0)


def iam_ashrae(cos_theta, b0=0.05):
    """ASHRAE incidence-angle modifier for beam irradiance."""
    c = np.clip(cos_theta, 1e-6, 1)
    return np.clip(1 - b0 * (1 / c - 1), 0, 1)


def poa_components(df: pd.DataFrame, sun: dict, tilt, surf_az, albedo: float,
                   gcr: float | None = None, fixed: bool = True) -> dict:
    """Liu-Jordan isotropic transposition (D&B eq. 2.15.1), split into components.

    Returns beam (already incl. row shading & IAM), sky diffuse and ground-reflected
    POA irradiance (W/m^2), unshaded by terrain. Terrain shading is applied later by
    multiplying beam by a visibility mask and sky diffuse by the sky-view factor.
    """
    tilt = np.broadcast_to(np.asarray(tilt, float), df.shape[:1])
    surf_az = np.broadcast_to(np.asarray(surf_az, float), df.shape[:1])
    up = sun["elevation"] > 0
    ct = np.where(up, cos_aoi(sun["zenith"], sun["azimuth"], tilt, surf_az), 0.0)
    ct = np.clip(ct, 0, 1)
    beam = df["dni"].values * ct * iam_ashrae(ct)
    if fixed and gcr:
        beam = beam * (1 - row_shading_fraction(sun["elevation"], sun["azimuth"], tilt, surf_az, gcr))
    beam = np.where(up, beam, 0.0)
    cb = np.cos(tilt * D2R)
    sky = df["dhi"].values * (1 + cb) / 2
    ground = df["ghi"].values * albedo * (1 - cb) / 2
    return dict(beam=beam, sky=sky, ground=ground, cos_aoi=ct)
