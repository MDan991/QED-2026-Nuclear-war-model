"""WSEG-10 dose fields on the GHSL population grid.

    - Class WSEG10 below is adapted from the `glasstone` library,
    glasstone/fallout.py, class WSEG10 (lines 37-131), https://github.com/gofai/glasstone,
    commit 23e1e97 (Edward Geist, 2019). Copyright (c) 2016 GOFAI. MIT License, 
    glasstone in turn implements Hanifen 1980 (AFIT thesis, DTIC AD-A083515),
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import gamma
from scipy.stats import norm

KM_PER_MI = 1.609344


def produces_local_fallout(yield_kt, hob_m):
    """Glasstone & Dolan 1977 Eq. 2.128.1: appreciable local fallout if HOB < 180 W^0.4 feet (W in kt)."""
    return np.asarray(hob_m) < 180 * np.asarray(yield_kt, float) ** 0.4 * 0.3048


# ===================== glasstone code =====================
@dataclass
class WSEG10:
    yield_mt: float
    ff: float = 0.5            # fission fraction
    wind_mph: float = 15.0     # effective wind speed
    shear: float = 0.23        # mph per kilofoot

    def __post_init__(self):
        Y, W = self.yield_mt, self.wind_mph
        lnY = np.log(Y)
        d = lnY + 2.42
        self.H_c = 44 + 6.1 * lnY - 0.205 * abs(d) * d                       # kft  (fix 1)
        self.s0 = np.exp(0.7 + lnY / 3 - 3.25 / (4.0 + (lnY + 5.4) ** 2))     # mi
        self.s02 = self.s0 ** 2
        self.sh = 0.18 * self.H_c                                             # kft
        h = self.H_c / 60
        self.Tc = 1.0573203 * (12 * h - 2.5 * h ** 2) * (1 - 0.5 * np.exp(-(self.H_c / 25) ** 2))  # hr
        self.L0 = W * self.Tc                                                 # mi   (fix 2)
        self.L02 = self.L0 ** 2
        self.sx2 = self.s02 * (self.L02 + 8 * self.s02) / (self.L02 + 2 * self.s02)
        self.sx = np.sqrt(self.sx2)
        self.L2 = self.L02 + 2 * self.sx2
        self.L = np.sqrt(self.L2)
        self.n = (self.ff * self.L02 + self.sx2) / (self.L02 + 0.5 * self.sx2)
        self.a1 = 1 / (1 + (0.001 * self.H_c * W) / self.s0)

    def dose_rate_h1(self, x, y):
        """H+1 dose rate (R/hr) at downwind x, crosswind y (miles), from all activity that will deposit there."""
        g = np.exp(-(np.abs(x) / self.L) ** self.n) / (self.L * gamma(1 + 1 / self.n))
        phi = norm.cdf((self.L0 / self.L) * (x / (self.sx * self.a1)))
        fx = self.yield_mt * 2e6 * phi * g * self.ff
        xs = x + 2 * self.sx
        sy = np.sqrt(self.s02 + 8 * np.abs(xs) * self.s02 / self.L
                     + 2 * (self.sx * self.Tc * self.sh * self.shear) ** 2 / self.L2
                     + (xs * self.L0 * self.Tc * self.sh * self.shear) ** 2 / self.L ** 4)
        a2 = 1 / (1 + ((0.001 * self.H_c * self.wind_mph) / self.s0) * (1 - norm.cdf(2 * x / self.wind_mph)))
        fy = np.exp(-0.5 * (y / (a2 * sy)) ** 2) / (np.sqrt(2 * np.pi) * sy)
        return fx * fy

    def arrival_time(self, x):
        T1 = 1.0
        return np.sqrt(0.25 + (self.L02 * (x + 2 * self.sx) ** 2 * self.Tc ** 2) / (self.L2 * (self.L02 + 0.5 * self.sx2))
                       + (2 * self.sx2 * T1 ** 2) / (self.L02 + 0.5 * self.sx2))           # fix 3

    def erd(self, x, y):
        """30-day equivalent residual dose (R), unsheltered."""
        lt = np.log(self.arrival_time(x) / 31.6)
        bio = np.exp(-(0.287 + 0.52 * lt + 0.04475 * lt ** 2))                               # fix 4
        return self.dose_rate_h1(x, y) * bio

    def extent_km(self, dmin=150.0):
        """Downwind (min, max) and crosswind half-width (km) of the region where ERD >= dmin."""
        xs = np.concatenate([np.linspace(-40, 0, 41), np.geomspace(0.1, 3000, 600)])  # miles
        d0 = self.erd(xs, 0.0)
        ok = d0 >= dmin
        if not ok.any():
            return None
        xin = xs[ok]
        # crosswind half-width where dose falls to dmin (Gaussian in y)
        xs_ = xin + 2 * self.sx
        sy = np.sqrt(self.s02 + 8 * np.abs(xs_) * self.s02 / self.L
                     + 2 * (self.sx * self.Tc * self.sh * self.shear) ** 2 / self.L2
                     + (xs_ * self.L0 * self.Tc * self.sh * self.shear) ** 2 / self.L ** 4)
        a2 = 1 / (1 + ((0.001 * self.H_c * self.wind_mph) / self.s0) * (1 - norm.cdf(2 * xin / self.wind_mph)))
        half = np.max(a2 * sy * np.sqrt(2 * np.log(np.maximum(d0[ok] / dmin, 1.0))))
        return xin.min() * KM_PER_MI, xin.max() * KM_PER_MI, half * KM_PER_MI

# ====================== no more glasstone ======================

#adds to the previous map created
def add_dose(region, lat0, lon0, model: WSEG10, toward_deg: float, dose_grid: np.ndarray, dmin=150.0):
    """Add one burst's ERD field (R) to dose_grid (same shape as region.pop). Returns cells touched."""
    ext = model.extent_km(dmin)
    if ext is None:
        return 0
    xmin, xmax, half = ext
    th = np.deg2rad(toward_deg)
    ue, un = np.sin(th), np.cos(th)          # downwind unit vector (east, north)
    # local bounding box (km) -> lat/lon box
    corners = [(x * ue - y * un, x * un + y * ue) for x in (xmin, xmax) for y in (-half, half)]
    kx = 111.2 * np.cos(np.deg2rad(lat0))
    lons = [lon0 + e / kx for e, _ in corners]
    lats = [lat0 + n / 111.2 for _, n in corners]
    H, Wd = region.pop.shape
    r0 = max(int(np.floor((region.lat0 - max(lats)) * 120)), 0)
    r1 = min(int(np.ceil((region.lat0 - min(lats)) * 120)) + 1, H)
    c0 = max(int(np.floor((min(lons) - region.lon0) * 120)), 0)
    c1 = min(int(np.ceil((max(lons) - region.lon0) * 120)) + 1, Wd)
    if r0 >= r1 or c0 >= c1:
        return 0
    lat = region.lat0 - np.arange(r0, r1) / 120.0
    lon = region.lon0 + np.arange(c0, c1) / 120.0
    dn = (lat[:, None] - lat0) * 111.2
    de = (lon[None, :] - lon0) * kx
    x_mi = (de * ue + dn * un) / KM_PER_MI
    y_mi = (-de * un + dn * ue) / KM_PER_MI
    dose_grid[r0:r1, c0:c1] += model.erd(x_mi, y_mi).astype(np.float32)
    return (r1 - r0) * (c1 - c0)

#0, 81 boundris
DOSE_BINS = np.concatenate([[0.0], np.geomspace(100, 1e6, 81)])  # R, histogram edges (last bin open-ended)


def pop_dose_histogram(pop: np.ndarray, dose: np.ndarray) -> np.ndarray:
    m = dose >= DOSE_BINS[1] #only cells with R>100
    h, _ = np.histogram(dose[m], bins=np.append(DOSE_BINS[1:], np.inf), weights=pop[m]) #people
    return h


def death_fraction(dose_sheltered, ld50):
    #linear-dose generalized from toon
    return np.clip((dose_sheltered - 2 / 3 * ld50) / (2 / 3 * ld50), 0, 1)


def deaths_from_histogram(hist, ld50, frac_pf10, ff_scale=1.0):
    centres = np.sqrt(DOSE_BINS[1:] * np.append(DOSE_BINS[2:], DOSE_BINS[-1] * 1.12))
    d = centres[None, :] * np.atleast_1d(ff_scale)[:, None]
    ld = np.atleast_1d(ld50)[:, None]
    f10 = np.atleast_1d(frac_pf10)[:, None]
    p = f10 * death_fraction(d / 10, ld) + (1 - f10) * death_fraction(d / 3, ld)
    return (np.atleast_2d(hist) * p).sum(axis=1)
