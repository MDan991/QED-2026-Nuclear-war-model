
"""Direct effects 
- blast (direct explosion)
- thermal (thermal shockwave from explosion)
- fire (fire from thermal shockwave)
described by Toon et al. 2007.

Fatality probability at distance r from explosion 
    alpha(r) = exp(-r^2 / (2 sigma^2)),  sigma = sigma15 * (Y / 15 kt)^b  [km]
sigma15 = 1.15 km (Ishikawa & Swain) or 1.0 km (Oughterson & Warren) from hiroshima.
surface bursts: sigma / sqrt(2) from  toon, half airburst).
Several detonations: survival multiplies, P <- P * (1 - alpha) (toon), so overlap doesnt double kill

tracks the population living inside the fire zone (burned area 13 km^2 at 15 kt,
scaled by (Y/15)^(2b)); Phase 2 uses this in toon eq 5 sum of P_j * A_j.

NO FASLLOUT!! """
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
from scipy.signal import fftconvolve

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
CELL_KM = 2 * np.pi * 6371.0 / 360 / 120  # 30 arcsec in km 
BLOCK = 8  # coarse block size (cells) for candidate aim point
REGIONS = {"USA": ["conus", "alaska", "hawaii"], "RUS": ["west", "east", "chukotka"]}


@dataclass
class Region:
    name: str
    pop0: np.ndarray       # original population (fuel proxy)
    pop: np.ndarray        # current surviving population
    burned: np.ndarray     # bool: inside some fire zone
    lat0: float            # latitude of row 0 (cell centre)
    lon0: float
    coarse: np.ndarray     # block sums of current population
#latitude 1/120 deg
    def row_lat(self, r):
        return self.lat0 - r / 120.0
#row/collumn from latitutde
    def latlon_to_rc(self, lat, lon):
        return int(round((self.lat0 - lat) * 120)), int(round((lon - self.lon0) * 120))

#population rasters from US/Russia, outputs regions
def load_country(iso: str) -> list[Region]:
    out = []
    for name in REGIONS[iso]:
        with rasterio.open(PROC / f"pop_{iso}_{name}.tif") as src:
            pop = src.read(1).astype(np.float32)
            t = src.transform
        h, w = pop.shape
        hb, wb = -(-h // BLOCK), -(-w // BLOCK)
        padded = np.zeros((hb * BLOCK, wb * BLOCK), np.float32)
        padded[:h, :w] = pop
        coarse = padded.reshape(hb, BLOCK, wb, BLOCK).sum(axis=(1, 3))
        out.append(Region(f"{iso}_{name}", pop.copy(), pop, np.zeros_like(pop, bool),
                          t.f + t.e / 2, t.c + t.a / 2, coarse))
    return out

#width of lethal zone
def sigma_km(yield_kt, surface, sigma15, b):
    s = sigma15 * (yield_kt / 15.0) ** b
    return s / np.sqrt(2) if surface else s

#radius of burned area
#13km at 15kt and scaled (see above)
def fire_radius_km(yield_kt, b):
    return np.sqrt(13.0 / np.pi * (yield_kt / 15.0) ** (2 * b))

#death probabilities
def _kernel(sig_km, lat, rmax_km):
    dx = CELL_KM * np.cos(np.deg2rad(lat))
    ny, nx = int(np.ceil(rmax_km / CELL_KM)), int(np.ceil(rmax_km / dx))
    y = np.arange(-ny, ny + 1)[:, None] * CELL_KM
    x = np.arange(-nx, nx + 1)[None, :] * dx
    r2 = x * x + y * y
    return np.exp(-r2 / (2 * sig_km**2)).astype(np.float32), r2, ny, nx

#recomputes after blast
def _update_coarse(reg: Region, r0, r1, c0, c1):
    br0, br1 = r0 // BLOCK, (r1 - 1) // BLOCK + 1
    bc0, bc1 = c0 // BLOCK, (c1 - 1) // BLOCK + 1
    sub = np.zeros(((br1 - br0) * BLOCK, (bc1 - bc0) * BLOCK), np.float32)
    rr0, cc0 = br0 * BLOCK, bc0 * BLOCK
    rr1, cc1 = min(br1 * BLOCK, reg.pop.shape[0]), min(bc1 * BLOCK, reg.pop.shape[1])
    sub[: rr1 - rr0, : cc1 - cc0] = reg.pop[rr0:rr1, cc0:cc1]
    reg.coarse[br0:br1, bc0:bc1] = sub.reshape(br1 - br0, BLOCK, bc1 - bc0, BLOCK).sum(axis=(1, 3))

#does the boom
def detonate(reg: Region, r, c, yield_kt, surface, sigma15, b) -> tuple[float, float]:
   #one detonation at cell (r,c). 
    sig = sigma_km(yield_kt, surface, sigma15, b)
    rf = fire_radius_km(yield_kt, b)
    k, r2, ny, nx = _kernel(sig, reg.row_lat(r), max(3.5 * sig, rf))
    H, W = reg.pop.shape
    r0, r1, c0, c1 = max(r - ny, 0), min(r + ny + 1, H), max(c - nx, 0), min(c + nx + 1, W)
    if r0 >= r1 or c0 >= c1:
        return 0.0, 0.0
    ks = (slice(r0 - (r - ny), r1 - (r - ny)), slice(c0 - (c - nx), c1 - (c - nx)))
    win = reg.pop[r0:r1, c0:c1]
    before = float(win.sum())
    win *= 1.0 - k[ks]
    deaths = before - float(win.sum())
    fire = r2[ks] <= rf * rf
    bwin = reg.burned[r0:r1, c0:c1]
    new = fire & ~bwin
    burned_pop = float(reg.pop0[r0:r1, c0:c1][new].sum())
    bwin |= fire
    _update_coarse(reg, r0, r1, c0, c1)
    return deaths, burned_pop
    # returns (deaths, newly burned original population)

def best_aim(regions: list[Region], yield_kt, surface, sigma15, b):
    #maximizes expected deaths by fireing at the cell with the most people. adapted from toon's written ideas of finding the upper bound
    reg = max(regions, key=lambda g: g.coarse.max())
    bi, bj = np.unravel_index(np.argmax(reg.coarse), reg.coarse.shape)
    sig = sigma_km(yield_kt, surface, sigma15, b)
    lat = reg.row_lat(bi * BLOCK)
    k, _, ny, nx = _kernel(sig, lat, 3.5 * sig)
    m = 2 * BLOCK
    H, W = reg.pop.shape
    r0, r1 = max(bi * BLOCK - m - ny, 0), min((bi + 1) * BLOCK + m + ny, H)
    c0, c1 = max(bj * BLOCK - m - nx, 0), min((bj + 1) * BLOCK + m + nx, W)
    exp_deaths = fftconvolve(reg.pop[r0:r1, c0:c1], k, mode="same")
    # restrict to candidate centres within the block +/- margin
    cr0, cr1 = max(bi * BLOCK - m, 0) - r0, min((bi + 1) * BLOCK + m, H) - r0
    cc0, cc1 = max(bj * BLOCK - m, 0) - c0, min((bj + 1) * BLOCK + m, W) - c0
    sub = exp_deaths[cr0:cr1, cc0:cc1]
    i, j = np.unravel_index(np.argmax(sub), sub.shape)
    return reg, r0 + cr0 + i, c0 + cc0 + j

#aism the above function
#most populated 8x8, fft convolution
def greedy_curve(iso, yields, surface, sigma15, b):
    regions = load_country(iso)
    deaths, burned = np.zeros(len(yields)), np.zeros(len(yields))
    for n, (y, s) in enumerate(zip(yields, surface)): #checks each weapon location
        reg, r, c = best_aim(regions, y, s, sigma15, b)
        deaths[n], burned[n] = detonate(reg, r, c, y, s, sigma15, b) 
    return np.cumsum(deaths), np.cumsum(burned)

#aimsdetonate
#but not greedy: uses pre-planned curves (open-riosop)
def fixed_curve(iso, lats, lons, yields, surface, sigma15, b, regions=None):
    """Cumulative deaths and burned population for fixed aim points, applied in the given order."""
    regions = regions or load_country(iso)
    deaths, burned = np.zeros(len(lats)), np.zeros(len(lats))
    for n, (la, lo, y, s) in enumerate(zip(lats, lons, yields, surface)):
        for reg in regions:
            r, c = reg.latlon_to_rc(la, lo)
            if 0 <= r < reg.pop.shape[0] and 0 <= c < reg.pop.shape[1]:
                deaths[n], burned[n] = detonate(reg, r, c, y, s, sigma15, b)
                break
    return np.cumsum(deaths), np.cumsum(burned)

#counts population, uses open databases
def population_within(iso, lats, lons, radius_km=10.0):
    regions = load_country(iso)
    out = np.zeros(len(lats))
    for n, (la, lo) in enumerate(zip(lats, lons)):
        for reg in regions:
            r, c = reg.latlon_to_rc(la, lo)
            if 0 <= r < reg.pop.shape[0] and 0 <= c < reg.pop.shape[1]:
                _, r2, ny, nx = _kernel(1.0, la, radius_km)
                H, W = reg.pop.shape
                r0, r1, c0, c1 = max(r - ny, 0), min(r + ny + 1, H), max(c - nx, 0), min(c + nx + 1, W)
                ks = (slice(r0 - (r - ny), r1 - (r - ny)), slice(c0 - (c - nx), c1 - (c - nx)))
                out[n] = reg.pop0[r0:r1, c0:c1][r2[ks] <= radius_km**2].sum()
                break
    return out
