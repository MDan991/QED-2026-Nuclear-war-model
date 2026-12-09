
"""
Overview/notes written by claude since this is kinda complicated & key
Precompute fallout dose histograms vs number of detonations (data/processed/fallout_curves.npz).

For each wind case and firing order, detonations are applied in order:
  1. prompt effects (Phase 1 physics, sigma15 = 1.15, b = 5/12 fixed) remove people killed by blast/fire;
  2. surface bursts add WSEG-10 dose (ff = FF_BASE) to a dose grid;
  every CHECK detonations we store the histogram of SURVIVING population by unsheltered dose.
Sheltering, LD50 and fission fraction are applied later per Monte Carlo draw (model/stages.py).

Sets:
  us_urban    OPEN-RISOP mixed attack, urban-adjacent detonations (air + surface), random orders
  us_nonurban OPEN-RISOP mixed attack, other detonations, random orders
  ru_cf       constructed Russian counterforce list (data/russia_counterforce_targets.csv), surface
              bursts only, by priority (silos, then SSBN/bomber bases, then mobile garrisons),
              random within priority; aim points scattered within SCATTER_KM of the listed town
"""
import time

import numpy as np
import pandas as pd

from model.direct_effects import PROC, ROOT, detonate, load_country
from model.fallout import DOSE_BINS, WSEG10, add_dose, pop_dose_histogram

FF_BASE = 0.5
WINDS = [(mph, th) for mph in (15, 30) for th in (60, 90, 120)]   # speed (mph), direction blown toward (deg)
N_ORDERS = 3
CHECK = 20
SIG15, B = 1.15, 5 / 12
SCATTER_KM = 25.0
rng = np.random.default_rng(11)
t0 = time.time()


def run(iso, lats, lons, yields, surface, order, mph, toward):
    regs = load_country(iso)
    dose = [np.zeros_like(r.pop) for r in regs]
    models = {}
    n = len(order)
    hists = np.zeros((n // CHECK + 2, len(DOSE_BINS) - 1))
    ks = []
    for step, i in enumerate(order, 1):
        la, lo, y, s = lats[i], lons[i], yields[i], surface[i]
        for r, dg in zip(regs, dose):
            rr, cc = r.latlon_to_rc(la, lo)
            if 0 <= rr < r.pop.shape[0] and 0 <= cc < r.pop.shape[1]:
                detonate(r, rr, cc, y, s, SIG15, B)
        if s:
            m = models.setdefault(y, WSEG10(y / 1000, ff=FF_BASE, wind_mph=mph, shear=0.23))
            for r, dg in zip(regs, dose):
                add_dose(r, la, lo, m, toward, dg)
        if step % CHECK == 0 or step == n:
            h = sum(pop_dose_histogram(r.pop, dg) for r, dg in zip(regs, dose))
            hists[len(ks)] = h
            ks.append(step)
    return np.array(ks), hists[: len(ks)]


out = {}
# ---------------- US: OPEN-RISOP
x = pd.read_csv(PROC / "openrisop_mixed_classified.csv")
x = x[x.pop10km > 0].reset_index(drop=True)
x["surface"] = x.hob_m == 0
for name, df in (("us_urban", x[x.urban_adjacent]), ("us_nonurban", x[~x.urban_adjacent])):
    df = df.reset_index(drop=True)
    orders = [rng.permutation(len(df)) for _ in range(N_ORDERS)]
    H = None
    for w, (mph, th) in enumerate(WINDS):
        hs = []
        for o in orders:
            ks, h = run("USA", df.lat.values, df.lon.values, df.yield_kt.values, df.surface.values, o, mph, th)
            hs.append(h)
        if H is None:
            H = np.zeros((len(WINDS),) + hs[0].shape)
        H[w] = np.mean(hs, axis=0)
        print(f"{name} wind {mph} mph -> {th} deg: done ({time.time()-t0:.0f}s); survivors >=100R at end {H[w,-1].sum()/1e6:.1f} M", flush=True)
    out[f"{name}_k"], out[f"{name}_hist"] = ks, H
    out[f"{name}_n_surface"] = int(df.surface.sum())

# ---------------- Russia: constructed counterforce list (surface bursts only)
t = pd.read_csv(ROOT / "data/russia_counterforce_targets.csv")
rows = []
for _, s in t.iterrows():
    ylds = [float(v) for v in str(s.yield_kt).split("|")]
    for j in range(int(s.surface_bursts)):
        ang, rad = rng.uniform(0, 2 * np.pi), SCATTER_KM * np.sqrt(rng.uniform()) if s.type != "ssbn_base" and s.type != "bomber_base" else 2.0 * np.sqrt(rng.uniform())
        rows.append({"lat": s.lat + rad * np.cos(ang) / 111.2,
                     "lon": s.lon + rad * np.sin(ang) / (111.2 * np.cos(np.deg2rad(s.lat))),
                     "yield_kt": ylds[j % len(ylds)], "priority": s.priority, "site": s.site})
cf = pd.DataFrame(rows)
cf.to_csv(PROC / "russia_counterforce_aimpoints.csv", index=False)
H = None
for w, (mph, th) in enumerate(WINDS):
    hs = []
    for _ in range(N_ORDERS):
        order = np.concatenate([rng.permutation(cf.index[cf.priority == p].to_numpy()) for p in sorted(cf.priority.unique())])
        ks, h = run("RUS", cf.lat.values, cf.lon.values, cf.yield_kt.values, np.ones(len(cf), bool), order, mph, th)
        hs.append(h)
    if H is None:
        H = np.zeros((len(WINDS),) + hs[0].shape)
    H[w] = np.mean(hs, axis=0)
    print(f"ru_cf wind {mph} mph -> {th} deg: done ({time.time()-t0:.0f}s); survivors >=100R at end {H[w,-1].sum()/1e6:.1f} M", flush=True)
out["ru_cf_k"], out["ru_cf_hist"] = ks, H
out["ru_cf_n"] = len(cf)

np.savez_compressed(PROC / "fallout_curves.npz", winds=np.array(WINDS), ff_base=FF_BASE, dose_bins=DOSE_BINS, **out)
print("saved", round(time.time() - t0), "s")
