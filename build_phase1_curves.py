
import time
import numpy as np
import pandas as pd
import rasterio

from model.direct_effects import PROC, REGIONS, fixed_curve, greedy_curve
from model.registry import load_registry
from model.distributions import sample

SIGMA15 = np.array([1.0, 1.15])
B = np.array([1 / 3, 5 / 12, 1 / 2])
N_ORDERS = 8
N_RU = 1000
rng = np.random.default_rng(42)
t0 = time.time()

x = pd.read_csv(PROC / "openrisop_mixed_classified.csv")
x = x[x.pop10km > 0]  # drop 26 aim points off our grid (territories)
x["surface"] = x.hob_m == 0
urb, non = x[x.urban_adjacent], x[~x.urban_adjacent]
orders_u = [rng.permutation(len(urb)) for _ in range(N_ORDERS)]
orders_n = [rng.permutation(len(non)) for _ in range(N_ORDERS)]

reg = load_registry()
yu = sample(reg["yield_mix_urban"].dist, N_RU, rng)
su = rng.random(N_RU) < reg["frac_surface_burst_urban"].dist["value"]

shape = (len(SIGMA15), len(B))
res = {k: np.zeros(shape + (n,)) for k, n in [("us_urban", len(urb)), ("us_nonurban", len(non)),
                                                ("us_urban_greedy", len(urb)), ("ru_urban_greedy", N_RU)]}
res |= {k + "_burned": np.zeros_like(v) for k, v in list(res.items())}
res |= {k + "_surface": np.zeros_like(res[k]) for k in ("us_urban", "us_nonurban", "us_urban_greedy", "ru_urban_greedy")}

def surface_cum(cum_deaths, flags):
    """cumulative deaths caused by surface bursts only (per-detonation deaths x surface flag)."""
    per = np.diff(np.concatenate([[0.0], cum_deaths]))
    return np.cumsum(per * np.asarray(flags, float))
overlap = np.zeros(shape)

def run_fixed(df, order, s, b):
    d = df.iloc[order]
    deaths, burned = fixed_curve("USA", d.lat.values, d.lon.values, d.yield_kt.values, d.surface.values, s, b)
    return deaths, burned, surface_cum(deaths, d.surface.values)

for i, s in enumerate(SIGMA15):
    for j, b in enumerate(B):
        for name, df, orders in (("us_urban", urb, orders_u), ("us_nonurban", non, orders_n)):
            dd, bb, ss = zip(*(run_fixed(df, o, s, b) for o in orders))
            res[name][i, j], res[name + "_burned"][i, j] = np.mean(dd, 0), np.mean(bb, 0)
            res[name + "_surface"][i, j] = np.mean(ss, 0)
        o = orders_u[0]
        res["us_urban_greedy"][i, j], res["us_urban_greedy_burned"][i, j] = greedy_curve(
            "USA", urb.yield_kt.values[o], urb.surface.values[o], s, b)
        res["us_urban_greedy_surface"][i, j] = surface_cum(res["us_urban_greedy"][i, j], urb.surface.values[o])
        res["ru_urban_greedy"][i, j], res["ru_urban_greedy_burned"][i, j] = greedy_curve("RUS", yu, su, s, b)
        res["ru_urban_greedy_surface"][i, j] = surface_cum(res["ru_urban_greedy"][i, j], su)
        allt, _, _ = run_fixed(x, np.arange(len(x)), s, b)
        overlap[i, j] = allt[-1] / (res["us_urban"][i, j, -1] + res["us_nonurban"][i, j, -1])
        print(f"sigma15={s:.2f} b={b:.3f}: US urban {res['us_urban'][i,j,-1]/1e6:6.1f}M | US non-urban "
              f"{res['us_nonurban'][i,j,-1]/1e6:5.1f}M | US urban greedy {res['us_urban_greedy'][i,j,-1]/1e6:6.1f}M | "
              f"RU greedy (1000) {res['ru_urban_greedy'][i,j,-1]/1e6:6.1f}M | all-together/sum {overlap[i,j]:.3f} | {time.time()-t0:.0f}s",
              flush=True)

# rural density ratio: population and inhabited area in cells below 300 people/km2
def rural(iso):
    pop = area = 0.0
    for name in REGIONS[iso]:
        with rasterio.open(PROC / f"pop_{iso}_{name}.tif") as src:
            p = src.read(1)
            lat = src.transform.f + src.transform.e * (np.arange(p.shape[0]) + 0.5)
        a = (0.9266**2 * np.cos(np.deg2rad(lat)))[:, None] * np.ones_like(p)
        m = (p > 0) & (p / a < 300)
        pop += p[m].sum(); area += a[m].sum()
    return pop / area
rural_ratio = rural("RUS") / rural("USA")
print(f"rural density (inhabited cells <300/km2): RUS/USA = {rural_ratio:.3f}")
np.savez_compressed(PROC / "phase1_curves.npz", sigma15=SIGMA15, b=B, overlap=overlap,
                    rural_ratio=rural_ratio, n_us_urban=len(urb), n_us_nonurban=len(non), **res)
print("saved", time.time() - t0, "s")
