"""sets up the scenarios for the model
  stochastic    main, detonations = employment base x frac_employed, urban-adjacent count ~ binomial(detonations, frac_urban); yields drawn from the NASEM Large Scale yield mix for each category.
  nasem_large   NASEM 2025 'Large Scale' scenario, fixed (FOR VALIDATION!!).
  xia_150       Xia 2022 / Toon 2008 150 Tg scenario: 4,400 x 100 kt, all on cities (benchmark, upper bound).
  
each draw is 1coherent war. downstream stages derive deaths, soot etc. from the same draw, so correlated quantities stay correlated.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .distributions import draw, sample
from .registry import Registry

#sum of yields (kt) and mean y ield for each draw.  samples each detonations yield using sample from distributions 
def _yield_totals(n_by_draw: np.ndarray, reg: Registry, key: str, rng: np.random.Generator):
    total = np.zeros(len(n_by_draw))
    for i, n in enumerate(n_by_draw):
        if n > 0:
            total[i] = sample(reg[key].dist, int(n), rng).sum()
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(n_by_draw > 0, total / n_by_draw, 0.0)
    return total, mean


def employment_base(reg: Registry, base: str) -> float:
    if base == "deployed":
        ids = ["us_deployed_strategic", "us_deployed_nonstrategic", "ru_deployed_strategic", "ru_deployed_nonstrategic"]
    elif base == "stockpile":
        ids = ["us_military_stockpile", "ru_military_stockpile"]
    else:
        raise ValueError(f"unknown employment base '{base}'")
    return float(sum(reg[i].dist["value"] for i in ids))

#sample function for stochastic run
def sample_stochastic(reg: Registry, n: int, rng: np.random.Generator, deterministic: bool = False) -> pd.DataFrame:
    base_choice = str(sample(reg["employment_base"].dist, 1, rng)[0])
    base = employment_base(reg, base_choice)
    f_emp = draw(reg, "frac_employed", n, rng)
    f_urb = draw(reg, "frac_urban", n, rng)
    n_det = np.rint(base * f_emp).astype(int)
    n_urb = np.rint(n_det * f_urb).astype(int) if deterministic else rng.binomial(n_det, f_urb)
    n_non = n_det - n_urb
    y_urb, my_urb = _yield_totals(n_urb, reg, "yield_mix_urban", rng)
    y_non, _ = _yield_totals(n_non, reg, "yield_mix_nonurban", rng)
    f_surf = reg["frac_surface_burst_urban"].dist["value"]
    return pd.DataFrame({
        "family": "stochastic",
        "employment_base": base_choice,
        "frac_employed": f_emp,
        "frac_urban": f_urb,
        "n_detonations": n_det,
        "n_urban": n_urb,
        "n_nonurban": n_non,
        "n_urban_airburst": np.rint(n_urb * (1 - f_surf)).astype(int),
        "mean_yield_urban_kt": my_urb,
        "yield_urban_Mt": y_urb / 1000,
        "yield_total_Mt": (y_urb + y_non) / 1000,
    })


def benchmark_nasem_large(reg: Registry) -> pd.DataFrame:
    reg["bench_nasem_large"]
    u, nu = reg["yield_mix_urban"].dist, reg["yield_mix_nonurban"].dist
    n_urb, n_non = int(sum(u["weights"])), int(sum(nu["weights"]))
    y_urb = sum(v * w for v, w in zip(u["values"], u["weights"])) / 1000
    y_non = sum(v * w for v, w in zip(nu["values"], nu["weights"])) / 1000
    return pd.DataFrame([{
        "family": "nasem_large", "employment_base": "n/a", "frac_employed": np.nan,
        "frac_urban": n_urb / (n_urb + n_non), "n_detonations": n_urb + n_non, "n_urban": n_urb,
        "n_nonurban": n_non, "n_urban_airburst": n_urb - 150, "mean_yield_urban_kt": 1000 * y_urb / n_urb,
        "yield_urban_Mt": y_urb, "yield_total_Mt": y_urb + y_non,
    }])


def benchmark_xia_150(reg: Registry) -> pd.DataFrame:
    n = int(reg["bench_xia_150"].dist["value"])
    return pd.DataFrame([{
        "family": "xia_150", "employment_base": "n/a", "frac_employed": np.nan, "frac_urban": 1.0,
        "n_detonations": n, "n_urban": n, "n_nonurban": 0, "n_urban_airburst": n,
        "mean_yield_urban_kt": 100.0, "yield_urban_Mt": n * 0.1, "yield_total_Mt": n * 0.1,
    }])
