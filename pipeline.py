"""Evaluation of the whole chain from chosen inputs, 

SALib's Sobol design and first-order derivatives drive the model. Binomial splits are replaced by their expected values (deterministic=True),
so the only randomness left is in the inputs listed
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import expit, logit

from .distributions import Z95
from .registry import Registry, load_registry
from .scenarios import sample_stochastic
from .stages import FOOD_RESPONSES, LOFTING_MODELS, direct_effects, food_and_famine, soot

# (name in outputs, register id, column of emission_factors or None)
INPUTS = [
    ("frac_employed", "frac_employed", None),
    ("frac_urban", "frac_urban", None),
    ("sigma15", "sigma15_fatality", None),
    ("b_exponent", "sigma_yield_exponent", None),
    ("ru_rural_factor", "russia_nonurban_scaling", None),
    ("fuel_per_capita", "fuel_per_capita", None),
    ("ef_wood", "emission_factors", 0),
    ("ef_petroleum", "emission_factors", 1),
    ("ef_plastics", "emission_factors", 2),
    ("ef_roofing", "emission_factors", 3),
    ("modern_fuel_ratio", "modern_fuel_ratio", None),
    ("loft_wagman", "lofting_fraction_wagman", None),
    ("loft_reisner", "lofting_fraction_reisner", None),
    ("trade_threshold", "famine_trade_threshold", None),
    ("resilient_realised", "resilient_food_realisation", None),
    ("fallout_ff", "fallout_fission_fraction", None),
    ("fallout_ld50", "fallout_ld50", None),
    ("fallout_pf10", "fallout_shelter_pf10_fraction", None),
    ("fallout_wind", "fallout_wind_case", None),
]
NAMES = [i[0] for i in INPUTS]


def ppf(dist: dict, u: np.ndarray, col: int | None = None) -> np.ndarray:
   #inverse CDF of a register distribution
    t = dist["type"]
    if col is not None:  # emission factors: triangular per fuel type
        v = dist["value"]
        lo, mo, hi = v["low"][col], v["mode"][col], v["high"][col]
        return stats.triang.ppf(u, (mo - lo) / (hi - lo), loc=lo, scale=hi - lo)
    if t == "uniform":
        return dist["low"] + u * (dist["high"] - dist["low"])
    if t == "loguniform":
        return np.exp(np.log(dist["low"]) + u * (np.log(dist["high"]) - np.log(dist["low"])))
    if t == "logitnormal_ci":
        lo, hi = logit(dist["p5"]), logit(dist["p95"])
        return expit((lo + hi) / 2 + (hi - lo) / (2 * Z95) * stats.norm.ppf(u))
    if t == "discrete":
        vals, w = np.asarray(dist["values"], float), np.asarray(dist["weights"], float)
        cdf = np.cumsum(w) / w.sum()
        return vals[np.searchsorted(cdf, u, side="right").clip(0, len(vals) - 1)]
    if t == "fixed":
        return np.full_like(u, dist["value"], dtype=float)
    raise ValueError(t)


def to_physical(U: np.ndarray, reg: Registry) -> pd.DataFrame:
    return pd.DataFrame({name: ppf(reg.items[rid].dist, U[:, j], col)
                         for j, (name, rid, col) in enumerate(INPUTS)})


def evaluate_physical(X: pd.DataFrame, reg: Registry | None = None, seed: int = 0) -> pd.DataFrame:
    """Run the full chain for given physical input values (one row per war)."""
    reg = reg or load_registry()
    n = len(X)
    reg.overrides = {rid: X[name].to_numpy() for name, rid, col in INPUTS if col is None}
    reg.overrides["emission_factors"] = X[["ef_wood", "ef_petroleum", "ef_plastics", "ef_roofing"]].to_numpy()
    rng = np.random.default_rng(seed)
    d = sample_stochastic(reg, n, rng, deterministic=True)
    d = d.join(direct_effects(d, reg, rng, deterministic=True))
    d = d.join(soot(d, reg, rng))
    d = d.join(food_and_famine(d, reg, rng))
    reg.overrides = {}
    return d


def evaluate(U: np.ndarray, reg: Registry | None = None) -> pd.DataFrame:
    reg = reg or load_registry()
    return evaluate_physical(to_physical(U, reg), reg)


OUTPUTS = (["deaths_total", "fallout_total", "deaths_incl_fallout", "emitted_Tg"] + [f"strat_Tg_{m}" for m in LOFTING_MODELS]
           + [f"total_{m}_{r}" for m in LOFTING_MODELS for r in FOOD_RESPONSES])
