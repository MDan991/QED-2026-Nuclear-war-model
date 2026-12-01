"""sampling from the distribution specs used in the assumptions register.

wide multiplicative uncertainties are specified by percentiles (p5, p95) and sampled
in log space (lognormal_ci) or logit space for fractions (logitnormal_ci), so  senseitivty coeffs, monte carlo, and uncertainty calculations
can run well.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats
from scipy.special import expit, logit

Z95 = stats.norm.ppf(0.95)  # 1.645

#samples n values from a distribution
def sample(dist: dict[str, Any], n: int, rng: np.random.Generator) -> np.ndarray:
    t = dist["type"]
    if t == "fixed":
        return np.full(n, dist["value"], dtype=float)
    if t == "uniform":
        return rng.uniform(dist["low"], dist["high"], n)
    if t == "loguniform":
        return np.exp(rng.uniform(np.log(dist["low"]), np.log(dist["high"]), n))
    if t == "triangular":
        return rng.triangular(dist["low"], dist["mode"], dist["high"], n)
    if t == "lognormal_ci":
        lo, hi = np.log(dist["p5"]), np.log(dist["p95"])
        return np.exp(rng.normal((lo + hi) / 2, (hi - lo) / (2 * Z95), n))
    if t == "logitnormal_ci":
        lo, hi = logit(dist["p5"]), logit(dist["p95"])
        return expit(rng.normal((lo + hi) / 2, (hi - lo) / (2 * Z95), n))
    if t == "discrete":
        vals = np.asarray(dist["values"])
        w = np.asarray(dist["weights"], dtype=float)
        return rng.choice(vals, size=n, p=w / w.sum())
    raise ValueError(f"unknown distribution type '{t}'")


def median(dist: dict[str, Any]) -> float:
    t = dist["type"]
    if t == "fixed":
        return float(dist["value"])
    if t == "lognormal_ci":
        return float(np.sqrt(dist["p5"] * dist["p95"]))
    if t == "logitnormal_ci":
        return float(expit((logit(dist["p5"]) + logit(dist["p95"])) / 2))
    if t == "uniform":
        return (dist["low"] + dist["high"]) / 2
    if t == "loguniform":
        return float(np.sqrt(dist["low"] * dist["high"]))
    raise ValueError(f"no analytic median for '{t}'")


def draw(reg, key: str, n: int, rng: np.random.Generator) -> np.ndarray:
    a = reg[key]
    if key in reg.overrides:
        v = np.asarray(reg.overrides[key])
        if v.shape[0] != n:
            raise ValueError(f"override for {key} has {v.shape[0]} rows, expected {n}")
        return v
    return sample(a.dist, n, rng)
