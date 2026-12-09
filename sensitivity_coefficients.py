# Provenance: Original code written for this project with an AI assistant (Claude); no code copied
# from external sources (e.g. Stack Exchange). See PROVENANCE.md.
"""First-order sensitivity coefficients S_i = df/dx_i at the median inputs (IM-3 style),
with each input's standard deviation, the RSS contribution (S_i * sigma_i)^2 and the elasticity
(df/f)/(dx/x). Central differences of +/-0.1 sigma; sigma15 uses its two allowed values (1.0, 1.15).
Writes data/processed/sensitivity_coefficients.csv.
"""
import numpy as np
import pandas as pd

from model.pipeline import INPUTS, NAMES, evaluate_physical, ppf, to_physical
from model.registry import load_registry

reg = load_registry()
X0 = to_physical(np.full((1, len(NAMES)), 0.5), reg)
sd = {n: float(np.std(ppf(reg.items[r].dist, np.linspace(0.0005, 0.9995, 4000), c))) for n, r, c in INPUTS}
rows = [X0.copy()]
for n, *_ in INPUTS:
    lo, hi = X0.copy(), X0.copy()
    if n == "sigma15":
        lo[n], hi[n] = 1.0, 1.15
    else:
        lo[n] -= 0.1 * sd[n]; hi[n] += 0.1 * sd[n]
    rows += [lo, hi]
F = evaluate_physical(pd.concat(rows, ignore_index=True), reg)

OUT = {"deaths_incl_fallout": ("Direct deaths (prompt + fallout)", 1e6, "M deaths"),
       "fallout_total": ("Fallout deaths", 1e6, "M deaths"),
       "strat_Tg_toon_robock": ("Strat. soot, Toon/Robock", 1, "Tg"),
       "total_toon_robock_no_trade": ("Total deaths, Toon/Robock, no trade", 1e6, "M deaths"),
       "total_wagman_trade": ("Total deaths, Wagman, trade", 1e6, "M deaths")}
recs = []
for out, (label, scale, unit) in OUT.items():
    f0 = F[out].iloc[0]
    var = 0.0
    tmp = []
    for k, (n, *_ ) in enumerate(INPUTS):
        if n == "fallout_wind":  # categorical wind case: no derivative (covered by Sobol)
            continue
        dx = 0.15 if n == "sigma15" else 0.2 * sd[n]
        S = (F[out].iloc[2 + 2 * k] - F[out].iloc[1 + 2 * k]) / dx
        c = (S * sd[n]) ** 2; var += c
        x0 = float(X0[n].iloc[0])
        tmp.append({"output": label, "input": n, "x_median": x0, "sigma_x": sd[n],
                    f"S_i [{unit} per unit x]": S / scale, f"S_i*sigma_x [{unit}]": S * sd[n] / scale,
                    "elasticity": S * x0 / f0 if f0 else np.nan, "_c": c})
    for t in tmp:
        t["share_of_RSS_variance"] = t.pop("_c") / var
    recs += tmp
    print(f"\n=== {label}: f(median inputs) = {f0/scale:,.2f} {unit}; first-order sigma = {np.sqrt(var)/scale:,.2f} {unit}")
    df = pd.DataFrame(tmp).drop(columns="output").sort_values("share_of_RSS_variance", ascending=False)
    with pd.option_context("display.float_format", lambda v: f"{v:,.4g}"):
        print(df[df.share_of_RSS_variance > 0.001].to_string(index=False))
pd.DataFrame(recs).to_csv("data/processed/sensitivity_coefficients.csv", index=False)
