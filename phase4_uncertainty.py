# Provenance: Original code written for this project with an AI assistant (Claude); no code copied
# from external sources (e.g. Stack Exchange). Sobol sampling/analysis are calls to the SALib
# library (MIT), not copied code. Chart colours #2a78d6, #eb6834, #1baf7a, #fcfcfb, #52514e,
# #0b0b0b, #cde2fb are from the 'dataviz' skill's default palette (Anthropic). See PROVENANCE.md.
"""uncertainty analysis.
1. Monte Carlo results by lofting model x food response (from data/processed/draws.csv).
2. Global sensitivity: Sobol first-order (S1) and total-order (ST) indices (SALib), plus Spearman.
3. First-order error propagation (FOEPA, the IM-3 method) vs Monte Carlo.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from SALib.analyze import sobol as sobol_analyze
from SALib.sample import sobol as sobol_sample
from scipy.stats import spearmanr

from model.pipeline import INPUTS, NAMES, evaluate, evaluate_physical, ppf, to_physical
from model.registry import load_registry
from model.stages import FOOD_RESPONSES, LOFTING_MODELS

ROOT = Path(__file__).resolve().parent.parent
PROC, FIG = ROOT / "data/processed", ROOT / "docs/figures"
FIG.mkdir(parents=True, exist_ok=True)
KEY = {"deaths_incl_fallout": "Prompt + fallout deaths",
       "strat_Tg_toon_robock": "Stratospheric soot (Toon/Robock)",
       "total_toon_robock_no_trade": "Total deaths: Toon/Robock, no trade",
       "total_wagman_trade": "Total deaths: Wagman, trade"}
reg = load_registry()
res: dict = {}

# Sobol
N = 2048
problem = {"num_vars": len(NAMES), "names": NAMES, "bounds": [[0, 1]] * len(NAMES)}
U = sobol_sample.sample(problem, N, calc_second_order=False, seed=7)
Y = evaluate(U, reg)
sob = {}
for out in KEY:
    s = sobol_analyze.analyze(problem, Y[out].to_numpy(), calc_second_order=False, seed=7)
    sob[out] = pd.DataFrame({"S1": s["S1"], "S1_conf": s["S1_conf"], "ST": s["ST"], "ST_conf": s["ST_conf"]}, index=NAMES)
    print(f"\nSobol indices: {KEY[out]}\n", sob[out].sort_values("ST", ascending=False).round(3).head(8).to_string())
pd.concat(sob, names=["output", "input"]).to_csv(PROC / "phase4_sobol.csv")

# Spearman 
draws = pd.read_csv(PROC / "draws.csv")
draws["loft_wagman"] = draws.strat_Tg_wagman / draws.emitted_Tg
cols = {"fallout_ff": "fallout_ff", "fallout_ld50": "fallout_ld50", "frac_employed": "frac_employed", "frac_urban": "frac_urban", "sigma15": "sigma15", "b_exponent": "b_exponent",
        "ru_rural_factor": "ru_rural_factor", "soot_per_person": "soot_g_per_person", "loft_wagman": "loft_wagman",
        "trade_threshold": "trade_threshold_Tg", "resilient_realised": "resilient_realised"}
spear = pd.DataFrame({out: {k: spearmanr(draws[c], draws[out])[0] for k, c in cols.items()} for out in KEY})
spear.to_csv(PROC / "phase4_spearman.csv")
print("\nSpearman rank correlations\n", spear.round(2).to_string())

# ---------------------------------------------------------------- 3. FOEPA vs MC
X0 = to_physical(np.full((1, len(NAMES)), 0.5), reg)
sd = {}
for j, (name, rid, col) in enumerate(INPUTS):
    sd[name] = float(np.std(ppf(reg.items[rid].dist, np.linspace(0.0005, 0.9995, 4000), col)))
rows = [X0.copy()]
for name, rid, col in INPUTS:
    if name == "sigma15":  # only two allowed values: difference between them
        lo, hi = X0.copy(), X0.copy(); lo[name], hi[name] = 1.0, 1.15
    else:
        h = 0.1 * sd[name]
        lo, hi = X0.copy(), X0.copy(); lo[name] -= h; hi[name] += h
    rows += [lo, hi]
F = evaluate_physical(pd.concat(rows, ignore_index=True), reg)
foe = {}
for out in KEY:
    f0 = F[out].iloc[0]
    var_lin = var_log = 0.0
    contrib = {}
    for k, (name, *_ ) in enumerate(INPUTS):
        if name == "fallout_wind":  # categorical (wind case index): no derivative; covered by Sobol
            contrib[name] = 0.0
            continue
        flo, fhi = F[out].iloc[1 + 2 * k], F[out].iloc[2 + 2 * k]
        dx = 0.15 if name == "sigma15" else 0.2 * sd[name]
        dfdx = (fhi - flo) / dx
        contrib[name] = (dfdx * sd[name]) ** 2
        var_lin += contrib[name]
        if flo > 0 and fhi > 0:
            var_log += ((np.log(fhi) - np.log(flo)) / dx * sd[name]) ** 2
    sl, sg = np.sqrt(var_lin), np.sqrt(var_log)
    mc = Y[out].quantile([0.05, 0.5, 0.95])
    foe[out] = {"f_at_median_inputs": f0, "sigma_linear": sl,
                "linear_p5": f0 - 1.645 * sl, "linear_p95": f0 + 1.645 * sl,
                "log_p5": f0 * np.exp(-1.645 * sg), "log_p95": f0 * np.exp(1.645 * sg),
                "mc_p5": mc[0.05], "mc_median": mc[0.5], "mc_p95": mc[0.95], "mc_mean": Y[out].mean(),
                "top_linear_contributors": sorted(contrib, key=contrib.get, reverse=True)[:3]}
    print(f"\nFOEPA vs MC: {KEY[out]}: " + json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in foe[out].items()}))
res["foepa_vs_mc"] = foe
res["sobol_N"] = int(N); res["sobol_evals"] = int(len(U))

# ---------------------------------------------------------------- 1. conditional table
cond = {}
for m in LOFTING_MODELS:
    for r in FOOD_RESPONSES:
        q = draws[f"total_{m}_{r}"].quantile([0.05, 0.5, 0.95])
        cond[f"{m}|{r}"] = [q[0.05], q[0.5], q[0.95]]
res["conditional_total_deaths"] = cond
(PROC / "phase4_results.json").write_text(json.dumps(res, indent=1, default=float))

# ---------------------------------------------------------------- 4. figures
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
COL = {"toon_robock": "#2a78d6", "wagman": "#eb6834", "reisner": "#1baf7a"}
LAB = {"toon_robock": "Toon/Robock", "wagman": "Wagman", "reisner": "Reisner"}
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.6, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left"})

def save(fig, name):
    fig.savefig(FIG / name, dpi=200, bbox_inches="tight"); plt.close(fig)

# F1 prompt deaths
fig, ax = plt.subplots(figsize=(7, 3.6))
d = draws.deaths_incl_fallout / 1e6
ax.hist(d, bins=60, color=COL["toon_robock"], edgecolor=SURF, linewidth=0.8)
for q, lab in zip(d.quantile([0.05, 0.5, 0.95]), ["5th", "median", "95th"]):
    ax.axvline(q, color=INK2, lw=1, ls=(0, (3, 3)))
    ax.text(q, ax.get_ylim()[1] * 0.97, f" {lab}\n {q:.0f} M", va="top", ha="left", color=INK2, fontsize=8.5)
ax.set_xlabel("Deaths in the US and Russia from blast, heat, fire and early fallout (millions)")
ax.set_ylabel("Simulated wars")
q5, q50, q95 = d.quantile([0.05, 0.5, 0.95])
ax.set_title(f"Direct deaths: median {q50:.0f} million, 90% of wars between {q5:.0f} and {q95:.0f} million")
save(fig, "fig1_prompt_deaths.png")

# F2 stratospheric soot ECDFs per lofting model
fig, ax = plt.subplots(figsize=(7, 3.8))
for m in LOFTING_MODELS:
    x = np.sort(draws[f"strat_Tg_{m}"].clip(lower=1e-3)); y = np.arange(1, len(x) + 1) / len(x)
    ax.plot(x, y, color=COL[m], lw=2)
    xm = np.median(x); ax.text(xm * 1.08, 0.5, LAB[m], color=INK, fontsize=9, va="center",
                               bbox=dict(boxstyle="round,pad=0.2", fc=SURF, ec=COL[m], lw=1))
for t in (5, 16, 27, 47, 150):
    ax.axvline(t, color=INK2, lw=0.8, ls=(0, (2, 3)))
    ax.text(t, 1.02, f"{t}", ha="center", va="bottom", fontsize=8, color=INK2)
ax.set_xscale("log"); ax.set_xlim(0.05, 200); ax.set_ylim(0, 1)
ax.set_xlabel("Soot reaching the stratosphere (Tg, log scale). Dotted lines: Xia 2022 scenario levels"); ax.set_ylabel("Share of simulated wars at or below")
ax.set_title("Stratospheric soot depends most on which lofting model is right", pad=22)
save(fig, "fig2_soot_by_lofting_model.png")

# F3 total deaths, 3 x 3
fig, ax = plt.subplots(figsize=(7.4, 4.2))
ylabels, ypos = [], []
for i, r in enumerate(FOOD_RESPONSES):
    for k, m in enumerate(LOFTING_MODELS):
        y = i * 4 + k
        lo, me, hi = (np.array(cond[f"{m}|{r}"]) / 1e9)
        ax.plot([lo, hi], [y, y], color=COL[m], lw=2, solid_capstyle="round")
        ax.plot(me, y, "o", ms=8, color=COL[m], mec=SURF, mew=2)
        ax.text(hi * 1.12, y, f"{LAB[m]}  {me:.2f}", va="center", fontsize=8.5, color=INK)
    ylabels.append({"no_trade": "No trade", "trade": "Trade", "trade_resilient": "Trade +\nresilient foods"}[r])
    ypos.append(i * 4 + 1)
ax.set_yticks(ypos, ylabels); ax.invert_yaxis(); ax.set_xscale("log"); ax.set_xlim(0.005, 8)
ax.grid(axis="y", visible=False)
ax.set_xlabel("Total deaths, prompt + famine (billions, log scale). Dot = median, line = 5th–95th percentile")
ax.set_title("Model choice and trade matter more than any single parameter")
save(fig, "fig3_total_deaths_matrix.png")

# F4 Sobol total-order indices
fig, axes = plt.subplots(1, 3, figsize=(10, 3.8), sharey=True)
order = sob["total_toon_robock_no_trade"].ST.sort_values(ascending=True).index
for ax, out in zip(axes, ["deaths_incl_fallout", "strat_Tg_toon_robock", "total_toon_robock_no_trade"]):
    s = sob[out].loc[order]
    ax.barh(range(len(order)), s.ST.clip(lower=0), color=COL["toon_robock"], height=0.7, edgecolor=SURF)
    ax.errorbar(s.ST.clip(lower=0), range(len(order)), xerr=s.ST_conf, fmt="none", ecolor=INK2, lw=0.8)
    ax.set_title(KEY[out], fontsize=9.5); ax.set_xlim(0, 1); ax.grid(axis="y", visible=False)
axes[0].set_yticks(range(len(order)), order)
fig.supxlabel("Sobol total-order index (share of output variance involving this input; bars = 95% CI)", fontsize=9, color=INK2)
fig.suptitle("Which inputs drive the spread (Toon/Robock lofting)", x=0.01, y=1.06, ha="left", fontweight="bold")
save(fig, "fig4_sobol.png")

# F5 FOEPA vs MC
out = "total_toon_robock_no_trade"; f = foe[out]
fig, ax = plt.subplots(figsize=(7, 3.8))
y = Y[out] / 1e9
ax.hist(y, bins=70, density=True, color="#cde2fb", edgecolor=SURF, linewidth=0.6)
ax.text(1.35, 0.45, "Monte Carlo\n(histogram)", color=INK, fontsize=9)
xs = np.linspace(-1.5, 3.5, 400)
mu, s = f["f_at_median_inputs"] / 1e9, f["sigma_linear"] / 1e9
ax.plot(xs, np.exp(-0.5 * ((xs - mu) / s) ** 2) / (s * np.sqrt(2 * np.pi)), color=COL["wagman"], lw=2)
ax.annotate("First-order (IM-3 method)\nnormal approximation", xy=(mu - 1.6 * s, np.exp(-0.5 * 1.6**2) / (s * np.sqrt(2 * np.pi))),
            xytext=(-1.45, 0.62), color=INK, fontsize=8.5, ha="left",
            arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
ax.axvline(0, color=INK, lw=0.8); ax.axvspan(-1.5, 0, color="#f3e0d8", alpha=0.6, lw=0)
ax.text(-0.75, ax.get_ylim()[1] * 0.5, "negative\ndeaths", ha="center", fontsize=8.5, color=INK2)
for v, lab in ((f["mc_p5"], "MC 5th"), (f["mc_p95"], "MC 95th")):
    ax.axvline(v / 1e9, color=INK2, lw=0.8, ls=(0, (3, 3)))
    ax.text(v / 1e9, 0.99, " " + lab, transform=ax.get_xaxis_transform(), ha="left", va="top", fontsize=8, color=INK2)
ax.set_xlim(-1.5, 3.5); ax.set_xlabel("Total deaths (billions), Toon/Robock lofting, no trade"); ax.set_ylabel("Density")
ax.set_title("First-order propagation misplaces the tails of a skewed outcome")
save(fig, "fig5_foepa_vs_mc.png")
print("\nfigures written to", FIG)
