#run phase 0 scenario tree and phase 1 prompt deaths

   # .venv/bin/python -m model.run --n 20000 --seed 1

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .registry import load_registry
from .scenarios import benchmark_nasem_large, benchmark_xia_150, sample_stochastic
from .stages import FOOD_RESPONSES, LOFTING_MODELS, direct_effects, food_and_famine, soot

OUT = Path(__file__).resolve().parent.parent / "data" / "processed"
COLS = ["n_detonations", "n_urban", "mean_yield_urban_kt", "yield_urban_Mt", "yield_total_Mt"]


def summarize(df: pd.DataFrame) -> pd.DataFrame: #inital summary
    q = df[COLS].quantile([0.05, 0.5, 0.95]).T
    q.columns = ["p5", "median", "p95"]
    return q


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    reg = load_registry()
    rng = np.random.default_rng(args.seed)
    stoch = sample_stochastic(reg, args.n, rng)
    bench = pd.concat([benchmark_nasem_large(reg), benchmark_xia_150(reg)], ignore_index=True)

    de = direct_effects(stoch, reg, rng) #direct effects calculation: blast, heat, fire
    stoch = stoch.join(de)
    stoch = stoch.join(soot(stoch, reg, rng))
    stoch = stoch.join(food_and_famine(stoch, reg, rng))
    nasem = benchmark_nasem_large(reg)
    nasem_de = direct_effects(pd.concat([nasem] * 2000, ignore_index=True), reg, rng)

    OUT.mkdir(parents=True, exist_ok=True)
    stoch.to_csv(OUT / "draws.csv", index=False)
    bench.to_csv(OUT / "phase0_benchmarks.csv", index=False)

    pd.set_option("display.float_format", lambda v: f"{v:,.1f}")
    print(f"Stochastic family, {args.n:,} draws (employment base: {stoch.employment_base.iloc[0]})")
    print(summarize(stoch).to_string())
    print("\nBenchmarks")
    print(bench.set_index("family")[COLS].T.to_string())
    D = ["deaths_us", "deaths_ru", "deaths_total", "fallout_total", "deaths_incl_fallout", "fire_zone_pop_total"]
    print("\nPhase 1: PROMPT deaths (blast/thermal/fire) + early fallout (WSEG-10), millions")
    q = (stoch[D] / 1e6).quantile([0.05, 0.5, 0.95]).T
    q.columns = ["p5", "median", "p95"]
    print(q.to_string())
    print(f"draws extrapolated beyond OPEN-RISOP/greedy curve length: {stoch.extended_beyond_openrisop.mean():.1%}")
    print(f"realistic/greedy targeting ratio (applied to Russia), median: {stoch.realistic_to_greedy_ratio.median():.2f}")
    S = ["emitted_Tg"] + [f"strat_Tg_{m}" for m in LOFTING_MODELS]
    print("\nPhase 2: soot (Tg). emitted = after rainout; strat = reaching the stratosphere, per lofting model")
    qs = stoch[S].quantile([0.05, 0.5, 0.95]).T
    qs.columns = ["p5", "median", "p95"]
    print(qs.to_string())
    print("\nPhase 3: TOTAL deaths (prompt + fallout + famine), billions: median [5th-95th] by lofting model x food response")
    rows = []
    for m in LOFTING_MODELS:
        row = {}
        for r in FOOD_RESPONSES:
            q = stoch[f"total_{m}_{r}"].quantile([0.05, 0.5, 0.95]) / 1e9
            row[r] = f"{q[0.5]:.2f} [{q[0.05]:.2f}-{q[0.95]:.2f}]"
        rows.append(pd.Series(row, name=m))
    print(pd.DataFrame(rows).to_string())
    qn = (nasem_de[D] / 1e6).quantile([0.05, 0.5, 0.95]).T
    qn.columns = ["p5", "median", "p95"]
    print("\nNASEM Large Scale benchmark (fixed counts, uncertain sigma15/b/side split), millions")
    print(qn.to_string())
    print()
    print(reg.audit_text())


if __name__ == "__main__":
    main()
