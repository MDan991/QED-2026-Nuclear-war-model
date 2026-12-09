"""Stages C-E: direct effects (Phase 1), soot (Phase 2), food/famine (Phase 3), long-term (Phase 5)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .direct_effects import PROC
from .distributions import draw, sample
from .registry import Registry


def _curve(arr, i_sig, b, bgrid, k, extend="marginal"):
    """evaluate cumulative curve arr[i_sig, j_b, :] at b (linear interpolation in b) and count k.
    if it oges over just extend at the marginal rate ( last 10%) ("marginal")
    or at  average rate ("average"). Returns (value, extended_flag)."""
    j = np.clip(np.searchsorted(bgrid, b) - 1, 0, len(bgrid) - 2)
    w = (b - bgrid[j]) / (bgrid[j + 1] - bgrid[j])
    lo, hi = arr[i_sig, j, :], arr[i_sig, j + 1, :]
    N = arr.shape[-1]
    kk = np.clip(k, 0, N)
    take = lambda c: np.where(kk > 0, c[np.maximum(kk - 1, 0)], 0.0)
    v = (1 - w) * take(lo) + w * take(hi)
    extra = np.maximum(k - N, 0)
    if extra.any():
        end = (1 - w) * lo[-1] + w * hi[-1]
        m = max(N // 10, 1)
        rate = ((1 - w) * (lo[-1] - lo[-1 - m]) + w * (hi[-1] - hi[-1 - m])) / m if extend == "marginal" else end / N
        v = v + extra * rate
    return v, extra > 0


def direct_effects(wars: pd.DataFrame, reg: Registry, rng: np.random.Generator, deterministic: bool = False) -> pd.DataFrame:
    """uses the precomputed cases
      US is open-RIOSOP. RUS side calculates greedy, then greedy is ran on the US; ratio between greedy and open-riosop is determined (<1) and multipled by russia
    Still excludes injuries and later deaths (excluded_other_direct).
    """
    C = np.load(PROC / "phase1_curves.npz")
    for i in ("excluded_fallout", "excluded_other_direct", "overlap_rule", "population_grid", "us_target_set",
              "urban_adjacent_definition", "target_order", "surface_burst_sigma_factor", "fire_zone_area_15kt_scaling"):
        reg[i]  # mark as used in the audit
    n = len(wars)
    s_vals = draw(reg, "sigma15_fatality", n, rng)
    i_sig = np.searchsorted(C["sigma15"], s_vals)
    b = draw(reg, "sigma_yield_exponent", n, rng)
    p_us = reg["side_split"].dist["value"]
    nu, nn = wars.n_urban.to_numpy(), wars.n_nonurban.to_numpy()
    if deterministic:
        ku_us, kn_us = np.rint(nu * p_us).astype(int), np.rint(nn * p_us).astype(int)
    else:
        ku_us, kn_us = rng.binomial(nu, p_us), rng.binomial(nn, p_us)
    ku_ru, kn_ru = nu - ku_us, nn - kn_us
    reg["russia_targeting_transfer"]
    rural = draw(reg, "russia_nonurban_scaling", n, rng)
    bg = C["b"]

    out = {}
    for kind in ("", "_burned"):
        ev = lambda name, k, ext="marginal": np.array([_curve(C[name + kind], i_sig[t], b[t], bg, k[t], ext)[0] for t in range(n)])
        us_u = ev("us_urban", ku_us)
        us_n = ev("us_nonurban", kn_us, "average")
        ratio = ev("us_urban", np.minimum(ku_ru, int(C["n_us_urban"]))) / np.maximum(
            ev("us_urban_greedy", np.minimum(ku_ru, int(C["n_us_urban"]))), 1.0)
        ru_u = ratio * ev("ru_urban_greedy", ku_ru)
        ru_n = rural * ev("us_nonurban", kn_ru, "average")
        tag = "deaths" if kind == "" else "fire_zone_pop"
        out |= {f"{tag}_us": us_u + us_n, f"{tag}_ru": ru_u + ru_n, f"{tag}_total": us_u + us_n + ru_u + ru_n}
        if kind == "":
            out |= {"deaths_us_urban": us_u, "deaths_ru_urban": ru_u, "realistic_to_greedy_ratio": ratio}
            # Fallout (ratio method, LOWER BOUND): ratio x blast/fire deaths caused by surface bursts
            reg["fallout_method"]
            sev = lambda name, k, ext="marginal": np.array([_curve(C[name + "_surface"], i_sig[t], b[t], bg, k[t], ext)[0] for t in range(n)])
            surf_us = sev("us_urban", ku_us) + sev("us_nonurban", kn_us, "average")
            surf_ru = ratio * sev("ru_urban_greedy", ku_ru) + rural * sev("us_nonurban", kn_ru, "average")
            f_us = reg["fallout_ratio_us"].dist["value"] * surf_us
            f_ru = reg["fallout_ratio_ru"].dist["value"] * surf_ru
            out |= {"fallout_ratio_us": f_us, "fallout_ratio_ru": f_ru, "fallout_ratio_total": f_us + f_ru,
                    "surface_burst_blast_deaths": surf_us + surf_ru}
            # Fallout, WSEG-10 model (main estimate): see model/fallout.py and scripts/build_fallout_curves.py
            surf_us_urban = sev("us_urban", ku_us)
            surf_ru_urban = ratio * sev("ru_urban_greedy", ku_ru)
            out |= fallout_wseg(reg, rng, n, ku_us, kn_us, kn_ru, surf_us_urban, surf_ru_urban)
    out |= {"sigma15": s_vals, "b_exponent": b, "ru_rural_factor": rural, "k_urban_us": ku_us, "k_urban_ru": ku_ru,
            "k_nonurban_us": kn_us, "k_nonurban_ru": kn_ru,
            "extended_beyond_openrisop": (ku_us > C["n_us_urban"]) | (kn_us > C["n_us_nonurban"])
                                         | (kn_ru > C["n_us_nonurban"]) | (ku_ru > C["ru_urban_greedy"].shape[-1])}
    out["deaths_incl_fallout"] = out["deaths_total"] + out["fallout_total"]
    return pd.DataFrame(out, index=wars.index)


def _hist_at(ks: np.ndarray, H: np.ndarray, k: float) -> np.ndarray:
    if k <= 0:
        return np.zeros(H.shape[-1])
    if k <= ks[0]:
        return H[0] * k / ks[0]
    if k >= ks[-1]:
        return H[-1] * k / ks[-1]
    j = np.searchsorted(ks, k)
    w = (k - ks[j - 1]) / (ks[j] - ks[j - 1])
    return (1 - w) * H[j - 1] + w * H[j]


def fallout_wseg(reg: Registry, rng: np.random.Generator, n, ku_us, kn_us, kn_ru, surf_us_urban, surf_ru_urban) -> dict:
    from .fallout import deaths_from_histogram
    F = np.load(PROC / "fallout_curves.npz")
    for i in ("fallout_method", "wseg10_implementation", "fallout_wind_shear", "fallout_dose_response",
              "fallout_prompt_masking", "russia_counterforce_targets"):
        reg[i]
    w = draw(reg, "fallout_wind_case", n, rng).astype(int)
    ff = draw(reg, "fallout_fission_fraction", n, rng)
    ld50 = draw(reg, "fallout_ld50", n, rng)
    f10 = draw(reg, "fallout_shelter_pf10_fraction", n, rng)
    s_share = reg["ru_nonurban_surface_share"].dist["value"]
    ffs = ff / float(F["ff_base"])
    res = {k: np.zeros(n) for k in ("fallout_us_urban", "fallout_us_nonurban", "fallout_ru_cf")}
    for t in range(n):
        hu = _hist_at(F["us_urban_k"], F["us_urban_hist"][w[t]], ku_us[t])
        hn = _hist_at(F["us_nonurban_k"], F["us_nonurban_hist"][w[t]], kn_us[t])
        hr = _hist_at(F["ru_cf_k"], F["ru_cf_hist"][w[t]], kn_ru[t] * s_share)
        d = deaths_from_histogram(np.vstack([hu, hn, hr]), ld50[t], f10[t], ffs[t])
        res["fallout_us_urban"][t], res["fallout_us_nonurban"][t], res["fallout_ru_cf"][t] = d
    ratio_urban = np.where(surf_us_urban > 1, res["fallout_us_urban"] / np.maximum(surf_us_urban, 1), 0.0)
    ru_urban = ratio_urban * surf_ru_urban
    us = res["fallout_us_urban"] + res["fallout_us_nonurban"]
    ru = ru_urban + res["fallout_ru_cf"]
    return res | {"fallout_ru_urban": ru_urban, "fallout_us": us, "fallout_ru": ru, "fallout_total": us + ru,
                  "fallout_wind_case": w, "fallout_ff": ff, "fallout_ld50": ld50, "fallout_pf10_frac": f10,
                  "fallout_urban_ratio": ratio_urban}


LOFTING_MODELS = ("toon_robock", "wagman", "reisner") #we hate robock he's a bum


def soot_per_person_g(reg: Registry, n: int, rng: np.random.Generator) -> np.ndarray:
    """Post-rainout soot (g) per person living in a fire zone: Mf * sum_i(F_i Q_i S_i C_i) * R (Toon 2007 Eq. 5)."""
    Mf = draw(reg, "fuel_per_capita", n, rng)
    F = np.asarray(reg["fuel_fractions"].dist["value"])
    ef = reg["emission_factors"].dist["value"]
    reg["emission_factors"]
    S = (np.asarray(reg.overrides["emission_factors"]) if "emission_factors" in reg.overrides else
         np.column_stack([rng.triangular(lo, mo, hi, n) for lo, mo, hi in zip(ef["low"], ef["mode"], ef["high"])]))
    Q = reg["fraction_fuel_burned"].dist["value"]
    C = draw(reg, "modern_fuel_ratio", n, rng)[:, None]
    R = reg["rainout_survival"].dist["value"]
    return Mf * (S * F * Q * C).sum(axis=1) * R


def soot(draws: pd.DataFrame, reg: Registry, rng: np.random.Generator) -> pd.DataFrame:
   
    n = len(draws)
    g = soot_per_person_g(reg, n, rng)
    emitted = draws.fire_zone_pop_total.to_numpy() * g / 1e12
    out = {"soot_g_per_person": g, "emitted_Tg": emitted}
    reg["lofting_model"]
    for m in LOFTING_MODELS:
        f = draw(reg, f"lofting_fraction_{m}", n, rng)
        out[f"strat_Tg_{m}"] = emitted * f
    return pd.DataFrame(out, index=draws.index)


FOOD_RESPONSES = ("no_trade", "trade", "trade_resilient")


def famine_share(soot_tg: np.ndarray, response: str, reg: Registry, rng: np.random.Generator,
                 t0: np.ndarray | None = None, realised: np.ndarray | None = None) -> np.ndarray:
    n = len(soot_tg)
    c = reg["famine_curve_no_trade"].dist["value"]
    no_trade = np.interp(soot_tg, c["soot_Tg"], c["share"])
    if response == "no_trade":
        return no_trade
    t0 = sample(reg["famine_trade_threshold"].dist, n, rng) if t0 is None else t0
    end = reg["famine_trade_at_150"].dist["value"]
    trade = np.minimum(np.clip((soot_tg - t0) / (150.0 - t0), 0, None) * end, no_trade)
    if response == "trade":
        return trade
    if response == "trade_resilient":
        realised = sample(reg["resilient_food_realisation"].dist, n, rng) if realised is None else realised
        return trade * (1 - realised)
    raise ValueError(response)


def food_and_famine(draws: pd.DataFrame, reg: Registry, rng: np.random.Generator) -> pd.DataFrame:
    reg["famine_applies_to_survivors"]; reg["xia_population_base"]; reg["food_response"]
    n = len(draws)
    t0 = draw(reg, "famine_trade_threshold", n, rng)
    realised = draw(reg, "resilient_food_realisation", n, rng)
    pop = reg["world_population_2025"].dist["value"]
    direct = (draws.deaths_incl_fallout if "deaths_incl_fallout" in draws else draws.deaths_total).to_numpy()
    out = {"trade_threshold_Tg": t0, "resilient_realised": realised}
    for m in LOFTING_MODELS:
        T = draws[f"strat_Tg_{m}"].to_numpy()
        for r in FOOD_RESPONSES:
            f = famine_share(T, r, reg, rng, t0, realised)
            out[f"famine_{m}_{r}"] = f * (pop - direct)
            out[f"total_{m}_{r}"] = f * (pop - direct) + direct
    return pd.DataFrame(out, index=draws.index)

