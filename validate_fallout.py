
"""validates the WSEG-10 fallout model against published counterforce-attack death estimates.

US:     OPEN-RISOP 1.00 COUNTERFORCE-ONLY attack (1,018 detonations) vs
        OTA 1979/1986: 2-20 M US deaths (via Rodriguez 2019); Daugherty, Levi & von Hippel 1986:
        13-34 M for 2,839 warheads / 1,342 Mt, scaled by Rodriguez to 6.6-14 M for ~1,244 warheads.
Russia: constructed counterforce list (300 surface bursts) vs McKinzie et al. 2001 (NRDC):
        8-12 M deaths for a 1,289-warhead MAO-1 counterforce attack (via Rodriguez 2019).

prompt (Phase 1 physics, mid parameters) + fallout, fallout inputs sampled from the register.
"""
import numpy as np
import pandas as pd

from model.direct_effects import PROC, ROOT, detonate, load_country
from model.fallout import WSEG10, add_dose, deaths_from_histogram, pop_dose_histogram, produces_local_fallout
from model.registry import load_registry
from model.distributions import sample

reg = load_registry()
WINDS = [(mph, th) for mph in (15, 30) for th in (60, 90, 120)]
rng = np.random.default_rng(5)


def attack(iso, lats, lons, ylds, surface):
    """return prompt deaths and survivor-by-dose histograms (one per wind case) for a full attack."""
    hists, prompt = [], None
    for mph, th in WINDS:
        regs = load_country(iso)
        dose = [np.zeros_like(r.pop) for r in regs]
        p = 0.0
        models = {}
        for la, lo, y, s in zip(lats, lons, ylds, surface):
            for r, dg in zip(regs, dose):
                rr, cc = r.latlon_to_rc(la, lo)
                if 0 <= rr < r.pop.shape[0] and 0 <= cc < r.pop.shape[1]:
                    p += detonate(r, rr, cc, y, s, 1.15, 5 / 12)[0]
            if s:
                m = models.setdefault(y, WSEG10(y / 1000, ff=0.5, wind_mph=mph, shear=0.23))
                for r, dg in zip(regs, dose):
                    add_dose(r, la, lo, m, th, dg)
        hists.append(sum(pop_dose_histogram(r.pop, dg) for r, dg in zip(regs, dose)))
        prompt = p
    return prompt, np.array(hists)


def fallout_distribution(hists, n=20000):
    w = rng.integers(0, len(WINDS), n)
    ff = sample(reg["fallout_fission_fraction"].dist, n, rng)
    ld = sample(reg["fallout_ld50"].dist, n, rng)
    f10 = sample(reg["fallout_shelter_pf10_fraction"].dist, n, rng)
    return np.array([deaths_from_histogram(hists[w[t]], ld[t], f10[t], ff[t] / 0.5)[0] for t in range(n)])


def report(label, prompt, fall, refs):
    q = np.quantile(fall, [0.05, 0.5, 0.95]) / 1e6
    tq = np.quantile(prompt + fall, [0.05, 0.5, 0.95]) / 1e6
    print(f"\n{label}\n  prompt deaths: {prompt/1e6:.1f} M\n  fallout deaths: median {q[1]:.1f} M (90%: {q[0]:.1f}-{q[2]:.1f})"
          f"\n  prompt + fallout: median {tq[1]:.1f} M (90%: {tq[0]:.1f}-{tq[2]:.1f})\n  published: {refs}")
    return q, tq


cf = pd.read_excel(ROOT / "data/raw/openrisop/TARGET LAYDOWNS/OPEN-RISOP 1.00 COUNTERFORCE-ONLY ATTACK.xlsx")
cf.columns = ["lat", "lon", "county", "state", "yield_kt", "hob_m"]
cf_surface = produces_local_fallout(cf.yield_kt.values, cf.hob_m.values)
p_us, h_us = attack("USA", cf.lat.values, cf.lon.values, cf.yield_kt.values, cf_surface)
q_us = report(f"US: OPEN-RISOP counterforce-only ({len(cf)} detonations, {int(cf_surface.sum())} fallout-producing (G&D 2.128.1), {cf.yield_kt.sum()/1000:.0f} Mt)",
              p_us, fallout_distribution(h_us), "OTA 2-20 M (most reasonable ~14 M); Daugherty 1986 13-34 M (2,839 warheads), scaled 6.6-14 M")

ru = pd.read_csv(PROC / "russia_counterforce_aimpoints.csv")
p_ru, h_ru = attack("RUS", ru.lat.values, ru.lon.values, ru.yield_kt.values, np.ones(len(ru), bool))
q_ru = report(f"Russia: constructed counterforce list ({len(ru)} surface bursts, {ru.yield_kt.sum()/1000:.0f} Mt)",
              p_ru, fallout_distribution(h_ru), "McKinzie et al. 2001 (NRDC): 8-12 M for 1,289 warheads (MAO-1)")
pd.DataFrame({"case": ["us_counterforce", "ru_counterforce"], "prompt_M": [p_us / 1e6, p_ru / 1e6],
              "fallout_p5_M": [q_us[0][0], q_ru[0][0]], "fallout_med_M": [q_us[0][1], q_ru[0][1]],
              "fallout_p95_M": [q_us[0][2], q_ru[0][2]]}).to_csv(PROC / "fallout_validation.csv", index=False)
