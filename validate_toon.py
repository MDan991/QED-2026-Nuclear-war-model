"""validates phase 1 against toon Tables 4 and 6 (15 kt airbursts, greedy targeting).
"""
import time
import numpy as np
from model.direct_effects import greedy_curve

TOON = {  # Toon 2007: Table 4 (1 airburst, densest city) and Table 6 (50 airbursts)
    "USA": {1: 206_000, 50: 4_056_000},
    "RUS": {1: 299_000, 50: 6_273_000},
}
for iso, ref in TOON.items():
    for s15 in (1.15, 1.0):
        t = time.time()
        d, burned = greedy_curve(iso, np.full(50, 15.0), np.zeros(50, bool), s15, 1 / 3)
        print(f"{iso} sigma15={s15:4.2f}: 1 weapon {d[0]/1e3:7.0f}k (Toon {ref[1]/1e3:.0f}k, ratio {d[0]/ref[1]:.2f}) | "
              f"50 weapons {d[49]/1e6:5.2f}M (Toon {ref[50]/1e6:.2f}M, ratio {d[49]/ref[50]:.2f}) | "
              f"burned-zone pop 50 wpns {burned[49]/1e6:.1f}M | {time.time()-t:.0f}s")
