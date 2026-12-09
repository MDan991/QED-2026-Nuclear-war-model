import numpy as np, rasterio
from rasterio.windows import Window
SRC = "/vsizip/data/raw/ghsl/ghs_pop_2025_30ss.zip/GHS_POP_E2025_GLOBE_R2023A_4326_30ss_V1_0.tif"
tot = 0.0
with rasterio.open(SRC) as s:
    for r0 in range(0, s.height, 1200):
        a = s.read(1, window=Window(0, r0, s.width, min(1200, s.height - r0))).astype(np.float64)
        tot += a[a > 0].sum()
print(f"GHSL 2025 world population: {tot/1e9:.3f} billion")
