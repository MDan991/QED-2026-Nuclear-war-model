from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.windows import from_bounds

ROOT = Path(__file__).resolve().parent.parent
SRC = "/vsizip/" + str(ROOT / "data/raw/ghsl/ghs_pop_2025_30ss.zip") + "/GHS_POP_E2025_GLOBE_R2023A_4326_30ss_V1_0.tif"
OUT = ROOT / "data/processed"

# (iso3, region, lon_min, lat_min, lon_max, lat_max)
REGIONS = [
    ("USA", "conus", -125.0, 24.0, -66.5, 49.5),
    ("USA", "alaska", -180.0, 51.0, -129.0, 72.0),
    ("USA", "hawaii", -161.0, 18.5, -154.5, 22.5),
    ("RUS", "west", 19.0, 41.0, 100.0, 82.0),
    ("RUS", "east", 100.0, 41.0, 180.0, 82.0),
    ("RUS", "chukotka", -180.0, 60.0, -168.0, 72.0),
]

countries = gpd.read_file(ROOT / "data/raw/naturalearth/ne_10m_admin_0_countries.shp")
with rasterio.open(SRC) as src:
    for iso, name, *bounds in REGIONS:
        win = from_bounds(*bounds, transform=src.transform).round_offsets().round_lengths()
        pop = src.read(1, window=win).astype("float32")
        pop[pop < 0] = 0  # nodata
        tr = src.window_transform(win)
        geom = countries.loc[countries.ADM0_A3 == iso, "geometry"]
        mask = rasterize(((g, 1) for g in geom), out_shape=pop.shape, transform=tr, fill=0, dtype="uint8")
        pop *= mask
        prof = src.profile | {"height": pop.shape[0], "width": pop.shape[1], "transform": tr,
                              "dtype": "float32", "compress": "deflate", "nodata": None, "tiled": True}
        with rasterio.open(OUT / f"pop_{iso}_{name}.tif", "w", **prof) as dst:
            dst.write(pop, 1)
        print(f"{iso} {name:9s} {pop.shape} total pop {pop.sum()/1e6:8.2f} M")
