from pathlib import Path
import logging
import rasterio
import numpy as np
import pandas as pd

# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs" / "diagnostics"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger(__name__)

# ============================================================
# RASTER INVENTORY
# ============================================================

records = []

for raster_path in sorted(DATA_DIR.glob("*.tif")):

    logger.info("Inspecting %s", raster_path.name)

    with rasterio.open(raster_path) as src:

        logger.info("=" * 70)
        logger.info("FILE: %s", raster_path.name)
        logger.info("Dimensions: %s x %s", src.width, src.height)
        logger.info("Bands: %s", src.count)
        logger.info("CRS: %s", src.crs)
        logger.info("Resolution: %s", src.res)
        logger.info("Bounds: %s", src.bounds)
        logger.info("Transform: %s", src.transform)
        logger.info("Dtype: %s", src.dtypes)
        logger.info("Nodata: %s", src.nodata)

        for band_idx in range(1, src.count + 1):

            arr = src.read(band_idx, masked=True)
            values = arr.compressed()

            record = {
                "file": raster_path.name,
                "band": band_idx,
                "width": src.width,
                "height": src.height,
                "dtype": src.dtypes[band_idx - 1],
                "crs": str(src.crs),
                "resolution_x": src.res[0],
                "resolution_y": src.res[1],
                "nodata": src.nodata,
                "valid_pixels": values.size,
                "missing_pixels": arr.size - values.size,
                "min": np.min(values) if values.size else np.nan,
                "max": np.max(values) if values.size else np.nan,
                "mean": np.mean(values) if values.size else np.nan,
                "std": np.std(values) if values.size else np.nan,
                "median": np.median(values) if values.size else np.nan,
            }

            records.append(record)

            logger.info(
                "Band %d | min=%.5f | max=%.5f | mean=%.5f | std=%.5f",
                band_idx,
                record["min"],
                record["max"],
                record["mean"],
                record["std"]
            )

# ============================================================
# EXPORT
# ============================================================

df = pd.DataFrame(records)

output_path = OUTPUT_DIR / "raster_inventory.csv"
df.to_csv(output_path, index=False)

logger.info("Inventory saved to %s", output_path)
logger.info("Total raster bands inspected: %d", len(df))
