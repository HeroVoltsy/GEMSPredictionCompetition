
from pathlib import Path
import logging
import json

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import rasterio

# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
DB_DIR = ROOT / "database"
OUTPUT_DIR = ROOT / "outputs" / "features"

FEATURE_RASTER = DATA_DIR / "gems-geodawn-numerical-features.tif"
LABEL_RASTER = DATA_DIR / "existing_faults.tif"

DB_PATH = DB_DIR / "gems.duckdb"
PARQUET_PATH = OUTPUT_DIR / "pixel_features.parquet"

DB_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

N_FEATURES = 19

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger(__name__)

# ============================================================
# PARQUET SCHEMA
# ============================================================

fields = [
    pa.field("pixel_id", pa.int64()),
    pa.field("row", pa.int32()),
    pa.field("col", pa.int32()),
    pa.field("x", pa.float64()),
    pa.field("y", pa.float64()),
]

fields.extend([
    pa.field(f"feature_{i:02d}", pa.float32())
    for i in range(1, N_FEATURES + 1)
])

fields.extend([
    pa.field("existing_fault", pa.int8()),
    pa.field("label_known", pa.bool_()),
])

schema = pa.schema(fields)

# ============================================================
# RASTER EXTRACTION
# ============================================================

writer = None

total_pixels = 0
valid_feature_pixels = 0
known_positive = 0
known_negative = 0
unknown_labels = 0

with rasterio.open(FEATURE_RASTER) as feat, \
     rasterio.open(LABEL_RASTER) as labels:

    assert feat.width == labels.width
    assert feat.height == labels.height
    assert feat.crs == labels.crs
    assert feat.transform == labels.transform

    width = feat.width
    height = feat.height
    transform = feat.transform

    logger.info("Raster dimensions: %d x %d", width, height)
    logger.info("Feature bands: %d", feat.count)
    logger.info("CRS: %s", feat.crs)

    assert feat.count == N_FEATURES

    writer = pq.ParquetWriter(
        PARQUET_PATH,
        schema,
        compression="zstd",
        compression_level=3,
    )

    try:

        for block_idx, (_, window) in enumerate(
            feat.block_windows(1), start=1
        ):

            X = feat.read(window=window)

            masks = feat.read_masks(window=window) > 0
            finite = np.isfinite(X)

            valid = (masks & finite).all(axis=0)

            raw_labels = labels.read(
                1,
                window=window
            )

            # ------------------------------------------------
            # LABEL VALIDATION
            # ------------------------------------------------

            unexpected = ~np.isin(raw_labels, [-1, 0, 1])

            if unexpected.any():
                raise ValueError(
                    f"Unexpected labels: "
                    f"{np.unique(raw_labels[unexpected])}"
                )

            # ------------------------------------------------
            # KEEP COMPLETE FEATURE VECTORS
            # ------------------------------------------------

            local_rows, local_cols = np.where(valid)

            n_valid = len(local_rows)

            if n_valid == 0:
                total_pixels += valid.size
                continue

            global_rows = (
                local_rows + int(window.row_off)
            ).astype(np.int32)

            global_cols = (
                local_cols + int(window.col_off)
            ).astype(np.int32)

            pixel_ids = (
                global_rows.astype(np.int64) * width
                + global_cols.astype(np.int64)
            )

            # Pixel-center coordinates using full affine transform
            pixel_rows = global_rows.astype(np.float64) + 0.5
            pixel_cols = global_cols.astype(np.float64) + 0.5

            xs = (
                transform.c
                + pixel_cols * transform.a
                + pixel_rows * transform.b
            )

            ys = (
                transform.f
                + pixel_cols * transform.d
                + pixel_rows * transform.e
            )

            # ------------------------------------------------
            # LABEL HANDLING
            # ------------------------------------------------

            y = raw_labels[local_rows, local_cols]

            label_known = y != -1

            y_nullable = pa.array(
                y.astype(np.int8),
                mask=~label_known,
                type=pa.int8()
            )

            known_positive += int((y == 1).sum())
            known_negative += int((y == 0).sum())
            unknown_labels += int((y == -1).sum())

            # ------------------------------------------------
            # ARROW DATA
            # ------------------------------------------------

            arrays = [
                pa.array(pixel_ids, type=pa.int64()),
                pa.array(global_rows, type=pa.int32()),
                pa.array(global_cols, type=pa.int32()),
                pa.array(xs, type=pa.float64()),
                pa.array(ys, type=pa.float64()),
            ]

            for band_idx in range(N_FEATURES):
                values = X[
                    band_idx,
                    local_rows,
                    local_cols
                ].astype(np.float32)

                arrays.append(
                    pa.array(values, type=pa.float32())
                )

            arrays.extend([
                y_nullable,
                pa.array(label_known, type=pa.bool_())
            ])

            table = pa.Table.from_arrays(
                arrays,
                schema=schema
            )

            writer.write_table(table)

            total_pixels += valid.size
            valid_feature_pixels += n_valid

            if block_idx % 100 == 0:
                logger.info(
                    "Blocks: %d | valid feature pixels: %d",
                    block_idx,
                    valid_feature_pixels
                )

    finally:
        writer.close()

# ============================================================
# DUCKDB DATABASE
# ============================================================

logger.info("Connecting to DuckDB...")

con = duckdb.connect(str(DB_PATH))

parquet_sql_path = str(
    PARQUET_PATH.resolve()
).replace("\\", "/").replace("'", "''")

con.execute(f"""
    CREATE OR REPLACE VIEW pixel_features AS
    SELECT *
    FROM read_parquet('{parquet_sql_path}')
""")

# ============================================================
# METADATA TABLES
# ============================================================

con.execute("""
    CREATE OR REPLACE TABLE raster_metadata (
        raster_name VARCHAR,
        width INTEGER,
        height INTEGER,
        band_count INTEGER,
        crs VARCHAR,
        resolution_x DOUBLE,
        resolution_y DOUBLE
    )
""")

with rasterio.open(FEATURE_RASTER) as src:
    con.execute(
        """
        INSERT INTO raster_metadata
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        [
            FEATURE_RASTER.name,
            src.width,
            src.height,
            src.count,
            str(src.crs),
            src.res[0],
            src.res[1],
        ]
    )

# ============================================================
# DATABASE DIAGNOSTICS
# ============================================================

summary = con.execute("""
    SELECT
        COUNT(*) AS total_rows,
        COUNT(DISTINCT pixel_id) AS unique_pixels,
        COUNT(existing_fault) AS labelled_pixels,
        SUM(CASE WHEN existing_fault = 1 THEN 1 ELSE 0 END)
            AS positive_pixels,
        SUM(CASE WHEN existing_fault = 0 THEN 1 ELSE 0 END)
            AS negative_pixels,
        SUM(CASE WHEN existing_fault IS NULL THEN 1 ELSE 0 END)
            AS unknown_labels,
        MIN(x) AS min_x,
        MAX(x) AS max_x,
        MIN(y) AS min_y,
        MAX(y) AS max_y
    FROM pixel_features
""").df()

logger.info("DUCKDB SUMMARY")
logger.info("\n%s", summary.to_string(index=False))

# Verify uniqueness and null-label semantics
assert summary["total_rows"].iloc[0] == summary["unique_pixels"].iloc[0]

assert (
    summary["positive_pixels"].iloc[0]
    + summary["negative_pixels"].iloc[0]
    + summary["unknown_labels"].iloc[0]
    == summary["total_rows"].iloc[0]
)

# ============================================================
# FEATURE TABLE SUMMARY
# ============================================================

feature_summary = con.execute("""
    SELECT
        COUNT(*) AS n,
        AVG(feature_01) AS feature_01_mean,
        STDDEV_POP(feature_01) AS feature_01_std,
        MIN(feature_01) AS feature_01_min,
        MAX(feature_01) AS feature_01_max
    FROM pixel_features
""").df()

feature_summary.to_csv(
    OUTPUT_DIR / "duckdb_feature_summary.csv",
    index=False
)

summary.to_csv(
    OUTPUT_DIR / "duckdb_dataset_summary.csv",
    index=False
)

# ============================================================
# DATABASE CHECKPOINT
# ============================================================

con.execute("CHECKPOINT")
con.close()

logger.info("=" * 70)
logger.info("DATA INGESTION COMPLETE")
logger.info("Parquet: %s", PARQUET_PATH)
logger.info("Database: %s", DB_PATH)
logger.info("Valid feature pixels: %d", valid_feature_pixels)
logger.info("Known positives: %d", known_positive)
logger.info("Known negatives: %d", known_negative)
logger.info("Unknown labels: %d", unknown_labels)
logger.info("=" * 70)
