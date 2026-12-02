
from pathlib import Path
import logging

import numpy as np
import pandas as pd
import rasterio

# ============================================================
# CONFIG
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "outputs" / "diagnostics"

OUT.mkdir(parents=True, exist_ok=True)

FEATURES = DATA / "gems-geodawn-numerical-features.tif"
LABELS = DATA / "existing_faults.tif"
SUBMISSION = DATA / "example_submission.tif"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger(__name__)

# ============================================================
# INITIALIZE COUNTERS
# ============================================================

band_valid = None
band_invalid = None

label_counts = {}
submission_counts = {}

total_pixels = 0
all_features_valid = 0
any_feature_valid = 0
all_three_valid = 0
feature_complete_labelled = 0
feature_complete_unlabelled = 0

# ============================================================
# BLOCKWISE AUDIT
# ============================================================

with rasterio.open(FEATURES) as feat, \
     rasterio.open(LABELS) as labels, \
     rasterio.open(SUBMISSION) as submission:

    assert feat.width == labels.width == submission.width
    assert feat.height == labels.height == submission.height
    assert feat.crs == labels.crs == submission.crs
    assert feat.transform == labels.transform == submission.transform

    band_valid = np.zeros(feat.count, dtype=np.int64)
    band_invalid = np.zeros(feat.count, dtype=np.int64)

    for _, window in feat.block_windows(1):

        X = feat.read(window=window)

        masks = feat.read_masks(window=window) > 0

        finite = np.isfinite(X)

        valid = masks & finite

        valid_per_pixel = valid.all(axis=0)
        any_valid_per_pixel = valid.any(axis=0)

        y = labels.read(1, window=window)
        y_mask = labels.read_masks(1, window=window) > 0

        sub = submission.read(1, window=window)
        sub_mask = submission.read_masks(1, window=window) > 0

        h, w = y.shape
        n = h * w

        total_pixels += n

        band_valid += valid.sum(axis=(1, 2))
        band_invalid += (~valid).sum(axis=(1, 2))

        all_features_valid += valid_per_pixel.sum()
        any_feature_valid += any_valid_per_pixel.sum()

        # Explicit label states
        valid_labels = y_mask & np.isin(y, [0, 1])

        labelled = valid_labels
        unlabelled = y_mask & (y == -1)

        feature_complete_labelled += (
            valid_per_pixel & labelled
        ).sum()

        feature_complete_unlabelled += (
            valid_per_pixel & unlabelled
        ).sum()

        all_three_valid += (
            valid_per_pixel & sub_mask & y_mask
        ).sum()

        for value, count in zip(*np.unique(y, return_counts=True)):
            label_counts[int(value)] = (
                label_counts.get(int(value), 0) + int(count)
            )

        for value, count in zip(*np.unique(sub, return_counts=True)):
            if np.isfinite(value):
                submission_counts[float(value)] = (
                    submission_counts.get(float(value), 0)
                    + int(count)
                )

# ============================================================
# SUMMARY
# ============================================================

logger.info("=" * 70)
logger.info("RASTER QUALITY AUDIT")
logger.info("=" * 70)

logger.info("Total pixels: %d", total_pixels)
logger.info("All-feature-valid: %d", all_features_valid)
logger.info("Any-feature-valid: %d", any_feature_valid)

logger.info(
    "Feature completeness: %.4f%%",
    100 * all_features_valid / total_pixels
)

logger.info("Feature-complete labelled: %d",
            feature_complete_labelled)

logger.info("Feature-complete unlabeled: %d",
            feature_complete_unlabelled)

logger.info("All-three-valid: %d", all_three_valid)

logger.info("LABEL DISTRIBUTION")

for value, count in sorted(label_counts.items()):
    logger.info(
        "Label %s: %d (%.4f%%)",
        value,
        count,
        100 * count / total_pixels
    )

# ============================================================
# EXPORT BAND AUDIT
# ============================================================

band_df = pd.DataFrame({
    "band": np.arange(1, len(band_valid) + 1),
    "valid_pixels": band_valid,
    "invalid_pixels": band_invalid,
    "valid_fraction": band_valid / total_pixels,
})

band_df.to_csv(
    OUT / "band_validity.csv",
    index=False
)

label_df = pd.DataFrame([
    {
        "label": label,
        "count": count,
        "fraction": count / total_pixels
    }
    for label, count in sorted(label_counts.items())
])

label_df.to_csv(
    OUT / "label_distribution.csv",
    index=False
)

submission_df = pd.DataFrame([
    {
        "value": value,
        "count": count,
        "fraction": count / total_pixels
    }
    for value, count in sorted(submission_counts.items())
])

submission_df.to_csv(
    OUT / "submission_distribution.csv",
    index=False
)

logger.info("Audit outputs saved to %s", OUT)
