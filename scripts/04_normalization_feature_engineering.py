
#!/usr/bin/env python3

import os
import json
import logging
import warnings

import numpy as np
import rasterio
from rasterio.windows import Window
from scipy.ndimage import uniform_filter, sobel

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..")
)

DATA_DIR = os.path.join(PROJECT_ROOT, "data")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs", "features")

INPUT_RASTER = os.path.join(
    DATA_DIR, "gems-geodawn-numerical-features.tif"
)

OUTPUT_RASTER = os.path.join(
    OUTPUT_DIR, "gems_engineered_features.tif"
)

STATS_PATH = os.path.join(
    OUTPUT_DIR, "robust_scaling_statistics.json"
)

FEATURE_METADATA_PATH = os.path.join(
    OUTPUT_DIR, "engineered_feature_metadata.json"
)

BLOCK_SIZE = 256
HALO = 10

SAMPLE_SIZE = 150_000
RANDOM_STATE = 42

PIXEL_SIZE = 100.0

NEIGHBORHOOD_RADII = {
    "300m": 3,
    "500m": 5,
}

SELECTED_NEIGHBORHOOD_FEATURES = [
    3,   # tmi_hg
    4,   # geod_2ndinv
    6,   # tc
    7,   # geod_shearrate
    8,   # geod_dilaterate
    11,  # iso_grav_anom_vg
    12,  # det_elev
    13,  # iso_grav_anom
    15,  # depth_to_base_surf
    16,  # ieq_n100a15
    17,  # cond_surf
    18,  # iso_grav_anom_hg
    19,  # det_elev_slope
]

# One-based raster band numbers

BAND_NAMES = {
    1: "mag_anom",
    2: "rtp",
    3: "tmi_hg",
    4: "geod_2ndinv",
    5: "iso_grav_anom_slope",
    6: "tc",
    7: "geod_shearrate",
    8: "geod_dilaterate",
    9: "tmi_vg",
    10: "deq_n100a15",
    11: "iso_grav_anom_vg",
    12: "det_elev",
    13: "iso_grav_anom",
    14: "tmi",
    15: "depth_to_base_surf",
    16: "ieq_n100a15",
    17: "cond_surf",
    18: "iso_grav_anom_hg",
    19: "det_elev_slope",
}

# ============================================================
# LOGGING
# ============================================================

os.makedirs(OUTPUT_DIR, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)

# ============================================================
# VALIDITY
# ============================================================

def get_valid_mask(data, nodata):
    valid = np.isfinite(data)

    if nodata is not None:
        if np.isnan(nodata):
            valid &= ~np.isnan(data)
        else:
            valid &= data != nodata

    # Numerical raster uses an extreme sentinel
    valid &= data > -1e30

    return valid


# ============================================================
# ROBUST STATISTICS
# ============================================================

def estimate_robust_statistics(src):

    logger.info("Estimating robust scaling statistics")

    rng = np.random.default_rng(RANDOM_STATE)

    samples = [[] for _ in range(src.count)]

    # Bounded sampling per band using reservoir sampling.
    # Each band gets an independent reservoir.

    reservoirs = [
        np.empty(SAMPLE_SIZE, dtype=np.float32)
        for _ in range(src.count)
    ]

    counts = np.zeros(src.count, dtype=np.int64)

    for _, window in src.block_windows(1):

        data = src.read(window=window)

        for band_idx in range(src.count):

            band = data[band_idx]

            valid = get_valid_mask(
                band,
                src.nodata
            )

            values = band[valid]

            if values.size == 0:
                continue

            reservoir = reservoirs[band_idx]

            for value in values:

                n = counts[band_idx]

                if n < SAMPLE_SIZE:

                    reservoir[n] = value

                else:

                    j = rng.integers(0, n + 1)

                    if j < SAMPLE_SIZE:
                        reservoir[j] = value

                counts[band_idx] += 1

    statistics = {}

    for band_idx in range(src.count):

        n = counts[band_idx]

        if n == 0:
            raise ValueError(
                f"No valid observations for band {band_idx + 1}"
            )

        sample = reservoirs[band_idx][
            :min(n, SAMPLE_SIZE)
        ]

        q25, median, q75 = np.percentile(
            sample,
            [25, 50, 75]
        )

        iqr = q75 - q25

        if iqr == 0 or not np.isfinite(iqr):
            iqr = 1.0

        statistics[
            BAND_NAMES[band_idx + 1]
        ] = {
            "sample_size": int(sample.size),
            "median": float(median),
            "q25": float(q25),
            "q75": float(q75),
            "iqr": float(iqr),
            "min_sample": float(np.min(sample)),
            "max_sample": float(np.max(sample)),
        }

        logger.info(
            "%s | median=%.6f | IQR=%.6f",
            BAND_NAMES[band_idx + 1],
            median,
            iqr
        )

    return statistics


# ============================================================
# NORMALIZATION
# ============================================================

def robust_normalize(data, valid, median, iqr):

    output = np.full(
        data.shape,
        np.nan,
        dtype=np.float32
    )

    output[valid] = (
        data[valid] - median
    ) / iqr

    return output


# ============================================================
# MASK-AWARE NEIGHBORHOOD STATISTICS
# ============================================================

def masked_neighborhood_statistics(
    data,
    valid,
    size
):

    values = np.where(
        valid,
        data,
        0.0
    ).astype(np.float32)

    mask = valid.astype(np.float32)

    # Normalized convolution:
    # compute sums only over valid pixels.

    local_sum = uniform_filter(
        values,
        size=size,
        mode="constant",
        cval=0.0
    )

    local_count = uniform_filter(
        mask,
        size=size,
        mode="constant",
        cval=0.0
    )

    local_sq_sum = uniform_filter(
        values * values,
        size=size,
        mode="constant",
        cval=0.0
    )

    # Since uniform_filter computes averages,
    # the ratio of averages is the masked mean.

    local_mean = np.divide(
        local_sum,
        local_count,
        out=np.zeros_like(local_sum),
        where=local_count > 0
    )

    local_second_moment = np.divide(
        local_sq_sum,
        local_count,
        out=np.zeros_like(local_sq_sum),
        where=local_count > 0
    )

    local_var = np.maximum(
        local_second_moment - local_mean**2,
        0.0
    )

    local_std = np.sqrt(local_var)

    local_mean[local_count <= 0] = np.nan
    local_std[local_count <= 0] = np.nan

    return local_mean, local_std


# ============================================================
# GRADIENT FEATURES
# ============================================================

def calculate_gradient(data, valid):

    data_filled = np.where(
        valid,
        data,
        0.0
    ).astype(np.float32)

    gx = sobel(
        data_filled,
        axis=1,
        mode="nearest"
    ) / (8.0 * PIXEL_SIZE)

    gy = sobel(
        data_filled,
        axis=0,
        mode="nearest"
    ) / (8.0 * PIXEL_SIZE)

    magnitude = np.sqrt(
        gx**2 + gy**2
    )

    magnitude[~valid] = np.nan
    gx[~valid] = np.nan
    gy[~valid] = np.nan

    return gx, gy, magnitude


# ============================================================
# FEATURE DEFINITIONS
# ============================================================

def build_feature_names():

    names = []

    # Original normalized bands

    for band_idx in range(1, 20):

        names.append(
            f"{BAND_NAMES[band_idx]}_robust"
        )

    # Gradient features

    gradient_bands = [
        1, 2, 3, 4, 12, 13, 14, 15, 18, 19
    ]

    for band_idx in gradient_bands:

        name = BAND_NAMES[band_idx]

        names.extend([
            f"{name}_gradient_x",
            f"{name}_gradient_y",
            f"{name}_gradient_magnitude",
        ])

    # Neighborhood statistics

    for band_idx in SELECTED_NEIGHBORHOOD_FEATURES:

        name = BAND_NAMES[band_idx]

        for radius_name in NEIGHBORHOOD_RADII:

            names.extend([
                f"{name}_local_mean_{radius_name}",
                f"{name}_local_std_{radius_name}",
            ])

    # Physically motivated interactions

    names.extend([
        "mag_gradient_ratio",
        "gravity_gradient_ratio",
        "strain_shear_dilation_interaction",
        "seismic_distance_intensity_interaction",
        "magnetic_vertical_horizontal_interaction",
    ])

    return names


# ============================================================
# BLOCKWISE FEATURE ENGINEERING
# ============================================================

def process_block(
    src,
    window,
    statistics
):

    row_off = int(window.row_off)
    col_off = int(window.col_off)

    height = int(window.height)
    width = int(window.width)

    # Expanded window with halo

    expanded_row = max(
        0,
        row_off - HALO
    )

    expanded_col = max(
        0,
        col_off - HALO
    )

    expanded_bottom = min(
        src.height,
        row_off + height + HALO
    )

    expanded_right = min(
        src.width,
        col_off + width + HALO
    )

    expanded_window = Window(
        expanded_col,
        expanded_row,
        expanded_right - expanded_col,
        expanded_bottom - expanded_row
    )

    data = src.read(
        window=expanded_window
    ).astype(np.float32)

    valid = np.isfinite(data)

    # Per-band validity

    for band_idx in range(src.count):

        valid[band_idx] = get_valid_mask(
            data[band_idx],
            src.nodata
        )

    normalized = np.full_like(
        data,
        np.nan,
        dtype=np.float32
    )

    for band_idx in range(src.count):

        name = BAND_NAMES[band_idx + 1]

        stat = statistics[name]

        normalized[band_idx] = robust_normalize(
            data[band_idx],
            valid[band_idx],
            stat["median"],
            stat["iqr"]
        )

    # Cut expanded arrays back to the original block.

    local_row_start = row_off - expanded_row
    local_col_start = col_off - expanded_col

    local_row_end = local_row_start + height
    local_col_end = local_col_start + width

    slices = (
        slice(local_row_start, local_row_end),
        slice(local_col_start, local_col_end)
    )

    output_features = []

    # 19 robust-normalized bands

    for band_idx in range(src.count):

        output_features.append(
            normalized[band_idx][slices]
        )

    # Gradients

    gradient_bands = [
        1, 2, 3, 4, 12, 13, 14, 15, 18, 19
    ]

    gradient_cache = {}

    for band_idx in gradient_bands:

        data_band = normalized[
            band_idx - 1
        ]

        valid_band = valid[
            band_idx - 1
        ]

        gx, gy, magnitude = calculate_gradient(
            data_band,
            valid_band
        )

        gradient_cache[band_idx] = (
            gx, gy, magnitude
        )

        output_features.extend([
            gx[slices],
            gy[slices],
            magnitude[slices]
        ])

    # Local neighborhood statistics

    for band_idx in SELECTED_NEIGHBORHOOD_FEATURES:

        data_band = normalized[
            band_idx - 1
        ]

        valid_band = valid[
            band_idx - 1
        ]

        for radius_name, radius in NEIGHBORHOOD_RADII.items():

            size = 2 * radius + 1

            local_mean, local_std = (
                masked_neighborhood_statistics(
                    data_band,
                    valid_band,
                    size=size
                )
            )

            output_features.extend([
                local_mean[slices],
                local_std[slices]
            ])

    # Interactions

    mag_gradient = gradient_cache[3][2]
    gravity_gradient = gradient_cache[18][2]

    strain_shear = normalized[6]
    strain_dilation = normalized[7]

    earthquake_distance = normalized[9]
    earthquake_intensity = normalized[15]

    magnetic_vg = normalized[8]
    magnetic_hg = normalized[2]

    # Gradient ratios

    mag_gradient_ratio = (
        mag_gradient /
        (np.abs(magnetic_hg) + 1e-3)
    )

    gravity_gradient_ratio = (
        gravity_gradient /
        (np.abs(normalized[12]) + 1e-3)
    )

    # Interaction terms

    strain_interaction = (
        strain_shear * strain_dilation
    )

    seismic_interaction = (
        earthquake_distance * earthquake_intensity
    )

    magnetic_interaction = (
        magnetic_vg * magnetic_hg
    )

    interactions = [
        mag_gradient_ratio,
        gravity_gradient_ratio,
        strain_interaction,
        seismic_interaction,
        magnetic_interaction
    ]

    for interaction in interactions:

        output_features.append(
            interaction[slices]
        )

    output_features = np.stack(
        output_features,
        axis=0
    ).astype(np.float32)

    return output_features


# ============================================================
# MAIN
# ============================================================

def main():

    logger.info("=" * 80)
    logger.info("GEMS NORMALIZATION & SPATIAL FEATURE ENGINEERING")
    logger.info("=" * 80)

    with rasterio.open(INPUT_RASTER) as src:

        logger.info(
            "Raster: %s x %s",
            src.width,
            src.height
        )

        logger.info(
            "Bands: %s",
            src.count
        )

        statistics = estimate_robust_statistics(
            src
        )

        with open(STATS_PATH, "w") as f:

            json.dump(
                statistics,
                f,
                indent=2
            )

        feature_names = build_feature_names()

        logger.info(
            "Total engineered features: %d",
            len(feature_names)
        )

        profile = src.profile.copy()

        profile.update({
            "driver": "GTiff",
            "count": len(feature_names),
            "dtype": "float32",
            "nodata": -9999.0,
            "compress": "LZW",
            "predictor": 3,
            "tiled": True,
            "blockxsize": 256,
            "blockysize": 256,
            "BIGTIFF": "IF_SAFER",
        })

        with rasterio.open(
            OUTPUT_RASTER,
            "w",
            **profile
        ) as dst:

            for block_idx, (_, window) in enumerate(
                src.block_windows(1),
                start=1
            ):

                logger.info(
                    "Processing block %d",
                    block_idx
                )

                features = process_block(
                    src,
                    window,
                    statistics
                )

                features = np.nan_to_num(
                    features,
                    nan=-9999.0,
                    posinf=-9999.0,
                    neginf=-9999.0
                )

                dst.write(
                    features,
                    window=window
                )

                for band_idx, name in enumerate(
                    feature_names,
                    start=1
                ):

                    dst.set_band_description(
                        band_idx,
                        name
                    )

            dst.update_tags(
                project="GEMS",
                processing="Robust normalization and spatial feature engineering",
                resolution_m="100",
                original_features="19",
            )

    with open(
        FEATURE_METADATA_PATH,
        "w"
    ) as f:

        json.dump(
            {
                "feature_names": feature_names,
                "count": len(feature_names),
                "neighborhood_radii": NEIGHBORHOOD_RADII,
                "selected_neighborhood_features": [
                    BAND_NAMES[i]
                    for i in SELECTED_NEIGHBORHOOD_FEATURES
                ],
                "gradient_features": [
                    BAND_NAMES[i]
                    for i in [
                        1, 2, 3, 4, 12, 13,
                        14, 15, 18, 19
                    ]
                ],
            },
            f,
            indent=2
        )

    logger.info("=" * 80)
    logger.info("FEATURE ENGINEERING COMPLETE")
    logger.info("Output: %s", OUTPUT_RASTER)
    logger.info("Stats: %s", STATS_PATH)
    logger.info("Metadata: %s", FEATURE_METADATA_PATH)
    logger.info("=" * 80)


if __name__ == "__main__":
    main()
