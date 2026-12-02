
#!/usr/bin/env python3
"""
GEMS Prize Challenge
03 - Exploratory Data Analysis + OLS Diagnostics

Designed for low-memory environments.

Dataset:
    database/gems.duckdb
    outputs/features/pixel_features.parquet

Analyses:
    1. Dataset integrity
    2. Approximate full-dataset feature statistics
    3. Feature distribution diagnostics
    4. Pearson and Spearman correlations
    5. Fault-conditioned comparisons
    6. OLS Linear Probability Model
    7. HC3 robust inference
    8. VIF and condition number
    9. Residual diagnostics
   10. Spatial residual autocorrelation
   11. Diagnostic plots

Memory strategy:
    - DuckDB performs sequential, bounded aggregations.
    - Approximate quantiles replace expensive exact quantiles.
    - OLS uses a stratified sample.
    - Correlation and plots use the same sample.
    - Spatial diagnostics use a spatially distributed sample.

Author: GEMS Project
"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import statsmodels.api as sm

from scipy.stats import skew, kurtosis, jarque_bera
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix

from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.diagnostic import (
    het_breuschpagan,
    linear_reset,
)

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATABASE_PATH = PROJECT_ROOT / "database" / "gems.duckdb"
PARQUET_PATH = PROJECT_ROOT / "outputs" / "features" / "pixel_features.parquet"

OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "diagnostics"

TABLE_NAME = "pixel_features"

FEATURES = [
    f"feature_{i:02d}"
    for i in range(1, 20)
]

TARGET = "existing_fault"

COORDINATES = ["x", "y"]

RANDOM_STATE = 42

# Maximum number of observations for modeling.
OLS_SAMPLE_SIZE = 100_000

# Spatial diagnostic sample.
SPATIAL_SAMPLE_SIZE = 8_000

# Nearest neighbors.
SPATIAL_K = 8

# Permutations for exploratory Moran's I.
MORAN_PERMUTATIONS = 199

HISTOGRAM_BINS = 80

# DuckDB resource limits.
DUCKDB_THREADS = 2
DUCKDB_MEMORY_LIMIT = "2GB"


# ============================================================
# DIRECTORIES
# ============================================================

for folder in [
    "tables",
    "plots",
    "ols",
    "spatial",
]:
    (OUTPUT_ROOT / folder).mkdir(
        parents=True,
        exist_ok=True,
    )


# ============================================================
# LOGGING
# ============================================================

LOG_PATH = OUTPUT_ROOT / "03_eda.log"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(LOG_PATH),
        logging.StreamHandler(),
    ],
    force=True,
)

logger = logging.getLogger("GEMS_EDA")


# ============================================================
# DATABASE CONNECTION
# ============================================================

def connect_database():

    if not DATABASE_PATH.exists():
        raise FileNotFoundError(
            f"DuckDB database not found: {DATABASE_PATH}"
        )

    if not PARQUET_PATH.exists():
        raise FileNotFoundError(
            f"Parquet file not found: {PARQUET_PATH}"
        )

    con = duckdb.connect(str(DATABASE_PATH))

    con.execute(
        f"SET threads = {DUCKDB_THREADS}"
    )

    con.execute(
        f"SET memory_limit = '{DUCKDB_MEMORY_LIMIT}'"
    )

    con.execute(
        "SET preserve_insertion_order = false"
    )

    logger.info("Connected to DuckDB")
    logger.info("Threads: %s", DUCKDB_THREADS)
    logger.info("Memory limit: %s", DUCKDB_MEMORY_LIMIT)

    return con


# ============================================================
# DATASET INFORMATION
# ============================================================

def get_dataset_information(con):

    logger.info("=" * 80)
    logger.info("DATASET INFORMATION")
    logger.info("=" * 80)

    query = f"""
        SELECT
            COUNT(*) AS total_rows,
            COUNT(DISTINCT pixel_id) AS unique_pixels,
            COUNT({TARGET}) AS labelled_pixels,

            SUM(
                CASE WHEN {TARGET} = 1
                THEN 1 ELSE 0 END
            ) AS positive_pixels,

            SUM(
                CASE WHEN {TARGET} = 0
                THEN 1 ELSE 0 END
            ) AS negative_pixels,

            SUM(
                CASE WHEN {TARGET} IS NULL
                THEN 1 ELSE 0 END
            ) AS unknown_labels,

            MIN(x) AS min_x,
            MAX(x) AS max_x,
            MIN(y) AS min_y,
            MAX(y) AS max_y

        FROM {TABLE_NAME}
    """

    result = con.execute(query).df()

    result.to_csv(
        OUTPUT_ROOT / "tables" / "dataset_summary.csv",
        index=False,
    )

    logger.info("\n%s", result.to_string(index=False))

    return result


# ============================================================
# APPROXIMATE FULL-DATASET FEATURE STATISTICS
# ============================================================

def feature_summary_statistics(con):

    logger.info("=" * 80)
    logger.info("APPROXIMATE FULL-DATASET FEATURE STATISTICS")
    logger.info("=" * 80)

    records = []

    for feature in FEATURES:

        logger.info("Processing %s", feature)

        query = f"""
            SELECT
                COUNT({feature}),
                AVG({feature}),
                STDDEV_SAMP({feature}),
                MIN({feature}),
                MAX({feature}),

                APPROX_QUANTILE(
                    {feature},
                    [
                        0.001,
                        0.01,
                        0.05,
                        0.25,
                        0.50,
                        0.75,
                        0.95,
                        0.99,
                        0.999
                    ]
                )

            FROM {TABLE_NAME}
        """

        row = con.execute(query).fetchone()

        quantiles = row[5]

        q001, q01, q05, q25, median, q75, q95, q99, q999 = (
            quantiles
        )

        records.append({
            "feature": feature,
            "n": row[0],
            "mean": row[1],
            "std": row[2],
            "min": row[3],
            "max": row[4],
            "q001": q001,
            "q01": q01,
            "q05": q05,
            "q25": q25,
            "median": median,
            "q75": q75,
            "q95": q95,
            "q99": q99,
            "q999": q999,
            "iqr": q75 - q25,
        })

    summary = pd.DataFrame(records)

    summary["lower_outlier_threshold"] = (
        summary["q25"] - 1.5 * summary["iqr"]
    )

    summary["upper_outlier_threshold"] = (
        summary["q75"] + 1.5 * summary["iqr"]
    )

    summary.to_csv(
        OUTPUT_ROOT / "tables" / "feature_summary.csv",
        index=False,
    )

    logger.info("\n%s", summary.to_string(index=False))

    return summary


# ============================================================
# STRATIFIED MODELING SAMPLE
# ============================================================

def extract_modeling_sample(con):

    logger.info("=" * 80)
    logger.info("EXTRACTING STRATIFIED MODELING SAMPLE")
    logger.info("=" * 80)

    # Allocate sample sizes proportional to the population,
    # but enforce sufficient positive observations.
    counts = con.execute(
        f"""
        SELECT
            {TARGET},
            COUNT(*) AS n
        FROM {TABLE_NAME}
        WHERE {TARGET} IS NOT NULL
        GROUP BY {TARGET}
        ORDER BY {TARGET}
        """
    ).df()

    logger.info(
        "Population class distribution:\n%s",
        counts.to_string(index=False),
    )

    class_counts = {
        int(row[TARGET]): int(row["n"])
        for _, row in counts.iterrows()
    }

    n_positive = class_counts.get(1, 0)
    n_negative = class_counts.get(0, 0)

    if n_positive == 0 or n_negative == 0:
        raise RuntimeError("Both target classes must be present.")

    # Oversample the rare class for stable EDA comparisons.
    positive_sample_n = min(
        n_positive,
        max(
            10_000,
            int(OLS_SAMPLE_SIZE * 0.25),
        ),
    )

    negative_sample_n = min(
        n_negative,
        OLS_SAMPLE_SIZE - positive_sample_n,
    )

    logger.info(
        "Positive sample: %s",
        positive_sample_n,
    )

    logger.info(
        "Negative sample: %s",
        negative_sample_n,
    )

    query = f"""
        (
            SELECT
                pixel_id,
                x,
                y,
                {TARGET},
                {", ".join(FEATURES)}
            FROM {TABLE_NAME}
            WHERE {TARGET} = 1
            USING SAMPLE reservoir({positive_sample_n} ROWS)
            REPEATABLE({RANDOM_STATE})
        )

        UNION ALL

        (
            SELECT
                pixel_id,
                x,
                y,
                {TARGET},
                {", ".join(FEATURES)}
            FROM {TABLE_NAME}
            WHERE {TARGET} = 0
            USING SAMPLE reservoir({negative_sample_n} ROWS)
            REPEATABLE({RANDOM_STATE + 1})
        )
    """

    sample = con.execute(query).df()

    sample = sample.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    sample = sample.dropna(
        subset=[
            TARGET,
            *FEATURES,
            *COORDINATES,
        ]
    )

    sample[TARGET] = sample[TARGET].astype(int)

    logger.info(
        "Final sample shape: %s",
        sample.shape,
    )

    logger.info(
        "Sample target distribution:\n%s",
        sample[TARGET].value_counts().to_string(),
    )

    logger.info(
        "Sample fault prevalence: %.5f",
        sample[TARGET].mean(),
    )

    sample.to_parquet(
        OUTPUT_ROOT / "tables" / "modeling_sample.parquet",
        index=False,
    )

    return sample


# ============================================================
# FEATURE DISTRIBUTIONS
# ============================================================

def plot_feature_distributions(sample):

    logger.info("=" * 80)
    logger.info("FEATURE DISTRIBUTIONS")
    logger.info("=" * 80)

    for feature in FEATURES:

        logger.info("Plotting %s", feature)

        values = sample[feature].to_numpy()

        fig, ax = plt.subplots(figsize=(9, 5))

        ax.hist(
            values,
            bins=HISTOGRAM_BINS,
            density=True,
            alpha=0.75,
        )

        ax.set_title(f"Distribution of {feature}")
        ax.set_xlabel(feature)
        ax.set_ylabel("Density")

        fig.tight_layout()

        fig.savefig(
            OUTPUT_ROOT / "plots" / f"{feature}_distribution.png",
            dpi=140,
        )

        plt.close(fig)


def feature_distribution_diagnostics(sample):

    logger.info("=" * 80)
    logger.info("DISTRIBUTION DIAGNOSTICS")
    logger.info("=" * 80)

    records = []

    for feature in FEATURES:

        values = sample[feature].to_numpy()

        records.append({
            "feature": feature,
            "mean": np.mean(values),
            "std": np.std(values),
            "skewness": skew(values),
            "excess_kurtosis": kurtosis(values),
            "zero_fraction": np.mean(values == 0),
            "negative_fraction": np.mean(values < 0),
            "positive_fraction": np.mean(values > 0),
        })

    result = pd.DataFrame(records)

    result.to_csv(
        OUTPUT_ROOT / "tables" / "distribution_diagnostics.csv",
        index=False,
    )

    logger.info("\n%s", result.to_string(index=False))

    return result


# ============================================================
# CORRELATION ANALYSIS
# ============================================================

def correlation_analysis(sample):

    logger.info("=" * 80)
    logger.info("CORRELATION ANALYSIS")
    logger.info("=" * 80)

    X = sample[FEATURES]

    pearson = X.corr(method="pearson")
    spearman = X.corr(method="spearman")

    pearson.to_csv(
        OUTPUT_ROOT / "tables" / "pearson_correlation.csv"
    )

    spearman.to_csv(
        OUTPUT_ROOT / "tables" / "spearman_correlation.csv"
    )

    for name, matrix in [
        ("pearson", pearson),
        ("spearman", spearman),
    ]:

        fig, ax = plt.subplots(figsize=(12, 10))

        image = ax.imshow(
            matrix,
            aspect="auto",
            interpolation="nearest",
            vmin=-1,
            vmax=1,
            cmap="coolwarm",
        )

        ax.set_xticks(range(len(FEATURES)))
        ax.set_yticks(range(len(FEATURES)))

        ax.set_xticklabels(
            FEATURES,
            rotation=90,
        )

        ax.set_yticklabels(FEATURES)

        ax.set_title(f"{name.title()} Feature Correlation")

        fig.colorbar(
            image,
            ax=ax,
            label="Correlation",
        )

        fig.tight_layout()

        fig.savefig(
            OUTPUT_ROOT / "plots" / f"{name}_correlation.png",
            dpi=160,
        )

        plt.close(fig)

    records = []

    for i in range(len(FEATURES)):

        for j in range(i + 1, len(FEATURES)):

            a = FEATURES[i]
            b = FEATURES[j]

            records.append({
                "feature_1": a,
                "feature_2": b,
                "pearson": pearson.loc[a, b],
                "spearman": spearman.loc[a, b],
            })

    pairs = pd.DataFrame(records)

    pairs["abs_pearson"] = pairs["pearson"].abs()
    pairs["abs_spearman"] = pairs["spearman"].abs()

    pairs = pairs.sort_values(
        "abs_spearman",
        ascending=False,
    )

    pairs.to_csv(
        OUTPUT_ROOT / "tables" / "correlation_pairs.csv",
        index=False,
    )

    logger.info(
        "Top correlated feature pairs:\n%s",
        pairs.head(20).to_string(index=False),
    )

    return pearson, spearman, pairs


# ============================================================
# FAULT-CONDITIONED ANALYSIS
# ============================================================

def fault_conditioned_analysis(sample):

    logger.info("=" * 80)
    logger.info("FAULT-CONDITIONED FEATURE ANALYSIS")
    logger.info("=" * 80)

    records = []

    for feature in FEATURES:

        positive = sample.loc[
            sample[TARGET] == 1,
            feature,
        ]

        negative = sample.loc[
            sample[TARGET] == 0,
            feature,
        ]

        pos_mean = positive.mean()
        neg_mean = negative.mean()

        pooled_std = np.sqrt(
            (
                positive.var(ddof=1)
                + negative.var(ddof=1)
            ) / 2
        )

        effect = (
            (pos_mean - neg_mean) / pooled_std
            if pooled_std > 0
            else np.nan
        )

        records.append({
            "feature": feature,
            "positive_n": len(positive),
            "negative_n": len(negative),
            "positive_mean": pos_mean,
            "negative_mean": neg_mean,
            "positive_median": positive.median(),
            "negative_median": negative.median(),
            "mean_difference": pos_mean - neg_mean,
            "standardized_difference": effect,
            "positive_std": positive.std(),
            "negative_std": negative.std(),
        })

    result = pd.DataFrame(records)

    result["abs_standardized_difference"] = (
        result["standardized_difference"].abs()
    )

    result = result.sort_values(
        "abs_standardized_difference",
        ascending=False,
    )

    result.to_csv(
        OUTPUT_ROOT / "tables" / "fault_conditioned_features.csv",
        index=False,
    )

    logger.info("\n%s", result.to_string(index=False))

    for feature in FEATURES:

        fig, ax = plt.subplots(figsize=(9, 5))

        for label, name in [
            (0, "Non-fault"),
            (1, "Fault"),
        ]:

            values = sample.loc[
                sample[TARGET] == label,
                feature,
            ].to_numpy()

            ax.hist(
                values,
                bins=HISTOGRAM_BINS,
                density=True,
                alpha=0.45,
                label=name,
            )

        ax.set_title(f"{feature}: Fault vs Non-fault")
        ax.set_xlabel(feature)
        ax.set_ylabel("Density")
        ax.legend()

        fig.tight_layout()

        fig.savefig(
            OUTPUT_ROOT / "plots" / f"{feature}_fault_comparison.png",
            dpi=140,
        )

        plt.close(fig)

    return result


# ============================================================
# OLS LINEAR PROBABILITY MODEL
# ============================================================

def fit_ols(sample):

    logger.info("=" * 80)
    logger.info("OLS LINEAR PROBABILITY MODEL")
    logger.info("=" * 80)

    X = sample[FEATURES].astype(float).copy()
    y = sample[TARGET].astype(float)

    # Standardize predictors.
    means = X.mean()
    stds = X.std(ddof=0).replace(0, 1)

    X_standardized = (X - means) / stds

    X_design = sm.add_constant(
        X_standardized,
        has_constant="add",
    )

    logger.info(
        "Observations: %s",
        len(X_design),
    )

    logger.info(
        "Predictors: %s",
        len(FEATURES),
    )

    model = sm.OLS(
        y,
        X_design,
    ).fit()

    robust_model = model.get_robustcov_results(
        cov_type="HC3"
    )

    logger.info("\nOLS SUMMARY\n%s", model.summary())

    logger.info(
        "\nHC3 ROBUST SUMMARY\n%s",
        robust_model.summary(),
    )

    with open(
        OUTPUT_ROOT / "ols" / "ols_summary.txt",
        "w",
    ) as file:

        file.write(str(model.summary()))

    with open(
        OUTPUT_ROOT / "ols" / "ols_hc3_summary.txt",
        "w",
    ) as file:

        file.write(str(robust_model.summary()))

    names = X_design.columns.tolist()

    confidence_intervals = robust_model.conf_int()

    coefficient_table = pd.DataFrame({
        "feature": names,
        "coefficient": np.asarray(model.params),
        "std_error_ols": np.asarray(model.bse),
        "std_error_hc3": np.asarray(robust_model.bse),
        "t_value_hc3": np.asarray(robust_model.tvalues),
        "p_value_hc3": np.asarray(robust_model.pvalues),
        "ci_lower_hc3": confidence_intervals[:, 0],
        "ci_upper_hc3": confidence_intervals[:, 1],
    })

    coefficient_table.to_csv(
        OUTPUT_ROOT / "ols" / "ols_coefficients.csv",
        index=False,
    )

    logger.info(
        "OLS COEFFICIENTS\n%s",
        coefficient_table.to_string(index=False),
    )

    predictions = np.asarray(
        model.predict(X_design)
    )

    residuals = (
        y.to_numpy() - predictions
    )

    residual_data = pd.DataFrame({
        "pixel_id": sample["pixel_id"].to_numpy(),
        "x": sample["x"].to_numpy(),
        "y": sample["y"].to_numpy(),
        "actual": y.to_numpy(),
        "fitted": predictions,
        "residual": residuals,
    })

    residual_data.to_parquet(
        OUTPUT_ROOT / "ols" / "ols_residuals.parquet",
        index=False,
    )

    return (
        model,
        robust_model,
        coefficient_table,
        residual_data,
        X_design,
        y,
    )


# ============================================================
# VIF AND CONDITION NUMBER
# ============================================================

def calculate_vif(X_design):

    logger.info("=" * 80)
    logger.info("MULTICOLLINEARITY ANALYSIS")
    logger.info("=" * 80)

    X = X_design.drop(
        columns=["const"]
    )

    matrix = X.to_numpy()

    records = []

    for i, feature in enumerate(X.columns):

        vif = variance_inflation_factor(
            matrix,
            i,
        )

        records.append({
            "feature": feature,
            "VIF": vif,
        })

    result = pd.DataFrame(records).sort_values(
        "VIF",
        ascending=False,
    )

    condition_number = np.linalg.cond(
        X_design.to_numpy()
    )

    result.to_csv(
        OUTPUT_ROOT / "ols" / "vif.csv",
        index=False,
    )

    with open(
        OUTPUT_ROOT / "ols" / "condition_number.txt",
        "w",
    ) as file:

        file.write(
            f"Condition number: {condition_number}\n"
        )

    logger.info(
        "Condition number: %.6f",
        condition_number,
    )

    logger.info("\n%s", result.to_string(index=False))

    return result, condition_number


# ============================================================
# RESIDUAL DIAGNOSTICS
# ============================================================

def residual_diagnostics(
    model,
    X_design,
    y,
    residual_data,
):

    logger.info("=" * 80)
    logger.info("OLS RESIDUAL DIAGNOSTICS")
    logger.info("=" * 80)

    fitted = residual_data["fitted"].to_numpy()
    residuals = residual_data["residual"].to_numpy()

    # Jarque-Bera.
    jb_stat, jb_pvalue = jarque_bera(
        residuals
    )

    # Breusch-Pagan.
    bp_lm, bp_lm_p, bp_f, bp_f_p = het_breuschpagan(
        residuals,
        X_design,
    )

    # Ramsey RESET.
    try:

        reset = linear_reset(
            model,
            power=2,
            use_f=True,
        )

        reset_stat = float(
            np.asarray(reset.fvalue).squeeze()
        )

        reset_pvalue = float(
            np.asarray(reset.pvalue).squeeze()
        )

    except Exception as exc:

        logger.warning(
            "RESET failed: %s",
            exc,
        )

        reset_stat = np.nan
        reset_pvalue = np.nan

    result = {
        "n_observations": len(residuals),
        "r_squared": model.rsquared,
        "adjusted_r_squared": model.rsquared_adj,
        "f_statistic": model.fvalue,
        "f_pvalue": model.f_pvalue,
        "rmse": np.sqrt(np.mean(residuals ** 2)),
        "residual_mean": np.mean(residuals),
        "residual_std": np.std(residuals),
        "residual_skewness": skew(residuals),
        "residual_excess_kurtosis": kurtosis(residuals),
        "jarque_bera_statistic": jb_stat,
        "jarque_bera_pvalue": jb_pvalue,
        "breusch_pagan_lm": bp_lm,
        "breusch_pagan_lm_pvalue": bp_lm_p,
        "breusch_pagan_f": bp_f,
        "breusch_pagan_f_pvalue": bp_f_p,
        "ramsey_reset_statistic": reset_stat,
        "ramsey_reset_pvalue": reset_pvalue,
    }

    result_df = pd.DataFrame([result])

    result_df.to_csv(
        OUTPUT_ROOT / "ols" / "ols_diagnostics.csv",
        index=False,
    )

    logger.info("\n%s", result_df.to_string(index=False))

    # Residuals vs fitted.
    fig, ax = plt.subplots(figsize=(9, 6))

    ax.scatter(
        fitted,
        residuals,
        s=3,
        alpha=0.15,
    )

    ax.axhline(
        0,
        linestyle="--",
    )

    ax.set_xlabel("Fitted values")
    ax.set_ylabel("Residuals")
    ax.set_title("OLS Residuals vs Fitted")

    fig.tight_layout()

    fig.savefig(
        OUTPUT_ROOT / "ols" / "residuals_vs_fitted.png",
        dpi=150,
    )

    plt.close(fig)

    # Residual histogram.
    fig, ax = plt.subplots(figsize=(9, 5))

    ax.hist(
        residuals,
        bins=100,
        density=True,
        alpha=0.75,
    )

    ax.set_title("OLS Residual Distribution")
    ax.set_xlabel("Residual")
    ax.set_ylabel("Density")

    fig.tight_layout()

    fig.savefig(
        OUTPUT_ROOT / "ols" / "residual_distribution.png",
        dpi=150,
    )

    plt.close(fig)

    # Q-Q plot.
    fig = sm.qqplot(
        residuals,
        line="45",
        fit=True,
    )

    fig.suptitle("OLS Residual Q-Q Plot")

    fig.tight_layout()

    fig.savefig(
        OUTPUT_ROOT / "ols" / "residual_qq.png",
        dpi=150,
    )

    plt.close(fig)

    # Actual vs fitted.
    fig, ax = plt.subplots(figsize=(9, 5))

    ax.scatter(
        fitted,
        y.to_numpy(),
        s=3,
        alpha=0.15,
    )

    ax.axhline(
        0,
        linestyle="--",
        linewidth=1,
    )

    ax.axhline(
        1,
        linestyle="--",
        linewidth=1,
    )

    ax.set_xlabel("Fitted probability")
    ax.set_ylabel("Observed fault label")
    ax.set_title("OLS Actual vs Fitted")

    fig.tight_layout()

    fig.savefig(
        OUTPUT_ROOT / "ols" / "actual_vs_fitted.png",
        dpi=150,
    )

    plt.close(fig)

    return result_df


# ============================================================
# SPATIAL SAMPLE
# ============================================================

def extract_spatial_sample(con):

    logger.info("=" * 80)
    logger.info("EXTRACTING SPATIAL SAMPLE")
    logger.info("=" * 80)

    # Divide the raster coordinate extent into a coarse grid.
    # Sample within spatial cells to improve geographic coverage.

    query = f"""
        WITH bounds AS (
            SELECT
                MIN(x) AS min_x,
                MAX(x) AS max_x,
                MIN(y) AS min_y,
                MAX(y) AS max_y
            FROM {TABLE_NAME}
            WHERE {TARGET} IS NOT NULL
        ),

        cells AS (
            SELECT
                pixel_id,
                x,
                y,
                {TARGET},
                FLOOR(
                    (x - min_x) / 10000
                ) AS grid_x,
                FLOOR(
                    (y - min_y) / 10000
                ) AS grid_y
            FROM {TABLE_NAME}, bounds
            WHERE {TARGET} IS NOT NULL
        ),

        ranked AS (
            SELECT
                *,
                ROW_NUMBER() OVER (
                    PARTITION BY grid_x, grid_y
                    ORDER BY HASH(pixel_id, {RANDOM_STATE})
                ) AS rn
            FROM cells
        )

        SELECT
            pixel_id,
            x,
            y,
            {TARGET}
        FROM ranked
        WHERE rn <= 100
        LIMIT {SPATIAL_SAMPLE_SIZE}
    """

    sample = con.execute(query).df()

    if len(sample) < SPATIAL_K + 1:
        raise RuntimeError(
            "Insufficient spatial sample for Moran's I."
        )

    logger.info(
        "Spatial sample size: %s",
        len(sample),
    )

    return sample


# ============================================================
# MORAN'S I
# ============================================================

def calculate_morans_i(
    residual_data,
    k=SPATIAL_K,
):

    logger.info("=" * 80)
    logger.info("MORAN'S I: SPATIAL RESIDUAL AUTOCORRELATION")
    logger.info("=" * 80)

    data = residual_data.copy()

    if len(data) > SPATIAL_SAMPLE_SIZE:

        # Spatially distributed selection using a coarse grid.
        data["grid_x"] = (
            data["x"] // 10000
        )

        data["grid_y"] = (
            data["y"] // 10000
        )

        data["_hash"] = (
            data["pixel_id"].astype("uint64")
            * np.uint64(11400714819323198485)
            + np.uint64(RANDOM_STATE)
        )

        data = (
            data.sort_values("_hash")
            .groupby(
                ["grid_x", "grid_y"],
                sort=False,
            )
            .head(
                max(1, SPATIAL_SAMPLE_SIZE // 100)
            )
            .head(SPATIAL_SAMPLE_SIZE)
        )

    coordinates = data[["x", "y"]].to_numpy(
        dtype=float
    )

    residuals = data["residual"].to_numpy(
        dtype=float
    )

    n = len(residuals)

    if n <= k:
        raise ValueError(
            "Spatial sample is too small."
        )

    tree = cKDTree(coordinates)

    distances, indices = tree.query(
        coordinates,
        k=k + 1,
    )

    # Remove self-neighbor.
    indices = indices[:, 1:]

    rows = np.repeat(
        np.arange(n),
        k,
    )

    cols = indices.reshape(-1)

    weights = csr_matrix(
        (
            np.ones(len(rows)),
            (rows, cols),
        ),
        shape=(n, n),
    )

    row_sums = np.asarray(
        weights.sum(axis=1)
    ).ravel()

    weights = csr_matrix(
        weights.multiply(
            (1.0 / row_sums)[:, None]
        )
    )

    z = residuals - residuals.mean()

    denominator = np.sum(z ** 2)

    if denominator == 0:
        raise ValueError(
            "Residual variance is zero."
        )

    S0 = float(weights.sum())

    numerator = float(
        z @ (weights @ z)
    )

    morans_i = (
        (n / S0)
        * numerator
        / denominator
    )

    expected_i = -1.0 / (n - 1)

    rng = np.random.default_rng(
        RANDOM_STATE
    )

    permutation_values = np.empty(
        MORAN_PERMUTATIONS
    )

    for i in range(MORAN_PERMUTATIONS):

        permuted = rng.permutation(z)

        numerator_perm = float(
            permuted @ (weights @ permuted)
        )

        permutation_values[i] = (
            (n / S0)
            * numerator_perm
            / denominator
        )

    p_value = (
        1 + np.sum(
            np.abs(permutation_values - expected_i)
            >= np.abs(morans_i - expected_i)
        )
    ) / (MORAN_PERMUTATIONS + 1)

    result = pd.DataFrame([{
        "n": n,
        "k_neighbors": k,
        "morans_i": morans_i,
        "expected_i": expected_i,
        "permutation_pvalue": p_value,
        "permutations": MORAN_PERMUTATIONS,
    }])

    result.to_csv(
        OUTPUT_ROOT / "spatial" / "morans_i.csv",
        index=False,
    )

    logger.info("\n%s", result.to_string(index=False))

    return result


# ============================================================
# OLS COEFFICIENT VISUALIZATION
# ============================================================

def plot_ols_coefficients(coefficient_table):

    coefficients = coefficient_table[
        coefficient_table["feature"] != "const"
    ].copy()

    coefficients = coefficients.sort_values(
        "coefficient"
    )

    fig, ax = plt.subplots(figsize=(10, 8))

    y_positions = np.arange(
        len(coefficients)
    )

    ax.errorbar(
        coefficients["coefficient"],
        y_positions,
        xerr=[
            coefficients["coefficient"]
            - coefficients["ci_lower_hc3"],

            coefficients["ci_upper_hc3"]
            - coefficients["coefficient"],
        ],
        fmt="o",
        capsize=3,
    )

    ax.axvline(
        0,
        linestyle="--",
    )

    ax.set_yticks(y_positions)

    ax.set_yticklabels(
        coefficients["feature"]
    )

    ax.set_xlabel("Standardized OLS coefficient")
    ax.set_title("OLS Coefficients with HC3 95% Confidence Intervals")

    fig.tight_layout()

    fig.savefig(
        OUTPUT_ROOT / "ols" / "ols_coefficients.png",
        dpi=160,
    )

    plt.close(fig)


# ============================================================
# MAIN
# ============================================================

def main():

    logger.info("=" * 80)
    logger.info("GEMS EXPLORATORY DATA ANALYSIS")
    logger.info("=" * 80)

    logger.info(
        "Project root: %s",
        PROJECT_ROOT,
    )

    con = connect_database()

    try:

        # 1. Dataset integrity.
        get_dataset_information(con)

        # 2. Full-dataset statistics.
        feature_summary_statistics(con)

        # 3. Stratified modeling sample.
        sample = extract_modeling_sample(con)

        # 4. Feature distributions.
        plot_feature_distributions(sample)

        feature_distribution_diagnostics(sample)

        # 5. Correlations.
        correlation_analysis(sample)

        # 6. Fault-conditioned comparisons.
        fault_conditioned_analysis(sample)

        # 7. OLS.
        (
            model,
            robust_model,
            coefficient_table,
            residual_data,
            X_design,
            y,
        ) = fit_ols(sample)

        # 8. VIF.
        calculate_vif(X_design)

        # 9. Residual diagnostics.
        residual_diagnostics(
            model,
            X_design,
            y,
            residual_data,
        )

        # 10. Spatial residual autocorrelation.
        calculate_morans_i(
            residual_data,
            k=SPATIAL_K,
        )

        # 11. Coefficient plot.
        plot_ols_coefficients(
            coefficient_table
        )

        logger.info("=" * 80)
        logger.info("EDA COMPLETE")
        logger.info("Outputs: %s", OUTPUT_ROOT)
        logger.info("=" * 80)

    finally:

        con.close()


if __name__ == "__main__":
    main()
