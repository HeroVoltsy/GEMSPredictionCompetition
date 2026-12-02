
#!/usr/bin/env python3
"""
GEMS Prize Challenge
03 - Exploratory Data Analysis + OLS Diagnostics

Dataset:
    outputs/features/pixel_features.parquet
    database/gems.duckdb

Analyses:
    1. Dataset integrity and label distribution
    2. Full-dataset feature summary statistics
    3. Feature quantiles and distribution diagnostics
    4. Pearson and Spearman correlations
    5. Fault-conditioned feature comparisons
    6. OLS linear probability model
    7. HC3 robust inference
    8. VIF and multicollinearity
    9. Residual diagnostics
   10. Spatial residual autocorrelation (kNN Moran's I)
   11. Diagnostic plots

Memory strategy:
    - DuckDB handles full-dataset aggregations.
    - A reproducible sample is used for OLS and correlation.
    - Spatial autocorrelation uses a smaller subsample.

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

from scipy.stats import (
    jarque_bera,
    skew,
    kurtosis,
)
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix

import statsmodels.api as sm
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

FEATURES = [f"feature_{i:02d}" for i in range(1, 20)]

TARGET = "existing_fault"

COORDINATES = ["x", "y"]

RANDOM_STATE = 42

# Statistical modeling sample.
OLS_SAMPLE_SIZE = 200_000

# Smaller sample for spatial residual analysis.
SPATIAL_SAMPLE_SIZE = 10_000

# Number of nearest neighbors for Moran's I.
SPATIAL_K = 8

# Number of histogram bins.
HISTOGRAM_BINS = 80


# ============================================================
# LOGGING
# ============================================================

OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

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

LOG_PATH = OUTPUT_ROOT / "03_eda.log"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(LOG_PATH),
        logging.StreamHandler(),
    ],
)

logger = logging.getLogger("GEMS_EDA")


# ============================================================
# DATABASE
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

    # Restrict parallelism and memory usage for low-memory systems.
    con.execute("SET threads = 4")
    con.execute("SET memory_limit = '4GB'")

    logger.info("Connected to DuckDB")

    return con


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

    df = con.execute(query).df()

    df.to_csv(
        OUTPUT_ROOT / "tables" / "dataset_summary.csv",
        index=False,
    )

    logger.info("\n%s", df.to_string(index=False))

    return df


# ============================================================
# FULL DATASET FEATURE STATISTICS
# ============================================================

def feature_summary_statistics(con):

    logger.info("=" * 80)
    logger.info("FULL DATASET FEATURE STATISTICS")
    logger.info("=" * 80)

    expressions = []

    for feature in FEATURES:

        expressions.extend([
            f"AVG({feature}) AS {feature}_mean",
            f"STDDEV_SAMP({feature}) AS {feature}_std",
            f"MIN({feature}) AS {feature}_min",
            f"MAX({feature}) AS {feature}_max",

            f"QUANTILE_CONT({feature}, 0.001) AS {feature}_q001",
            f"QUANTILE_CONT({feature}, 0.01) AS {feature}_q01",
            f"QUANTILE_CONT({feature}, 0.05) AS {feature}_q05",
            f"QUANTILE_CONT({feature}, 0.25) AS {feature}_q25",
            f"QUANTILE_CONT({feature}, 0.50) AS {feature}_median",
            f"QUANTILE_CONT({feature}, 0.75) AS {feature}_q75",
            f"QUANTILE_CONT({feature}, 0.95) AS {feature}_q95",
            f"QUANTILE_CONT({feature}, 0.99) AS {feature}_q99",
            f"QUANTILE_CONT({feature}, 0.999) AS {feature}_q999",
        ])

    query = f"""
        SELECT
            {", ".join(expressions)}
        FROM {TABLE_NAME}
    """

    result = con.execute(query).df()

    records = []

    for feature in FEATURES:

        row = {
            "feature": feature,
        }

        for stat in [
            "mean",
            "std",
            "min",
            "max",
            "q001",
            "q01",
            "q05",
            "q25",
            "median",
            "q75",
            "q95",
            "q99",
            "q999",
        ]:
            row[stat] = result.iloc[0][f"{feature}_{stat}"]

        q25 = row["q25"]
        q75 = row["q75"]

        row["iqr"] = q75 - q25

        row["upper_outlier_threshold"] = (
            q75 + 1.5 * row["iqr"]
        )

        row["lower_outlier_threshold"] = (
            q25 - 1.5 * row["iqr"]
        )

        records.append(row)

    summary = pd.DataFrame(records)

    summary.to_csv(
        OUTPUT_ROOT / "tables" / "feature_summary.csv",
        index=False,
    )

    logger.info("\n%s", summary.to_string(index=False))

    return summary


# ============================================================
# REPRODUCIBLE SAMPLE
# ============================================================

def extract_modeling_sample(con):

    logger.info("=" * 80)
    logger.info("EXTRACTING MODELING SAMPLE")
    logger.info("=" * 80)

    columns = [
        "pixel_id",
        "x",
        "y",
        TARGET,
        *FEATURES,
    ]

    query = f"""
        SELECT
            {", ".join(columns)}
        FROM {TABLE_NAME}
        WHERE {TARGET} IS NOT NULL
        USING SAMPLE reservoir({OLS_SAMPLE_SIZE} ROWS)
        REPEATABLE({RANDOM_STATE})
    """

    sample = con.execute(query).df()

    if sample.empty:
        raise RuntimeError("Modeling sample is empty.")

    sample = sample.replace(
        [np.inf, -np.inf],
        np.nan,
    ).dropna(
        subset=[TARGET, *FEATURES, *COORDINATES]
    )

    sample[TARGET] = sample[TARGET].astype(int)

    logger.info(
        "Sample shape: %s",
        sample.shape,
    )

    logger.info(
        "Sample positive prevalence: %.5f",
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

        values = sample[feature].dropna().to_numpy()

        fig, ax = plt.subplots(figsize=(9, 5))

        ax.hist(
            values,
            bins=HISTOGRAM_BINS,
            density=True,
            alpha=0.75,
        )

        ax.set_title(
            f"Distribution of {feature}"
        )

        ax.set_xlabel(feature)
        ax.set_ylabel("Density")

        fig.tight_layout()

        fig.savefig(
            OUTPUT_ROOT / "plots" / f"{feature}_distribution.png",
            dpi=150,
        )

        plt.close(fig)

    logger.info("Saved individual feature distributions")


def feature_distribution_diagnostics(sample):

    records = []

    for feature in FEATURES:

        values = sample[feature].dropna().to_numpy()

        records.append({
            "feature": feature,
            "mean": np.mean(values),
            "std": np.std(values),
            "skewness": skew(values),
            "excess_kurtosis": kurtosis(values),
            "zero_fraction": np.mean(values == 0),
            "negative_fraction": np.mean(values < 0),
        })

    result = pd.DataFrame(records)

    result.to_csv(
        OUTPUT_ROOT / "tables" / "distribution_diagnostics.csv",
        index=False,
    )

    logger.info(
        "\n%s",
        result.to_string(index=False),
    )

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

        fig, ax = plt.subplots(figsize=(13, 11))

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

        ax.set_title(
            f"{name.title()} Feature Correlation"
        )

        fig.colorbar(
            image,
            ax=ax,
            label="Correlation",
        )

        fig.tight_layout()

        fig.savefig(
            OUTPUT_ROOT / "plots" / f"{name}_correlation.png",
            dpi=180,
        )

        plt.close(fig)

    # Extract highly correlated pairs.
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
        "\nTop correlated feature pairs:\n%s",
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
        ].dropna()

        negative = sample.loc[
            sample[TARGET] == 0,
            feature,
        ].dropna()

        pos_mean = positive.mean()
        neg_mean = negative.mean()

        pooled_std = np.sqrt(
            (
                positive.var(ddof=1)
                + negative.var(ddof=1)
            ) / 2
        )

        standardized_difference = (
            (pos_mean - neg_mean) / pooled_std
            if pooled_std > 0
            else np.nan
        )

        records.append({
            "feature": feature,
            "positive_mean": pos_mean,
            "negative_mean": neg_mean,
            "positive_median": positive.median(),
            "negative_median": negative.median(),
            "mean_difference": pos_mean - neg_mean,
            "standardized_difference": standardized_difference,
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

    logger.info(
        "\n%s",
        result.to_string(index=False),
    )

    # Compare feature distributions.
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

        ax.set_title(
            f"{feature}: Fault vs Non-fault"
        )

        ax.set_xlabel(feature)
        ax.set_ylabel("Density")
        ax.legend()

        fig.tight_layout()

        fig.savefig(
            OUTPUT_ROOT / "plots" / f"{feature}_fault_comparison.png",
            dpi=150,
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

    # Standardize predictors for coefficient comparability.
    means = X.mean()
    stds = X.std(ddof=0)

    stds = stds.replace(0, 1)

    X_standardized = (X - means) / stds

    X_design = sm.add_constant(
        X_standardized,
        has_constant="add",
    )

    logger.info(
        "Fitting OLS on %s observations and %s predictors",
        len(X_design),
        len(FEATURES),
    )

    model = sm.OLS(
        y,
        X_design,
    ).fit()

    # Heteroscedasticity-robust inference.
    robust_model = model.get_robustcov_results(
        cov_type="HC3"
    )

    logger.info("\nOLS SUMMARY\n%s", model.summary())

    logger.info(
        "\nHC3 ROBUST SUMMARY\n%s",
        robust_model.summary(),
    )

    # Save model summaries.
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

    # Build coefficient table.
    names = X_design.columns.tolist()

    coefficient_table = pd.DataFrame({
        "feature": names,
        "coefficient": model.params.to_numpy(),
        "std_error_ols": model.bse.to_numpy(),
        "std_error_hc3": robust_model.bse,
        "t_value_hc3": robust_model.tvalues,
        "p_value_hc3": robust_model.pvalues,
        "ci_lower_hc3": robust_model.conf_int()[:, 0],
        "ci_upper_hc3": robust_model.conf_int()[:, 1],
    })

    coefficient_table.to_csv(
        OUTPUT_ROOT / "ols" / "ols_coefficients.csv",
        index=False,
    )

    logger.info(
        "\nOLS COEFFICIENTS\n%s",
        coefficient_table.to_string(index=False),
    )

    # Save fitted values and residuals.
    predictions = model.predict(X_design)

    residuals = y.to_numpy() - predictions.to_numpy()

    residual_data = pd.DataFrame({
        "pixel_id": sample["pixel_id"].to_numpy(),
        "x": sample["x"].to_numpy(),
        "y": sample["y"].to_numpy(),
        "actual": y.to_numpy(),
        "fitted": predictions.to_numpy(),
        "residual": residuals,
    })

    residual_data.to_parquet(
        OUTPUT_ROOT / "ols" / "ols_residuals.parquet",
        index=False,
    )

    return model, robust_model, coefficient_table, residual_data, X_design, y


# ============================================================
# MULTICOLLINEARITY / VIF
# ============================================================

def calculate_vif(X_design):

    logger.info("=" * 80)
    logger.info("MULTICOLLINEARITY ANALYSIS")
    logger.info("=" * 80)

    records = []

    # Exclude intercept.
    X = X_design.drop(columns=["const"])

    for i, feature in enumerate(X.columns):

        vif = variance_inflation_factor(
            X.to_numpy(),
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

    result.to_csv(
        OUTPUT_ROOT / "ols" / "vif.csv",
        index=False,
    )

    condition_number = np.linalg.cond(
        X_design.to_numpy()
    )

    logger.info(
        "Condition number: %.4f",
        condition_number,
    )

    logger.info(
        "\nVIF:\n%s",
        result.to_string(index=False),
    )

    with open(
        OUTPUT_ROOT / "ols" / "condition_number.txt",
        "w",
    ) as file:

        file.write(
            f"Condition number: {condition_number}\n"
        )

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

    # 1. Jarque-Bera.
    jb_stat, jb_pvalue = jarque_bera(residuals)

    # 2. Breusch-Pagan.
    bp_lm, bp_lm_p, bp_f, bp_f_p = het_breuschpagan(
        residuals,
        X_design,
    )

    # 3. Ramsey RESET.
    try:

        reset = linear_reset(
            model,
            power=2,
            use_f=True,
        )

        reset_stat = float(np.asarray(reset.fvalue).squeeze())
        reset_pvalue = float(np.asarray(reset.pvalue).squeeze())

    except Exception as exc:

        logger.warning(
            "RESET test failed: %s",
            exc,
        )

        reset_stat = np.nan
        reset_pvalue = np.nan

    # 4. Residual summary.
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

    logger.info(
        "\n%s",
        result_df.to_string(index=False),
    )

    # --------------------------------------------------------
    # Residual vs fitted
    # --------------------------------------------------------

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
        linewidth=1,
    )

    ax.set_xlabel("Fitted values")
    ax.set_ylabel("Residuals")
    ax.set_title("OLS Residuals vs Fitted Values")

    fig.tight_layout()

    fig.savefig(
        OUTPUT_ROOT / "ols" / "residuals_vs_fitted.png",
        dpi=160,
    )

    plt.close(fig)

    # --------------------------------------------------------
    # Residual histogram
    # --------------------------------------------------------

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
        dpi=160,
    )

    plt.close(fig)

    # --------------------------------------------------------
    # Q-Q plot
    # --------------------------------------------------------

    fig = sm.qqplot(
        residuals,
        line="45",
        fit=True,
    )

    fig.suptitle("OLS Residual Q-Q Plot")

    fig.tight_layout()

    fig.savefig(
        OUTPUT_ROOT / "ols" / "residual_qq.png",
        dpi=160,
    )

    plt.close(fig)

    # --------------------------------------------------------
    # Actual vs fitted
    # --------------------------------------------------------

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.scatter(
        fitted,
        y.to_numpy(),
        s=3,
        alpha=0.15,
    )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
    )

    ax.set_xlabel("Fitted probability")
    ax.set_ylabel("Observed fault label")
    ax.set_title("OLS Actual vs Fitted")

    fig.tight_layout()

    fig.savefig(
        OUTPUT_ROOT / "ols" / "actual_vs_fitted.png",
        dpi=160,
    )

    plt.close(fig)

    return result_df


# ============================================================
# MORAN'S I: SPATIAL RESIDUAL AUTOCORRELATION
# ============================================================

def calculate_morans_i(
    residual_data,
    k=SPATIAL_K,
):

    logger.info("=" * 80)
    logger.info("SPATIAL RESIDUAL AUTOCORRELATION")
    logger.info("=" * 80)

    data = residual_data.copy()

    if len(data) > SPATIAL_SAMPLE_SIZE:

        data = data.sample(
            n=SPATIAL_SAMPLE_SIZE,
            random_state=RANDOM_STATE,
        )

    coordinates = data[["x", "y"]].to_numpy()
    residuals = data["residual"].to_numpy()

    n = len(residuals)

    if n <= k:
        raise ValueError(
            "Spatial sample is too small for requested k."
        )

    tree = cKDTree(coordinates)

    distances, indices = tree.query(
        coordinates,
        k=k + 1,
    )

    # First neighbor is the point itself.
    indices = indices[:, 1:]
    distances = distances[:, 1:]

    rows = np.repeat(
        np.arange(n),
        k,
    )

    cols = indices.reshape(-1)

    # Binary row-standardized kNN weights.
    weights = csr_matrix(
        (
            np.ones(len(rows), dtype=float),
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

    numerator = float(
        z @ (weights @ z)
    )

    S0 = float(weights.sum())

    morans_i = (
        (n / S0)
        * (numerator / denominator)
    )

    expected_i = -1.0 / (n - 1)

    # Permutation test.
    rng = np.random.default_rng(RANDOM_STATE)

    n_permutations = 199

    permutation_values = np.empty(
        n_permutations,
        dtype=float,
    )

    for i in range(n_permutations):

        permuted = rng.permutation(z)

        numerator_perm = float(
            permuted @ (weights @ permuted)
        )

        permutation_values[i] = (
            (n / S0)
            * (numerator_perm / denominator)
        )

    # Two-sided empirical permutation p-value.
    p_value = (
        1
        + np.sum(
            np.abs(permutation_values - expected_i)
            >= np.abs(morans_i - expected_i)
        )
    ) / (n_permutations + 1)

    result = pd.DataFrame([{
        "n": n,
        "k_neighbors": k,
        "morans_i": morans_i,
        "expected_i": expected_i,
        "permutation_pvalue": p_value,
        "permutations": n_permutations,
    }])

    result.to_csv(
        OUTPUT_ROOT / "spatial" / "morans_i.csv",
        index=False,
    )

    logger.info(
        "\n%s",
        result.to_string(index=False),
    )

    logger.info(
        "Interpretation: positive Moran's I indicates spatially "
        "similar residuals; negative values indicate spatial "
        "dispersion relative to the chosen neighbor graph."
    )

    return result


# ============================================================
# OLS COEFFICIENT PLOT
# ============================================================

def plot_ols_coefficients(coefficient_table):

    coefficients = coefficient_table[
        coefficient_table["feature"] != "const"
    ].copy()

    coefficients = coefficients.sort_values(
        "coefficient"
    )

    fig, ax = plt.subplots(figsize=(10, 8))

    y_positions = np.arange(len(coefficients))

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
        linewidth=1,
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
        dpi=170,
    )

    plt.close(fig)


# ============================================================
# MAIN
# ============================================================

def main():

    logger.info("=" * 80)
    logger.info("GEMS EXPLORATORY DATA ANALYSIS")
    logger.info("=" * 80)

    logger.info("Project root: %s", PROJECT_ROOT)

    con = connect_database()

    try:

        # 1. Dataset audit.
        get_dataset_information(con)

        # 2. Full dataset feature statistics.
        feature_summary_statistics(con)

        # 3. Modeling sample.
        sample = extract_modeling_sample(con)

        # 4. Distribution analysis.
        plot_feature_distributions(sample)

        feature_distribution_diagnostics(sample)

        # 5. Correlations.
        correlation_analysis(sample)

        # 6. Fault-conditioned analysis.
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

        # 11. Coefficient visualization.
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
