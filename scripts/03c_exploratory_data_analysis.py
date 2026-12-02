
#!/usr/bin/env python3
"""
GEMS EXPLORATORY DATA ANALYSIS

Memory-conscious EDA for the GEMS Prize Challenge.

Key safeguards:
- DuckDB-backed processing for the full 5M+ pixel dataset.
- Approximate full-dataset quantiles.
- Correct class-stratified sampling: filter BEFORE sampling.
- Explicit validation of requested and actual sample counts.
- Population-weighted OLS Linear Probability Model.
- HC3 robust standard errors.
- Independent population-representative spatial sample for Moran's I.
- Diagnostic outputs saved under outputs/diagnostics/.

Run:
    python3 scripts/03_exploratory_data_analysis.py
"""

from __future__ import annotations

import gc
import json
import logging
import warnings
from pathlib import Path

import duckdb
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

import scipy.stats as stats
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix

import statsmodels.api as sm
from statsmodels.stats.diagnostic import (
    het_breuschpagan,
    linear_reset,
)
from statsmodels.stats.outliers_influence import variance_inflation_factor

from sklearn.preprocessing import StandardScaler


# =============================================================================
# CONFIGURATION
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATABASE_PATH = PROJECT_ROOT / "database" / "gems.duckdb"
PARQUET_PATH = PROJECT_ROOT / "outputs" / "features" / "pixel_features.parquet"

OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "diagnostics"

TABLE_DIR = OUTPUT_ROOT / "tables"
PLOT_DIR = OUTPUT_ROOT / "plots"
OLS_DIR = OUTPUT_ROOT / "ols"
SPATIAL_DIR = OUTPUT_ROOT / "spatial"

for directory in [
    TABLE_DIR,
    PLOT_DIR,
    OLS_DIR,
    SPATIAL_DIR,
]:
    directory.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

DUCKDB_THREADS = 2
DUCKDB_MEMORY_LIMIT = "2GB"

N_POSITIVE_SAMPLE = 25_000
N_NEGATIVE_SAMPLE = 75_000

SPATIAL_SAMPLE_SIZE = 8_000
SPATIAL_K_NEIGHBORS = 8
MORAN_PERMUTATIONS = 199

FEATURES = [f"feature_{i:02d}" for i in range(1, 20)]

TARGET = "existing_fault"

QUANTILE_LEVELS = [
    0.001,
    0.01,
    0.05,
    0.25,
    0.50,
    0.75,
    0.95,
    0.99,
    0.999,
]


# =============================================================================
# LOGGING
# =============================================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger("GEMS_EDA")

warnings.filterwarnings("ignore", category=RuntimeWarning)


# =============================================================================
# DATABASE
# =============================================================================

def connect_database() -> duckdb.DuckDBPyConnection:
    """Connect to DuckDB and register the pixel feature Parquet file."""

    if not DATABASE_PATH.exists():
        raise FileNotFoundError(
            f"DuckDB database not found: {DATABASE_PATH}"
        )

    if not PARQUET_PATH.exists():
        raise FileNotFoundError(
            f"Pixel feature Parquet not found: {PARQUET_PATH}"
        )

    con = duckdb.connect(str(DATABASE_PATH))

    con.execute(f"SET threads = {DUCKDB_THREADS}")
    con.execute(f"SET memory_limit = '{DUCKDB_MEMORY_LIMIT}'")
    con.execute("SET preserve_insertion_order = false")

    # Use the existing table if it is already registered.
    tables = con.execute("SHOW TABLES").df()["name"].tolist()

    if "pixel_features" not in tables:
        con.execute(
            f"""
            CREATE VIEW pixel_features AS
            SELECT *
            FROM read_parquet('{PARQUET_PATH.as_posix()}')
            """
        )

    logger.info("Connected to DuckDB")
    logger.info("Threads: %s", DUCKDB_THREADS)
    logger.info("Memory limit: %s", DUCKDB_MEMORY_LIMIT)

    return con


# =============================================================================
# DATASET INFORMATION
# =============================================================================

def get_dataset_information(
    con: duckdb.DuckDBPyConnection,
) -> pd.DataFrame:

    logger.info("=" * 80)
    logger.info("DATASET INFORMATION")
    logger.info("=" * 80)

    query = f"""
        SELECT
            COUNT(*) AS total_rows,
            COUNT(DISTINCT pixel_id) AS unique_pixels,
            COUNT({TARGET}) AS labelled_pixels,

            SUM(CASE WHEN {TARGET} = 1 THEN 1 ELSE 0 END)
                AS positive_pixels,

            SUM(CASE WHEN {TARGET} = 0 THEN 1 ELSE 0 END)
                AS negative_pixels,

            SUM(CASE WHEN {TARGET} IS NULL THEN 1 ELSE 0 END)
                AS unknown_labels,

            MIN(x) AS min_x,
            MAX(x) AS max_x,
            MIN(y) AS min_y,
            MAX(y) AS max_y

        FROM pixel_features
    """

    result = con.execute(query).df()

    logger.info("\n%s", result.to_string(index=False))

    result.to_csv(
        TABLE_DIR / "dataset_summary.csv",
        index=False,
    )

    return result


# =============================================================================
# FULL DATASET FEATURE STATISTICS
# =============================================================================

def feature_summary_statistics(
    con: duckdb.DuckDBPyConnection,
) -> pd.DataFrame:

    logger.info("=" * 80)
    logger.info("APPROXIMATE FULL-DATASET FEATURE STATISTICS")
    logger.info("=" * 80)

    rows = []

    quantile_sql = ", ".join(
        [str(q) for q in QUANTILE_LEVELS]
    )

    for feature in FEATURES:

        logger.info("Processing %s", feature)

        query = f"""
            SELECT
                COUNT({feature}) AS n,
                AVG({feature}) AS mean,
                STDDEV_SAMP({feature}) AS std,
                MIN({feature}) AS min,
                MAX({feature}) AS max,

                APPROX_QUANTILE(
                    {feature},
                    [{quantile_sql}]
                ) AS quantiles

            FROM pixel_features
        """

        result = con.execute(query).fetchone()

        (
            n,
            mean,
            std,
            minimum,
            maximum,
            quantiles,
        ) = result

        q = list(quantiles)

        q001 = q[0]
        q01 = q[1]
        q05 = q[2]
        q25 = q[3]
        median = q[4]
        q75 = q[5]
        q95 = q[6]
        q99 = q[7]
        q999 = q[8]

        iqr = q75 - q25

        rows.append({
            "feature": feature,
            "n": n,
            "mean": mean,
            "std": std,
            "min": minimum,
            "max": maximum,
            "q001": q001,
            "q01": q01,
            "q05": q05,
            "q25": q25,
            "median": median,
            "q75": q75,
            "q95": q95,
            "q99": q99,
            "q999": q999,
            "iqr": iqr,
            "lower_outlier_threshold": q25 - 1.5 * iqr,
            "upper_outlier_threshold": q75 + 1.5 * iqr,
        })

    result = pd.DataFrame(rows)

    result.to_csv(
        TABLE_DIR / "feature_summary_statistics.csv",
        index=False,
    )

    logger.info("\n%s", result.to_string(index=False))

    return result


# =============================================================================
# CORRECTED CLASS-STRATIFIED SAMPLING
# =============================================================================

def get_population_class_counts(
    con: duckdb.DuckDBPyConnection,
) -> dict[int, int]:

    query = f"""
        SELECT
            {TARGET},
            COUNT(*) AS n
        FROM pixel_features
        WHERE {TARGET} IS NOT NULL
        GROUP BY {TARGET}
    """

    result = con.execute(query).df()

    return {
        int(row[TARGET]): int(row["n"])
        for _, row in result.iterrows()
    }


def extract_modeling_sample(
    con: duckdb.DuckDBPyConnection,
) -> pd.DataFrame:

    """
    Extract a class-stratified sample.

    IMPORTANT:
    The class filter is applied inside a subquery BEFORE sampling.

    This prevents DuckDB from sampling the full table and subsequently
    filtering the sampled rows by class.
    """

    logger.info("=" * 80)
    logger.info("EXTRACTING CORRECTED STRATIFIED MODELING SAMPLE")
    logger.info("=" * 80)

    population_counts = get_population_class_counts(con)

    n_positive_population = population_counts.get(1, 0)
    n_negative_population = population_counts.get(0, 0)

    logger.info(
        "Population positives: %s",
        f"{n_positive_population:,}",
    )

    logger.info(
        "Population negatives: %s",
        f"{n_negative_population:,}",
    )

    if n_positive_population == 0 or n_negative_population == 0:
        raise ValueError("One or both target classes are absent.")

    n_positive = min(
        N_POSITIVE_SAMPLE,
        n_positive_population,
    )

    n_negative = min(
        N_NEGATIVE_SAMPLE,
        n_negative_population,
    )

    columns = [
        "pixel_id",
        "row",
        "col",
        "x",
        "y",
        TARGET,
        *FEATURES,
    ]

    column_sql = ", ".join(columns)

    # Filter first, then sample.
    positive_query = f"""
        SELECT {column_sql}
        FROM (
            SELECT {column_sql}
            FROM pixel_features
            WHERE {TARGET} = 1
        ) AS positive_population

        USING SAMPLE reservoir({n_positive} ROWS)
        REPEATABLE ({RANDOM_STATE})
    """

    negative_query = f"""
        SELECT {column_sql}
        FROM (
            SELECT {column_sql}
            FROM pixel_features
            WHERE {TARGET} = 0
        ) AS negative_population

        USING SAMPLE reservoir({n_negative} ROWS)
        REPEATABLE ({RANDOM_STATE + 1})
    """

    logger.info(
        "Requested positive sample: %s",
        f"{n_positive:,}",
    )

    logger.info(
        "Requested negative sample: %s",
        f"{n_negative:,}",
    )

    positive_df = con.execute(positive_query).df()
    negative_df = con.execute(negative_query).df()

    positive_actual = len(positive_df)
    negative_actual = len(negative_df)

    # Fail loudly instead of silently accepting an incorrect sample.
    if positive_actual != n_positive:
        raise RuntimeError(
            f"Positive sampling failed: requested {n_positive:,}, "
            f"received {positive_actual:,}."
        )

    if negative_actual != n_negative:
        raise RuntimeError(
            f"Negative sampling failed: requested {n_negative:,}, "
            f"received {negative_actual:,}."
        )

    sample = pd.concat(
        [positive_df, negative_df],
        ignore_index=True,
    )

    del positive_df
    del negative_df
    gc.collect()

    sample[TARGET] = sample[TARGET].astype(np.int8)

    sample = sample.sample(
        frac=1,
        random_state=RANDOM_STATE,
    ).reset_index(drop=True)

    logger.info("Final sample shape: %s", sample.shape)

    actual_counts = sample[TARGET].value_counts().to_dict()

    logger.info(
        "Actual positive sample: %s",
        f"{actual_counts.get(1, 0):,}",
    )

    logger.info(
        "Actual negative sample: %s",
        f"{actual_counts.get(0, 0):,}",
    )

    prevalence = sample[TARGET].mean()

    logger.info(
        "Sample fault prevalence: %.6f",
        prevalence,
    )

    logger.info(
        "Population fault prevalence: %.6f",
        n_positive_population
        / (n_positive_population + n_negative_population),
    )

    sample.to_parquet(
        OLS_DIR / "modeling_sample.parquet",
        index=False,
    )

    # Persist class counts and weights for reproducibility.
    metadata = {
        "random_state": RANDOM_STATE,
        "population_positive": n_positive_population,
        "population_negative": n_negative_population,
        "sample_positive": positive_actual,
        "sample_negative": negative_actual,
        "population_prevalence": (
            n_positive_population
            / (n_positive_population + n_negative_population)
        ),
        "sample_prevalence": float(prevalence),
        "positive_sampling_weight": (
            n_positive_population / positive_actual
        ),
        "negative_sampling_weight": (
            n_negative_population / negative_actual
        ),
    }

    with open(
        OLS_DIR / "sampling_metadata.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(metadata, file, indent=4)

    return sample


# =============================================================================
# FEATURE DISTRIBUTIONS
# =============================================================================

def feature_distribution_analysis(
    sample: pd.DataFrame,
) -> pd.DataFrame:

    logger.info("=" * 80)
    logger.info("FEATURE DISTRIBUTIONS")
    logger.info("=" * 80)

    diagnostics = []

    for feature in FEATURES:

        logger.info("Plotting %s", feature)

        values = sample[feature].dropna().to_numpy()

        diagnostics.append({
            "feature": feature,
            "mean": np.mean(values),
            "std": np.std(values, ddof=1),
            "skewness": stats.skew(values),
            "excess_kurtosis": stats.kurtosis(values),
            "zero_fraction": np.mean(values == 0),
            "negative_fraction": np.mean(values < 0),
            "positive_fraction": np.mean(values > 0),
        })

        fig, axes = plt.subplots(
            1,
            2,
            figsize=(13, 4),
        )

        sns.histplot(
            values,
            bins=80,
            kde=True,
            ax=axes[0],
        )

        axes[0].set_title(f"{feature}: Distribution")

        sns.boxplot(
            x=values,
            ax=axes[1],
        )

        axes[1].set_title(f"{feature}: Boxplot")

        fig.tight_layout()

        fig.savefig(
            PLOT_DIR / f"{feature}_distribution.png",
            dpi=150,
        )

        plt.close(fig)

    result = pd.DataFrame(diagnostics)

    result.to_csv(
        TABLE_DIR / "distribution_diagnostics.csv",
        index=False,
    )

    logger.info("\n%s", result.to_string(index=False))

    return result


# =============================================================================
# CORRELATION ANALYSIS
# =============================================================================

def correlation_analysis(
    sample: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:

    logger.info("=" * 80)
    logger.info("CORRELATION ANALYSIS")
    logger.info("=" * 80)

    pearson = sample[FEATURES].corr(method="pearson")
    spearman = sample[FEATURES].corr(method="spearman")

    pearson.to_csv(
        TABLE_DIR / "pearson_correlation.csv",
    )

    spearman.to_csv(
        TABLE_DIR / "spearman_correlation.csv",
    )

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(22, 9),
    )

    sns.heatmap(
        pearson,
        cmap="coolwarm",
        center=0,
        ax=axes[0],
    )

    axes[0].set_title("Pearson Correlation")

    sns.heatmap(
        spearman,
        cmap="coolwarm",
        center=0,
        ax=axes[1],
    )

    axes[1].set_title("Spearman Rank Correlation")

    fig.tight_layout()

    fig.savefig(
        PLOT_DIR / "correlation_heatmaps.png",
        dpi=180,
    )

    plt.close(fig)

    pairs = []

    for i, feature_a in enumerate(FEATURES):

        for feature_b in FEATURES[i + 1:]:

            pairs.append({
                "feature_1": feature_a,
                "feature_2": feature_b,
                "pearson": pearson.loc[feature_a, feature_b],
                "spearman": spearman.loc[feature_a, feature_b],
                "abs_pearson": abs(
                    pearson.loc[feature_a, feature_b]
                ),
                "abs_spearman": abs(
                    spearman.loc[feature_a, feature_b]
                ),
            })

    pairs_df = pd.DataFrame(pairs)

    pairs_df = pairs_df.sort_values(
        "abs_spearman",
        ascending=False,
    )

    pairs_df.to_csv(
        TABLE_DIR / "correlation_pairs.csv",
        index=False,
    )

    logger.info(
        "Top correlated feature pairs:\n%s",
        pairs_df.head(20).to_string(index=False),
    )

    return pearson, spearman


# =============================================================================
# FAULT-CONDITIONED FEATURE ANALYSIS
# =============================================================================

def fault_conditioned_analysis(
    sample: pd.DataFrame,
) -> pd.DataFrame:

    logger.info("=" * 80)
    logger.info("FAULT-CONDITIONED FEATURE ANALYSIS")
    logger.info("=" * 80)

    positive = sample.loc[sample[TARGET] == 1]
    negative = sample.loc[sample[TARGET] == 0]

    rows = []

    for feature in FEATURES:

        pos = positive[feature].dropna()
        neg = negative[feature].dropna()

        n1 = len(pos)
        n0 = len(neg)

        mean1 = pos.mean()
        mean0 = neg.mean()

        var1 = pos.var(ddof=1)
        var0 = neg.var(ddof=1)

        pooled_variance = (
            ((n1 - 1) * var1 + (n0 - 1) * var0)
            / max(n1 + n0 - 2, 1)
        )

        pooled_std = np.sqrt(pooled_variance)

        standardized_difference = (
            (mean1 - mean0) / pooled_std
            if pooled_std > 0
            else np.nan
        )

        rows.append({
            "feature": feature,
            "positive_n": n1,
            "negative_n": n0,
            "positive_mean": mean1,
            "negative_mean": mean0,
            "positive_median": pos.median(),
            "negative_median": neg.median(),
            "mean_difference": mean1 - mean0,
            "standardized_difference": standardized_difference,
            "positive_std": pos.std(),
            "negative_std": neg.std(),
            "abs_standardized_difference": abs(
                standardized_difference
            ),
        })

    result = pd.DataFrame(rows)

    result = result.sort_values(
        "abs_standardized_difference",
        ascending=False,
    )

    result.to_csv(
        TABLE_DIR / "fault_conditioned_features.csv",
        index=False,
    )

    logger.info("\n%s", result.to_string(index=False))

    fig, ax = plt.subplots(figsize=(11, 7))

    plot_data = result.sort_values(
        "standardized_difference",
    )

    sns.barplot(
        data=plot_data,
        x="standardized_difference",
        y="feature",
        ax=ax,
    )

    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title("Standardized Feature Differences: Fault vs Non-Fault")

    fig.tight_layout()

    fig.savefig(
        PLOT_DIR / "fault_conditioned_effect_sizes.png",
        dpi=160,
    )

    plt.close(fig)

    return result


# =============================================================================
# POPULATION-WEIGHTED OLS
# =============================================================================

def fit_ols(
    sample: pd.DataFrame,
    population_counts: dict[int, int],
) -> tuple[sm.regression.linear_model.RegressionResultsWrapper, pd.DataFrame]:

    logger.info("=" * 80)
    logger.info("POPULATION-WEIGHTED OLS LINEAR PROBABILITY MODEL")
    logger.info("=" * 80)

    X = sample[FEATURES].copy()
    y = sample[TARGET].astype(float)

    # Standardize using the modeling sample.
    scaler = StandardScaler()

    X_scaled = pd.DataFrame(
        scaler.fit_transform(X),
        columns=FEATURES,
        index=X.index,
    )

    X_design = sm.add_constant(
        X_scaled,
        has_constant="add",
    )

    # Correct for class-dependent sampling probabilities.
    n_positive_population = population_counts[1]
    n_negative_population = population_counts[0]

    n_positive_sample = int((y == 1).sum())
    n_negative_sample = int((y == 0).sum())

    weights = np.where(
        y.to_numpy() == 1,
        n_positive_population / n_positive_sample,
        n_negative_population / n_negative_sample,
    )

    logger.info("Observations: %s", f"{len(sample):,}")
    logger.info("Predictors: %s", len(FEATURES))
    logger.info("Positive sample: %s", f"{n_positive_sample:,}")
    logger.info("Negative sample: %s", f"{n_negative_sample:,}")

    model = sm.WLS(
        y,
        X_design,
        weights=weights,
    ).fit()

    robust_model = model.get_robustcov_results(
        cov_type="HC3",
    )

    logger.info("\nWEIGHTED OLS SUMMARY\n%s", model.summary())
    logger.info(
        "\nWEIGHTED HC3 ROBUST SUMMARY\n%s",
        robust_model.summary(),
    )

    ci = robust_model.conf_int()

    coefficients = pd.DataFrame({
        "feature": X_design.columns,
        "coefficient": robust_model.params,
        "std_error_hc3": robust_model.bse,
        "t_value_hc3": robust_model.tvalues,
        "p_value_hc3": robust_model.pvalues,
        "ci_lower_hc3": ci[:, 0],
        "ci_upper_hc3": ci[:, 1],
    })

    coefficients.to_csv(
        OLS_DIR / "ols_coefficients.csv",
        index=False,
    )

    with open(
        OLS_DIR / "ols_summary.txt",
        "w",
        encoding="utf-8",
    ) as file:
        file.write(model.summary().as_text())

    with open(
        OLS_DIR / "ols_hc3_summary.txt",
        "w",
        encoding="utf-8",
    ) as file:
        file.write(robust_model.summary().as_text())

    logger.info(
        "OLS COEFFICIENTS\n%s",
        coefficients.to_string(index=False),
    )

    return robust_model, coefficients


# =============================================================================
# MULTICOLLINEARITY
# =============================================================================

def calculate_vif(
    sample: pd.DataFrame,
) -> pd.DataFrame:

    logger.info("=" * 80)
    logger.info("MULTICOLLINEARITY ANALYSIS")
    logger.info("=" * 80)

    X = sample[FEATURES].copy()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    vif_rows = []

    for i, feature in enumerate(FEATURES):

        vif = variance_inflation_factor(
            X_scaled,
            i,
        )

        vif_rows.append({
            "feature": feature,
            "VIF": vif,
        })

    result = pd.DataFrame(vif_rows)

    result = result.sort_values(
        "VIF",
        ascending=False,
    )

    condition_number = np.linalg.cond(X_scaled)

    logger.info(
        "Condition number: %.6f",
        condition_number,
    )

    logger.info("\n%s", result.to_string(index=False))

    result.to_csv(
        OLS_DIR / "vif_results.csv",
        index=False,
    )

    with open(
        OLS_DIR / "condition_number.txt",
        "w",
        encoding="utf-8",
    ) as file:
        file.write(f"{condition_number:.8f}\n")

    return result


# =============================================================================
# OLS RESIDUAL DIAGNOSTICS
# =============================================================================

def residual_diagnostics(
    model,
    sample: pd.DataFrame,
) -> pd.DataFrame:

    logger.info("=" * 80)
    logger.info("OLS RESIDUAL DIAGNOSTICS")
    logger.info("=" * 80)

    X = sample[FEATURES].copy()

    scaler = StandardScaler()

    X_scaled = pd.DataFrame(
        scaler.fit_transform(X),
        columns=FEATURES,
        index=X.index,
    )

    X_design = sm.add_constant(
        X_scaled,
        has_constant="add",
    )

    y = sample[TARGET].astype(float)

    fitted = model.predict(X_design)
    residuals = y.to_numpy() - fitted

    jb_stat, jb_pvalue = stats.jarque_bera(residuals)

    bp_lm, bp_lm_pvalue, bp_f, bp_f_pvalue = (
        het_breuschpagan(
            residuals,
            X_design,
        )
    )

    # RESET is evaluated on an unweighted OLS fit for the
    # conventional diagnostic test.
    reset_base = sm.OLS(
        y,
        X_design,
    ).fit()

    reset = linear_reset(
        reset_base,
        power=2,
        use_f=True,
    )

    result = pd.DataFrame([{
        "n_observations": len(sample),
        "r_squared_weighted": model.rsquared,
        "adjusted_r_squared_weighted": model.rsquared_adj,
        "rmse_weighted_sample": np.sqrt(
            np.average(
                residuals ** 2,
                weights=np.where(
                    y.to_numpy() == 1,
                    1.0,
                    1.0,
                ),
            )
        ),
        "residual_mean": np.mean(residuals),
        "residual_std": np.std(residuals),
        "residual_skewness": stats.skew(residuals),
        "residual_excess_kurtosis": stats.kurtosis(residuals),
        "jarque_bera_statistic": jb_stat,
        "jarque_bera_pvalue": jb_pvalue,
        "breusch_pagan_lm": bp_lm,
        "breusch_pagan_lm_pvalue": bp_lm_pvalue,
        "breusch_pagan_f": bp_f,
        "breusch_pagan_f_pvalue": bp_f_pvalue,
        "ramsey_reset_statistic": float(
            np.asarray(reset.fvalue).squeeze()
        ),
        "ramsey_reset_pvalue": float(
            np.asarray(reset.pvalue).squeeze()
        ),
    }])

    logger.info("\n%s", result.to_string(index=False))

    result.to_csv(
        OLS_DIR / "residual_diagnostics.csv",
        index=False,
    )

    residual_df = pd.DataFrame({
        "actual": y.to_numpy(),
        "fitted": fitted,
        "residual": residuals,
        "x": sample["x"].to_numpy(),
        "y": sample["y"].to_numpy(),
        "pixel_id": sample["pixel_id"].to_numpy(),
    })

    residual_df.to_parquet(
        OLS_DIR / "ols_residuals.parquet",
        index=False,
    )

    # Residual plots.
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(14, 10),
    )

    axes[0, 0].scatter(
        fitted,
        residuals,
        alpha=0.15,
        s=5,
    )

    axes[0, 0].axhline(0, color="red", linestyle="--")
    axes[0, 0].set_title("Residuals vs Fitted")
    axes[0, 0].set_xlabel("Fitted values")
    axes[0, 0].set_ylabel("Residuals")

    sns.histplot(
        residuals,
        bins=80,
        kde=True,
        ax=axes[0, 1],
    )

    axes[0, 1].set_title("Residual Distribution")

    sm.qqplot(
        residuals,
        line="45",
        ax=axes[1, 0],
    )

    axes[1, 0].set_title("Residual Q-Q Plot")

    axes[1, 1].scatter(
        fitted,
        np.abs(residuals),
        alpha=0.15,
        s=5,
    )

    axes[1, 1].set_title("Absolute Residuals vs Fitted")
    axes[1, 1].set_xlabel("Fitted values")
    axes[1, 1].set_ylabel("Absolute residuals")

    fig.tight_layout()

    fig.savefig(
        OLS_DIR / "residual_diagnostics.png",
        dpi=170,
    )

    plt.close(fig)

    return result


# =============================================================================
# INDEPENDENT SPATIAL SAMPLE
# =============================================================================

def extract_spatial_sample(
    con: duckdb.DuckDBPyConnection,
) -> pd.DataFrame:

    """
    Extract a separate random sample from the full labelled population.

    Unlike the modeling sample, this sample does NOT oversample positives.
    Its class distribution therefore approximates population prevalence.
    """

    logger.info("=" * 80)
    logger.info("EXTRACTING INDEPENDENT SPATIAL SAMPLE")
    logger.info("=" * 80)

    columns = [
        "pixel_id",
        "row",
        "col",
        "x",
        "y",
        TARGET,
        *FEATURES,
    ]

    column_sql = ", ".join(columns)

    query = f"""
        SELECT {column_sql}
        FROM (
            SELECT {column_sql}
            FROM pixel_features
            WHERE {TARGET} IS NOT NULL
        ) AS labelled_population

        USING SAMPLE reservoir({SPATIAL_SAMPLE_SIZE} ROWS)
        REPEATABLE ({RANDOM_STATE + 2})
    """

    sample = con.execute(query).df()

    if len(sample) != SPATIAL_SAMPLE_SIZE:
        raise RuntimeError(
            f"Spatial sample expected {SPATIAL_SAMPLE_SIZE}, "
            f"received {len(sample)}."
        )

    logger.info("Spatial sample shape: %s", sample.shape)

    logger.info(
        "Spatial sample prevalence: %.6f",
        sample[TARGET].mean(),
    )

    sample.to_parquet(
        SPATIAL_DIR / "spatial_sample.parquet",
        index=False,
    )

    return sample


# =============================================================================
# MORAN'S I
# =============================================================================

def calculate_morans_i(
    model,
    modeling_sample: pd.DataFrame,
    spatial_sample: pd.DataFrame,
) -> pd.DataFrame:

    """
    Calculate Moran's I using a separate population-representative sample.

    The OLS model is used to generate predictions for the independent
    spatial sample. Residuals are then assessed using a k-nearest-neighbor
    spatial weights matrix.
    """

    logger.info("=" * 80)
    logger.info("MORAN'S I: SPATIAL RESIDUAL AUTOCORRELATION")
    logger.info("=" * 80)

    # Reconstruct the training scaler using the modeling sample.
    scaler = StandardScaler()
    scaler.fit(modeling_sample[FEATURES])

    X_spatial = pd.DataFrame(
        scaler.transform(spatial_sample[FEATURES]),
        columns=FEATURES,
        index=spatial_sample.index,
    )

    X_spatial = sm.add_constant(
        X_spatial,
        has_constant="add",
    )

    predictions = model.predict(X_spatial)

    residuals = (
        spatial_sample[TARGET].to_numpy(dtype=float)
        - predictions
    )

    coordinates = spatial_sample[
        ["x", "y"]
    ].to_numpy(dtype=float)

    n = len(residuals)

    k = min(
        SPATIAL_K_NEIGHBORS,
        n - 1,
    )

    tree = cKDTree(coordinates)

    distances, neighbors = tree.query(
        coordinates,
        k=k + 1,
    )

    # The first neighbor is the point itself.
    neighbors = neighbors[:, 1:]
    distances = distances[:, 1:]

    rows = np.repeat(
        np.arange(n),
        k,
    )

    cols = neighbors.reshape(-1)

    # Binary row-standardized kNN weights.
    weights = csr_matrix(
        (
            np.ones(len(rows), dtype=np.float64),
            (rows, cols),
        ),
        shape=(n, n),
    )

    row_sums = np.asarray(
        weights.sum(axis=1)
    ).ravel()

    inverse_row_sums = np.divide(
        1.0,
        row_sums,
        out=np.zeros_like(row_sums),
        where=row_sums != 0,
    )

    weights = (
        csr_matrix(
            np.diag(inverse_row_sums)
        )
        @ weights
    )

    z = residuals - residuals.mean()

    denominator = np.sum(z ** 2)

    if denominator == 0:
        raise ValueError(
            "Residual variance is zero; Moran's I is undefined."
        )

    s0 = float(weights.sum())

    observed_i = (
        (n / s0)
        * (z @ (weights @ z))
        / denominator
    )

    expected_i = -1.0 / (n - 1)

    rng = np.random.default_rng(RANDOM_STATE)

    simulated = np.empty(
        MORAN_PERMUTATIONS,
        dtype=np.float64,
    )

    for i in range(MORAN_PERMUTATIONS):

        permuted = rng.permutation(z)

        simulated[i] = (
            (n / s0)
            * (permuted @ (weights @ permuted))
            / denominator
        )

    # Two-sided permutation test around the permutation mean.
    simulated_center = simulated.mean()

    p_value = (
        1
        + np.sum(
            np.abs(simulated - simulated_center)
            >= abs(observed_i - simulated_center)
        )
    ) / (MORAN_PERMUTATIONS + 1)

    result = pd.DataFrame([{
        "n": n,
        "k_neighbors": k,
        "morans_i": observed_i,
        "expected_i": expected_i,
        "permutation_mean": simulated_center,
        "permutation_pvalue": p_value,
        "permutations": MORAN_PERMUTATIONS,
        "mean_neighbor_distance_m": float(
            np.mean(distances)
        ),
    }])

    logger.info("\n%s", result.to_string(index=False))

    result.to_csv(
        SPATIAL_DIR / "morans_i.csv",
        index=False,
    )

    pd.DataFrame({
        "permuted_morans_i": simulated,
    }).to_csv(
        SPATIAL_DIR / "morans_i_permutations.csv",
        index=False,
    )

    return result


# =============================================================================
# OLS COEFFICIENT PLOT
# =============================================================================

def plot_ols_coefficients(
    coefficients: pd.DataFrame,
) -> None:

    plot_data = coefficients[
        coefficients["feature"] != "const"
    ].copy()

    plot_data = plot_data.sort_values(
        "coefficient",
    )

    fig, ax = plt.subplots(
        figsize=(11, 8),
    )

    ax.errorbar(
        plot_data["coefficient"],
        plot_data["feature"],
        xerr=[
            plot_data["coefficient"]
            - plot_data["ci_lower_hc3"],

            plot_data["ci_upper_hc3"]
            - plot_data["coefficient"],
        ],
        fmt="o",
        capsize=3,
    )

    ax.axvline(
        0,
        color="black",
        linestyle="--",
        linewidth=0.8,
    )

    ax.set_title(
        "Population-Weighted OLS Coefficients with HC3 95% CI"
    )

    ax.set_xlabel("Standardized coefficient")
    ax.set_ylabel("Feature")

    fig.tight_layout()

    fig.savefig(
        OLS_DIR / "ols_coefficients.png",
        dpi=170,
    )

    plt.close(fig)


# =============================================================================
# MAIN
# =============================================================================

def main():

    logger.info("=" * 80)
    logger.info("GEMS EXPLORATORY DATA ANALYSIS")
    logger.info("=" * 80)

    logger.info("Project root: %s", PROJECT_ROOT)

    con = connect_database()

    try:

        # 1. Full dataset information.
        dataset_summary = get_dataset_information(con)

        population_counts = get_population_class_counts(con)

        # 2. Full-data approximate feature statistics.
        feature_summary_statistics(con)

        # 3. Corrected stratified modeling sample.
        modeling_sample = extract_modeling_sample(con)

        # 4. Feature distributions.
        feature_distribution_analysis(modeling_sample)

        # 5. Linear and rank correlations.
        correlation_analysis(modeling_sample)

        # 6. Fault-conditioned feature analysis.
        fault_conditioned_analysis(modeling_sample)

        # 7. Population-weighted OLS and HC3 inference.
        ols_model, coefficients = fit_ols(
            modeling_sample,
            population_counts,
        )

        # 8. Multicollinearity.
        calculate_vif(modeling_sample)

        # 9. Residual diagnostics.
        residual_diagnostics(
            ols_model,
            modeling_sample,
        )

        # 10. Independent spatial sample.
        spatial_sample = extract_spatial_sample(con)

        # 11. Spatial residual autocorrelation.
        calculate_morans_i(
            ols_model,
            modeling_sample,
            spatial_sample,
        )

        # 12. OLS coefficient plot.
        plot_ols_coefficients(coefficients)

        logger.info("=" * 80)
        logger.info("EDA COMPLETE")
        logger.info("Outputs: %s", OUTPUT_ROOT)
        logger.info("=" * 80)

    finally:
        con.close()
        gc.collect()


if __name__ == "__main__":
    main()
