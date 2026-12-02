# GEMS Prize Challenge — Geothermal Fault Detection

> **Challenge:** Geologic Enhanced Mapping System (GEMS) Prize Challenge  
> **Objective:** Identify previously unmapped geological faults in the GeoDAWN region to support geothermal resource discovery.  
> **Submission format:** Single-band GeoTIFF containing pixel-wise fault confidence scores.  
> **Public leaderboard score:** 0.0137 (DW-Tversky)  
> **Submission coverage:** 100% of valid template pixels.

---

## 1. Project Overview

This project develops a geospatial machine learning pipeline for detecting geological faults using geophysical, magnetic, gravity, radiometric, and deformation-related features from the GeoDAWN study area.

The challenge is unusual because the available fault labels are incomplete and potentially inaccurate. The objective is not simply to reproduce known geological faults, but to identify structures that may correspond to previously unmapped faults.

The project investigates several approaches:

- Exploratory geospatial data analysis.
- Feature distribution and correlation analysis.
- Spatially blocked cross-validation.
- Classical machine learning and gradient-boosting models.
- Ensemble learning.
- HDBSCAN-based exploratory spatial analysis.
- Full-raster probability inference.
- GeoTIFF submission generation and validation.

The overall modeling philosophy prioritizes spatial generalization and geological plausibility rather than relying exclusively on conventional random-split classification performance.

## 2. Competition Background

The GEMS Prize Challenge uses geological fault information from the USGS and INGENIOUS projects.

The challenge organizers provide existing fault labels, but these labels are not necessarily exhaustive or perfectly aligned with the actual surface locations of faults.

The competition introduces a separate set of newly identified faults manually annotated by geological experts. These new faults are used for evaluation.

The competition has two prize rounds:

1. **Initial Prize Round:** Evaluation against a fixed private set of newly identified faults.
2. **Final Prize Round:** Expert review of participant predictions, followed by an updated fault-label set and rescoring.

This distinction is important: a model that reproduces existing labels accurately may not necessarily discover previously unmapped faults.

## 3. Dataset

### 3.1 Input data

The project uses three primary raster datasets:

| Dataset | Description |
|---|---|
| `gems-geodawn-numerical-features.tif` | Original geophysical numerical feature raster |
| `existing_faults.tif` | Existing geological fault labels |
| `example_submission.tif` | Submission template and valid-pixel mask |

A Parquet dataset was also generated for tabular model development and inference:

`pixel_features.parquet`

### 3.2 Raster specifications

| Property | Value |
|---|---|
| Coordinate reference system | EPSG:32611 |
| Projection | UTM Zone 11N |
| Raster width | 3,292 pixels |
| Raster height | 3,730 pixels |
| Resolution | 100 m |
| Original feature bands | 19 |
| Template dimensions | 3,730 × 3,292 |
| Submission data type | Float32 |
| Submission bands | 1 |

### 3.3 Feature descriptions

The model uses 19 numerical features.

| Feature | Variable |
|---|---|
| `feature_01` | Magnetic anomaly (`mag_anom`) |
| `feature_02` | Reduced-to-pole magnetic anomaly (`rtp`) |
| `feature_03` | Total magnetic intensity horizontal gradient (`tmi_hg`) |
| `feature_04` | Second invariant of the geodetic strain-rate tensor (`geod_2ndinv`) |
| `feature_05` | Isostatic gravity anomaly slope |
| `feature_06` | Total radiometric counts (`tc`) |
| `feature_07` | Geodetic shear strain rate |
| `feature_08` | Geodetic dilatation rate |
| `feature_09` | Total magnetic intensity vertical gradient |
| `feature_10` | Earthquake density (`deq_n100a15`) |
| `feature_11` | Isostatic gravity anomaly vertical gradient |
| `feature_12` | Detrended elevation |
| `feature_13` | Isostatic gravity anomaly |
| `feature_14` | Total magnetic intensity |
| `feature_15` | Depth to base of conductive surface |
| `feature_16` | Earthquake-related feature (`ieq_n100a15`) |
| `feature_17` | Surface conductivity |
| `feature_18` | Isostatic gravity anomaly horizontal gradient |
| `feature_19` | Detrended elevation slope |

### 3.4 Parquet dataset

The feature dataset contains:

- 5,165,840 total rows.
- 19 numerical feature columns.
- Pixel coordinates (`row`, `col`).
- Spatial coordinates (`x`, `y`).
- `pixel_id`.
- `existing_fault`.
- `label_known`.

The labelled subset contains:

| Class | Pixels |
|---|---:|
| Positive | 60,894 |
| Negative | 5,103,406 |
| Total labelled | 5,164,300 |

The positive prevalence is approximately 1.18%.

The remaining Parquet rows are unlabelled and should be distinguished from pixels with missing feature values.

## 4. Exploratory Data Analysis

The initial EDA examined feature distributions, correlations, class imbalance, and spatial structure.

### 4.1 Distribution analysis

Several features exhibit substantial skewness and heavy-tailed distributions.

| Feature | Skewness | Kurtosis |
|---|---:|---:|
| `feature_03` | 4.97 | 47.52 |
| `feature_09` | 1.93 | 56.94 |
| `feature_10` | 30.33 | 1021.57 |
| `feature_02` | 1.94 | 31.18 |
| `feature_14` | 1.26 | 18.58 |
| `feature_15` | 3.06 | 14.26 |
| `feature_16` | 2.26 | 7.43 |

These observations motivated testing transformation-based preprocessing for models sensitive to feature scale and distribution.

### 4.2 Feature correlations

Some notable relationships were identified:

| Feature pair | Pearson correlation | Spearman correlation |
|---|---:|---:|
| `feature_04` – `feature_07` | 0.9517 | — |
| `feature_10` – `feature_16` | 0.0792 | 0.8330 |
| `feature_01` – `feature_14` | 0.8031 | — |
| `feature_04` – `feature_10` | 0.0521 | 0.8103 |
| `feature_04` – `feature_16` | 0.6696 | — |
| `feature_02` – `feature_14` | 0.7445 | — |
| `feature_13` – `feature_15` | -0.5889 | — |
| `feature_12` – `feature_19` | 0.6125 | — |

The difference between Pearson and Spearman correlations for some feature pairs suggests nonlinear or monotonic relationships that should not be overlooked.

### 4.3 Spatial structure

A preliminary Moran's I analysis produced:

- Moran's I: 0.014457
- p-value: 0.015

This indicated statistically detectable but relatively weak spatial autocorrelation under the tested setup.

The result reinforced the need to evaluate spatial generalization explicitly rather than relying on conventional random cross-validation.

## 5. Spatial Validation

### 5.1 SpatialRowBlockedKFold

A custom row-based spatial cross-validation strategy was implemented.

Instead of randomly distributing pixels across folds, the raster was divided into spatially distinct row regions.

A 10-row buffer was applied between training and validation regions.

At 100 m resolution, this corresponds to a 1 km buffer.

The purpose was to reduce spatial leakage and evaluate the ability of models to generalize to geographically separated regions.

The spatial folds tracked:

- Fold identifier.
- Training rows.
- Testing rows.
- Test start and end rows.
- Buffer start and end rows.

### 5.2 Validation findings

Spatial validation revealed substantial difficulty generalizing across geographic regions.

Approximate average precision results:

| Model | Mean AP |
|---|---:|
| CatBoost | 0.0231 |
| LightGBM | 0.0227 |
| XGBoost | 0.0219 |

These results were substantially affected by the spatial nature of the task and the rarity of positive pixels.

The results should not be interpreted as direct estimates of the final competition metric because average precision and distance-weighted Tversky measure different aspects of performance.

## 6. Modeling

### 6.1 Model families

The benchmark included:

- Logistic Regression
- Ridge-regularized Logistic Regression
- Random Forest
- Extra Trees
- AdaBoost
- XGBoost
- LightGBM
- CatBoost
- Soft Voting Ensemble

The objective was to compare linear, bagging, boosting, and ensemble approaches.

### 6.2 Preprocessing

Different preprocessing strategies were used according to model family.

**Linear models**

The preprocessing pipeline included:

1. QuantileTransformer
2. RobustScaler

The QuantileTransformer configuration was:

- `n_quantiles=1000`
- `output_distribution="normal"`
- `subsample=100000`
- `random_state=42`

RobustScaler was included to reduce sensitivity to extreme values.

**Tree-based models**

Quantile transformation was tested for Random Forest, Extra Trees, and AdaBoost.

The gradient-boosting models used their native feature representation without the same transformation pipeline.

### 6.3 Gradient-boosting configuration

**XGBoost**

- 400 estimators
- Maximum depth: 6
- Learning rate: 0.05
- Subsample: 0.8
- Column sampling: 0.8
- Minimum child weight: 5
- L1 regularization: 0.1
- L2 regularization: 2
- Histogram-based tree construction
- Binary logistic objective
- PR-AUC evaluation metric

**LightGBM**

- 400 estimators
- Learning rate: 0.05
- 31 leaves
- Minimum child samples: 30
- Subsample: 0.8
- Column sampling: 0.8
- L1 regularization: 0.1
- L2 regularization: 2
- Class balancing enabled

**CatBoost**

- 400 iterations
- Depth: 6
- Learning rate: 0.05
- Logloss objective
- PRAUC evaluation metric
- Automatic class weighting: Balanced
- L2 leaf regularization: 5

Random seeds were fixed where applicable for reproducibility.

## 7. Final Training Dataset

The final training procedure retained all positive examples and sampled negatives at a 10:1 negative-to-positive ratio.

| Class | Samples |
|---|---:|
| Positive | 60,894 |
| Negative | 608,940 |
| Total | 669,834 |

Final training matrix:

- Shape: `(669834, 19)`
- Data type: Float32
- Target data type: Int8
- Training prevalence: approximately 9.09%

This was a case-control sampling strategy intended to reduce the computational burden of training on the full raster.

Importantly, the resulting training prevalence differs from the original labelled-data prevalence. The predicted probabilities therefore should not automatically be interpreted as calibrated population probabilities.

## 8. Final Ensemble

The final inference models were:

- XGBoost
- LightGBM
- CatBoost

An equal-weight soft probability ensemble was used.

For pixel \(i\):

\[
\hat{p}_i =
\frac{
p_{i,\mathrm{XGB}}+
p_{i,\mathrm{LGBM}}+
p_{i,\mathrm{CatBoost}}
}{3}
\]

The ensemble was intended to combine complementary gradient-boosting predictions.

## 9. Exploratory Clustering

HDBSCAN was explored as an additional unsupervised approach to investigate spatial structure and potentially identify patterns not fully represented by existing labels.

The broader motivation was to investigate whether geological structures could be identified through feature-space density and spatial organization rather than relying entirely on supervised labels.

The clustering experiments should be treated as exploratory rather than as a demonstrated improvement to the final submission.

Detailed cluster configurations and quantitative comparisons should be added when the experiment logs are consolidated.

## 10. Full-Raster Inference

Inference was performed using the Parquet feature dataset rather than attempting to read Parquet as a raster.

DuckDB was used to retrieve feature rows, while Rasterio handled raster reading and writing.

The inference process:

1. Opened the submission template.
2. Identified valid template pixels.
3. Retrieved corresponding Parquet features.
4. Applied the final ensemble.
5. Wrote predictions to the corresponding raster coordinates.
6. Preserved the template's spatial reference and dimensions.

The inference output was:

`GEMS_final_submission.tif`

### 10.1 Coverage gap

The initial inference produced:

| Metric | Count |
|---|---:|
| Valid template pixels | 5,167,373 |
| Predicted pixels | 5,164,300 |
| Missing predictions | 3,073 |

The missing predictions were addressed through a global median fallback.

### 10.2 Prediction imputation

The available predictions were sorted and their weighted median calculated.

The median was assigned to valid template pixels without a model prediction.

This preserved the existing model predictions while filling the remaining raster gaps.

**Important limitation:** This fallback was not a spatial interpolation method and did not use neighboring feature values or geological continuity. It assigned the same fallback confidence to all missing pixels.

The imputed pixels must therefore be distinguished from genuine model predictions in any subsequent analysis.

## 11. Submission Construction

The final output was a single-band Float32 GeoTIFF.

The submission preserved:

- EPSG:32611 coordinate reference system.
- 100 m spatial resolution.
- Original raster dimensions.
- Template spatial extent.
- Single prediction band.
- NaN nodata outside the valid template.
- Confidence scores between 0 and 1.

Compression used DEFLATE with floating-point predictor support.

### 11.1 Final validation

The final submission validation reported:

| Validation | Result |
|---|---:|
| Expected valid pixels | 5,167,373 |
| Predicted valid pixels | 5,167,373 |
| Coverage | 100.000000% |
| Remaining missing predictions | 0 |

The final raster passed the coverage validation.

## 12. Competition Results

**Public leaderboard DW-Tversky score: 0.0137**

The result was substantially below our expectations.

It is important to distinguish submission validity from predictive quality: complete raster coverage does not imply good geological fault detection.

The final score suggests that the approach did not sufficiently identify the newly annotated fault structures under the competition's evaluation metric.

## 13. Evaluation Metric: Distance-Weighted Tversky

The competition evaluates predictions using a distance-weighted Tversky index.

The metric uses:

- \(\alpha = 0.2\)
- \(\beta = 0.8\)
- Distance support \(R = 300\) m
- Raster resolution: 100 m

The metric rewards predictions near ground-truth fault pixels using a triangular distance kernel.

\[
k(d)=\max\left(1-\frac{d}{R},0\right)
\]

The distance-weighted Tversky index is:

\[
DTI =
\frac{TP_w}
{TP_w+\alpha FP_w+\beta FN_w+\epsilon}
\]

The higher false-negative coefficient means missed faults are penalized more heavily than false positives, although diffuse predictions can still accumulate a substantial false-positive penalty.

This metric differs from ordinary pixel-wise classification metrics such as accuracy, ROC-AUC, and average precision.

A model can achieve reasonable classification metrics while performing poorly under distance-weighted spatial fault detection.

## 14. Limitations and Lessons Learned

### 14.1 Incomplete supervision

The existing fault labels are not a complete representation of geological faults.

A supervised model trained on these labels may learn to reproduce known faults rather than discover new ones.

### 14.2 Spatial generalization

Spatial validation revealed weak performance across geographically separated regions.

This suggests that the learned relationships may be location-dependent.

### 14.3 Metric mismatch

The modeling process emphasized classification-oriented evaluation, particularly average precision.

The actual competition objective rewards distance-aware spatial detection.

Future experiments should directly optimize or approximate the competition metric.

### 14.4 Negative sampling

The final training set used a 10:1 negative-to-positive sampling ratio.

This changed the class prevalence substantially and may affect probability calibration and the spatial distribution of predictions.

### 14.5 Median imputation

The global median fallback guaranteed complete coverage but introduced spatially uniform predictions in missing regions.

It should not be considered a geological interpolation method.

### 14.6 Geological continuity

Pixel-wise classification does not explicitly model the continuity, orientation, or geometry of fault structures.

Future approaches should investigate spatially coherent prediction methods.

## 15. Future Work — Preparation for the Next Round

The following directions are candidates for further investigation, not completed improvements.

### A. Metric-aligned validation

- Implement the official DW-Tversky calculation locally.
- Reproduce the 300 m triangular distance weighting.
- Evaluate predictions using spatially separated validation regions.
- Compare model configurations using the actual competition metric.

### B. Spatial modeling

- Investigate spatial smoothing and neighborhood-based feature engineering.
- Explore connected-component analysis.
- Investigate orientation-aware geological structure detection.
- Evaluate spatial segmentation models where computationally feasible.

### C. Weak and incomplete supervision

- Investigate positive-unlabelled learning.
- Explore alternative treatment of potentially inaccurate existing fault labels.
- Separate confirmed negatives from unlabelled areas.
- Investigate pseudo-labeling with spatial consistency constraints.

### D. Unsupervised and density-based approaches

- Continue HDBSCAN experiments.
- Investigate anomaly detection in geophysical feature space.
- Compare clustering outputs against known geological structures.
- Evaluate whether unsupervised candidates provide useful signals beyond supervised models.

### E. Model calibration and probability surfaces

- Evaluate probability calibration after negative sampling.
- Compare class-weighted and sampled-negative training.
- Investigate spatially adaptive confidence thresholds.
- Analyze the trade-off between fault recall and false-positive accumulation.

### F. Geological interpretation

- Compare high-confidence predictions with known fault orientations.
- Investigate agreement across magnetic, gravity, deformation, and conductivity features.
- Identify spatial regions where multiple independent geophysical indicators support fault hypotheses.

## 16. Reproducibility and Environment

The experiments were conducted primarily in Google Colab using Google Drive for dataset and output storage.

Core libraries and tools included:

- Python
- NumPy
- Pandas
- Polars
- DuckDB
- Rasterio
- scikit-learn
- XGBoost
- LightGBM
- CatBoost
- HDBSCAN
- Matplotlib
- MLflow

The project used fixed random seeds where applicable.

The final submission artifact was stored at:

`/content/drive/MyDrive/outputs/GEMS_final_submission.tif`

Original data and intermediate artifacts were stored in Google Drive.

Exact package versions, notebook checkpoints, experiment identifiers, and complete model artifacts should be archived alongside the project before the next competition round.

---

## 17. Final Remarks

The GEMS challenge demonstrated the difficulty of geological fault discovery under incomplete supervision and spatial distribution shift.

The project successfully established a complete geospatial machine learning workflow, from raster preprocessing and spatial validation to ensemble inference and GeoTIFF submission generation.

However, the public score of 0.0137 exposed a significant gap between conventional pixel-wise classification and the actual objective of distance-aware fault discovery.

The next phase should focus on metric-aligned validation, spatially coherent prediction, incomplete-label learning, and geological interpretability.

**The objective for the next round is not merely to predict known fault pixels more accurately. It is to identify plausible, previously unmapped geological structures that can withstand spatial validation and expert review.**
