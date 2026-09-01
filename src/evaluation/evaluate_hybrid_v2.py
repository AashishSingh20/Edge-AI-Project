import os
import sys

import numpy as np
import pandas as pd


# ================================================================
# Project path setup
# ================================================================

PROJECT_ROOT = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        "..",
        "..",
    )
)

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


# ================================================================
# Project imports
# ================================================================

from src.anomaly_detection.anomaly_detector import (
    analyze_sensor_anomalies,
)

from src.reliability.reliability_score import (
    calculate_fixed_reliability,
    calculate_adaptive_reliability,
)


# ================================================================
# Configuration
# ================================================================

REFERENCE_FILE = (
    "data/processed/weather_cleaned.csv"
)

FAULTED_SENSOR_FILE = (
    "data/processed/weather_with_anomalies.csv"
)

FEATURES = [
    "temperature_c",
    "dew_point_c",
    "relative_humidity",
    "wind_speed_kmh",
    "sea_level_pressure_hpa",
]


# ================================================================
# Existing Edge-AI detector configuration
# ================================================================

WINDOW_SIZE = 10

MIN_NORMALIZED_CHANGE = 1.0

MIN_R_SQUARED = 0.20


# ================================================================
# Existing adaptive reliability configuration
# ================================================================

ALPHA = 0.10

MIN_WEIGHT = 0.20

MAX_WEIGHT = 1.00


# ================================================================
# Load datasets
# ================================================================

def load_data():
    print("=" * 75)
    print("ADAPTIVE ROBUST HYBRID V2")
    print("=" * 75)

    print("\n[1/2] Loading datasets...")

    reference = pd.read_csv(
        os.path.join(
            PROJECT_ROOT,
            REFERENCE_FILE,
        )
    )

    sensor_data = pd.read_csv(
        os.path.join(
            PROJECT_ROOT,
            FAULTED_SENSOR_FILE,
        ),
        low_memory=False,
    )

    # ------------------------------------------------------------
    # Prepare timestamps
    # ------------------------------------------------------------

    reference["timestamp"] = pd.to_datetime(
        reference["timestamp"],
        errors="raise",
    )

    sensor_data["timestamp"] = pd.to_datetime(
        sensor_data["timestamp"],
        errors="raise",
    )

    # ------------------------------------------------------------
    # Basic validation
    # ------------------------------------------------------------

    required_sensor_columns = {
        "timestamp",
        "sensor_id",
        *FEATURES,
    }

    missing_columns = (
        required_sensor_columns
        - set(sensor_data.columns)
    )

    if missing_columns:
        raise ValueError(
            "Missing required sensor columns: "
            f"{sorted(missing_columns)}"
        )

    required_reference_columns = {
        "timestamp",
        *FEATURES,
    }

    missing_reference_columns = (
        required_reference_columns
        - set(reference.columns)
    )

    if missing_reference_columns:
        raise ValueError(
            "Missing required reference columns: "
            f"{sorted(missing_reference_columns)}"
        )

    print(
        "Reference shape:",
        reference.shape,
    )

    print(
        "Sensor data shape:",
        sensor_data.shape,
    )

    print(
        "Number of sensors:",
        sensor_data["sensor_id"].nunique(),
    )

    print(
        "Reference timestamps:",
        reference["timestamp"].nunique(),
    )

    # ------------------------------------------------------------
    # Calculate the project's established fixed reliability
    # ------------------------------------------------------------

    sensor_data = calculate_fixed_reliability(
        sensor_data
    )

    print("\nFixed reliability calculated successfully.")

    print(
        "Reliability weight range:",
        round(
            float(
                sensor_data[
                    "reliability_weight"
                ].min()
            ),
            4,
        ),
        "to",
        round(
            float(
                sensor_data[
                    "reliability_weight"
                ].max()
            ),
            4,
        ),
    )

    print("\nDataset validation successful.")

    return reference, sensor_data


# ================================================================
# Median consensus aggregation
# ================================================================

def calculate_median_aggregation(
    sensor_data: pd.DataFrame,
) -> pd.DataFrame:
    """
    Calculate the median across available sensors
    for each timestamp and feature.

    The median is used as the robust consensus reference
    for Hybrid V2.
    """

    result = pd.DataFrame(
        {
            "timestamp": sorted(
                sensor_data[
                    "timestamp"
                ].unique()
            )
        }
    )

    for feature in FEATURES:

        aggregated = (
            sensor_data
            .groupby("timestamp")[feature]
            .median()
            .rename(
                f"{feature}_median"
            )
            .reset_index()
        )

        result = result.merge(
            aggregated,
            on="timestamp",
            how="left",
            validate="one_to_one",
        )

    return result

# ================================================================
# Simple mean aggregation
# ================================================================

def calculate_mean_aggregation(
    sensor_data: pd.DataFrame,
) -> pd.DataFrame:
    """
    Calculate conventional arithmetic mean across
    available sensor readings.
    """

    result = pd.DataFrame(
        {
            "timestamp": sorted(
                sensor_data[
                    "timestamp"
                ].unique()
            )
        }
    )

    for feature in FEATURES:

        aggregated = (
            sensor_data
            .groupby("timestamp")[feature]
            .mean()
            .rename(
                f"{feature}_mean"
            )
            .reset_index()
        )

        result = result.merge(
            aggregated,
            on="timestamp",
            how="left",
            validate="one_to_one",
        )

    return result

# ================================================================
# Fixed reliability aggregation
# ================================================================

def calculate_fixed_reliability_aggregation(
    sensor_data: pd.DataFrame,
) -> pd.DataFrame:
    """
    Calculate the project's established fixed
    reliability-weighted aggregation.
    """

    result = pd.DataFrame(
        {
            "timestamp": sorted(
                sensor_data[
                    "timestamp"
                ].unique()
            )
        }
    )

    for feature in FEATURES:

        weighted_value = (
            sensor_data[feature]
            .fillna(0.0)
            * sensor_data[
                "reliability_weight"
            ]
        )

        effective_weight = (
            sensor_data[
                "reliability_weight"
            ]
            .where(
                sensor_data[
                    feature
                ].notna(),
                0.0,
            )
        )

        weighted_sum = (
            weighted_value
            .groupby(
                sensor_data[
                    "timestamp"
                ]
            )
            .sum()
        )

        weight_sum = (
            effective_weight
            .groupby(
                sensor_data[
                    "timestamp"
                ]
            )
            .sum()
        )

        aggregated = (
            weighted_sum
            .div(weight_sum)
            .replace(
                [
                    np.inf,
                    -np.inf,
                ],
                np.nan,
            )
            .rename(
                f"{feature}_fixed"
            )
            .reset_index()
        )

        result = result.merge(
            aggregated,
            on="timestamp",
            how="left",
            validate="one_to_one",
        )

    return result

# ================================================================
# Hybrid V2 evaluation
# ================================================================

def evaluate_all_methods(
    reference: pd.DataFrame,
    sensor_data: pd.DataFrame,
    median_aggregation: pd.DataFrame,
    hybrid_v2_aggregation: pd.DataFrame,
) -> pd.DataFrame:
    """
    Compare the established aggregation baselines with
    the new Hybrid V2 method.

    Methods:

        simple_mean
        median
        fixed_reliability
        adaptive_resilient
        hybrid_v2
    """

    print(
        "\n"
        + "=" * 75
    )

    print(
        "HYBRID V2 EVALUATION"
    )

    print(
        "=" * 75
    )

    # ------------------------------------------------------------
    # Calculate baseline aggregations
    # ------------------------------------------------------------

    print(
        "\nCalculating simple mean..."
    )

    mean_aggregation = (
        calculate_mean_aggregation(
            sensor_data
        )
    )

    print(
        "Simple mean calculated."
    )

    print(
        "\nCalculating fixed reliability aggregation..."
    )

    fixed_aggregation = (
        calculate_fixed_reliability_aggregation(
            sensor_data
        )
    )

    print(
        "Fixed reliability aggregation calculated."
    )

    # ------------------------------------------------------------
    # Load existing validated adaptive aggregation
    # ------------------------------------------------------------

    adaptive_file = os.path.join(
        PROJECT_ROOT,
        "results",
        "edge_ai_aggregated_output.csv",
    )

    if not os.path.exists(
        adaptive_file
    ):
        raise FileNotFoundError(
            "Existing adaptive aggregation output "
            "was not found:\n"
            f"{adaptive_file}"
        )

    adaptive = pd.read_csv(
        adaptive_file,
        low_memory=False,
    )

    adaptive["timestamp"] = pd.to_datetime(
        adaptive["timestamp"],
        errors="raise",
    )

    print(
        "\nExisting adaptive aggregation loaded."
    )

    print(
        "Adaptive aggregation shape:",
        adaptive.shape,
    )

    expected_adaptive_columns = [
        "timestamp",
    ] + [
        f"{feature}_resilient"
        for feature in FEATURES
    ]

    missing_adaptive_columns = [
        column
        for column in expected_adaptive_columns
        if column not in adaptive.columns
    ]

    if missing_adaptive_columns:
        raise ValueError(
            "Existing adaptive aggregation is missing "
            "required columns: "
            f"{missing_adaptive_columns}"
        )

    # ------------------------------------------------------------
    # Prepare reference
    # ------------------------------------------------------------

    comparison = reference[
        [
            "timestamp",
            *FEATURES,
        ]
    ].copy()

    # ------------------------------------------------------------
    # Merge simple mean
    # ------------------------------------------------------------

    comparison = comparison.merge(
        mean_aggregation,
        on="timestamp",
        how="inner",
        validate="one_to_one",
    )

    # ------------------------------------------------------------
    # Merge median
    # ------------------------------------------------------------

    comparison = comparison.merge(
        median_aggregation,
        on="timestamp",
        how="inner",
        validate="one_to_one",
    )

    # ------------------------------------------------------------
    # Merge fixed reliability
    # ------------------------------------------------------------

    comparison = comparison.merge(
        fixed_aggregation,
        on="timestamp",
        how="inner",
        validate="one_to_one",
    )

    # ------------------------------------------------------------
    # Merge existing adaptive aggregation
    #
    # The validated adaptive pipeline saves resilient outputs using
    # the naming convention: <feature>_resilient.
    #
    # Map those columns to the evaluation name <feature>_adaptive.
    # ------------------------------------------------------------

    adaptive_columns = [
        "timestamp",
    ] + [
        f"{feature}_resilient"
        for feature in FEATURES
    ]

    adaptive_selected = adaptive[
        adaptive_columns
    ].copy()

    adaptive_selected = adaptive_selected.rename(
        columns={
            f"{feature}_resilient":
                f"{feature}_adaptive"
            for feature in FEATURES
        }
    )

    comparison = comparison.merge(
        adaptive_selected,
        on="timestamp",
        how="inner",
        validate="one_to_one",
    )

    # ------------------------------------------------------------
    # Merge Hybrid V2
    # ------------------------------------------------------------

    hybrid_columns = [
        "timestamp",
        *FEATURES,
    ]

    hybrid_selected = (
        hybrid_v2_aggregation[
            hybrid_columns
        ]
        .copy()
        .rename(
            columns={
                feature:
                    f"{feature}_hybrid_v2"
                for feature in FEATURES
            }
        )
    )

    comparison = comparison.merge(
        hybrid_selected,
        on="timestamp",
        how="inner",
        validate="one_to_one",
    )

    # ------------------------------------------------------------
    # Timestamp validation
    # ------------------------------------------------------------

    print(
        "\nMatched timestamps:",
        len(comparison),
    )

    if len(comparison) != len(reference):
        raise ValueError(
            "Timestamp alignment failed. "
            f"Reference has {len(reference)} rows, "
            f"comparison has {len(comparison)} rows."
        )

    # ------------------------------------------------------------
    # Calculate metrics
    # ------------------------------------------------------------

    results = []

    for feature in FEATURES:

        reference_values = comparison[
            feature
        ]

        methods = {
            "simple_mean": comparison[
                f"{feature}_mean"
            ],

            "median": comparison[
                f"{feature}_median"
            ],

            "fixed_reliability": comparison[
                f"{feature}_fixed"
            ],

            "adaptive_resilient": comparison[
                f"{feature}_adaptive"
            ],

            "hybrid_v2": comparison[
                f"{feature}_hybrid_v2"
            ],
        }

        for method, prediction in methods.items():

            metrics = calculate_metrics(
                reference_values,
                prediction,
            )

            results.append(
                {
                    "feature": feature,
                    "method": method,
                    "mae": metrics[
                        "mae"
                    ],
                    "rmse": metrics[
                        "rmse"
                    ],
                    "r_squared": metrics[
                        "r_squared"
                    ],
                    "valid_records": metrics[
                        "valid_records"
                    ],
                }
            )

    results_df = pd.DataFrame(
        results
    )

    # ------------------------------------------------------------
    # Save results
    # ------------------------------------------------------------

    output_file = os.path.join(
        PROJECT_ROOT,
        "results",
        "hybrid_v2_evaluation.csv",
    )

    os.makedirs(
        os.path.dirname(
            output_file
        ),
        exist_ok=True,
    )

    results_df.to_csv(
        output_file,
        index=False,
    )

    # ------------------------------------------------------------
    # Display feature-level results
    # ------------------------------------------------------------

    print(
        "\n"
        + "=" * 75
    )

    print(
        "HYBRID V2 — FEATURE RESULTS"
    )

    print(
        "=" * 75
    )

    print(
        results_df.to_string(
            index=False
        )
    )

    # ------------------------------------------------------------
    # Overall method comparison
    # ------------------------------------------------------------

    overall = (
        results_df
        .groupby("method")
        .agg(
            mean_mae=(
                "mae",
                "mean",
            ),
            mean_rmse=(
                "rmse",
                "mean",
            ),
            mean_r_squared=(
                "r_squared",
                "mean",
            ),
        )
        .reset_index()
    )

    # ------------------------------------------------------------
    # Sort by MAE
    # ------------------------------------------------------------

    overall = overall.sort_values(
        "mean_mae",
        ascending=True,
    )

    print(
        "\n"
        + "=" * 75
    )

    print(
        "OVERALL METHOD COMPARISON"
    )

    print(
        "=" * 75
    )

    print(
        overall.to_string(
            index=False
        )
    )

    # ------------------------------------------------------------
    # Save overall comparison
    # ------------------------------------------------------------

    overall_file = os.path.join(
        PROJECT_ROOT,
        "results",
        "hybrid_v2_method_comparison.csv",
    )

    overall.to_csv(
        overall_file,
        index=False,
    )

    # ------------------------------------------------------------
    # Determine best method per metric
    # ------------------------------------------------------------

    best_mae = overall.loc[
        overall["mean_mae"].idxmin()
    ]

    best_rmse = overall.loc[
        overall["mean_rmse"].idxmin()
    ]

    best_r2 = overall.loc[
        overall["mean_r_squared"].idxmax()
    ]

    print(
        "\nBest mean MAE:",
        best_mae["method"],
    )

    print(
        "Best mean RMSE:",
        best_rmse["method"],
    )

    print(
        "Best mean R²:",
        best_r2["method"],
    )

    print(
        "\nEvaluation files saved:"
    )

    print(
        output_file
    )

    print(
        overall_file
    )

    return results_df, overall


# ================================================================
# Sensor deviation from median consensus
# ================================================================

def calculate_sensor_deviations(
    sensor_data: pd.DataFrame,
    median_aggregation: pd.DataFrame,
) -> pd.DataFrame:
    """
    Calculate each sensor's absolute deviation from the
    per-timestamp median consensus.

    Deviation is calculated independently for each feature.
    """

    result = sensor_data[
        [
            "timestamp",
            "sensor_id",
            *FEATURES,
        ]
    ].copy()

    result = result.merge(
        median_aggregation,
        on="timestamp",
        how="left",
        validate="many_to_one",
    )

    for feature in FEATURES:

        median_column = (
            f"{feature}_median"
        )

        deviation_column = (
            f"{feature}_deviation"
        )

        result[deviation_column] = (
            result[feature]
            - result[median_column]
        ).abs()

    return result


# ================================================================
# Robust deviation normalization
# ================================================================

def normalize_sensor_deviations(
    sensor_deviations: pd.DataFrame,
) -> pd.DataFrame:
    """
    Normalize sensor deviations using a robust MAD-based scale.

    A separate scale is calculated for each feature.
    """

    result = sensor_deviations.copy()

    for feature in FEATURES:

        deviation_column = (
            f"{feature}_deviation"
        )

        normalized_column = (
            f"{feature}_normalized_deviation"
        )

        deviation = result[
            deviation_column
        ]

        median_deviation = (
            deviation.median(
                skipna=True
            )
        )

        mad = (
            (deviation - median_deviation)
            .abs()
            .median(
                skipna=True
            )
        )

        # Prevent division by zero for features
        # with no measurable deviation variation.
        scale = max(
            float(mad),
            1e-12,
        )

        result[
            normalized_column
        ] = deviation / scale

        print(
            f"{feature}: "
            f"MAD={mad:.6f}, "
            f"scale={scale:.6f}"
        )

    return result


# ================================================================
# Deviation-based confidence
# ================================================================

def calculate_deviation_confidence(
    normalized_deviations: pd.DataFrame,
) -> pd.DataFrame:
    """
    Convert normalized sensor deviations into confidence values.

    Confidence decreases smoothly as a sensor moves farther
    from the median consensus.

    Formula:

        confidence = 1 / (1 + normalized_deviation)
    """

    result = normalized_deviations.copy()

    for feature in FEATURES:

        normalized_column = (
            f"{feature}_normalized_deviation"
        )

        confidence_column = (
            f"{feature}_deviation_confidence"
        )

        normalized_deviation = (
            result[normalized_column]
        )

        result[confidence_column] = (
            1.0
            / (
                1.0
                + normalized_deviation
            )
        )

    return result


# ================================================================
# Existing Edge-AI adaptive reliability
# ================================================================

def calculate_adaptive_weights(
    sensor_data: pd.DataFrame,
) -> pd.DataFrame:
    """
    Run the existing Edge-AI detector and convert observable
    drift evidence into feature-specific adaptive weights.

    Ground-truth fault labels are not used.

    Vectorized sensor/timestamp matching is used to avoid
    repeatedly scanning the complete sensor dataset.
    """

    result = sensor_data.copy()

    print(
        "\nRunning existing Edge-AI detector..."
    )

    detection_data = analyze_sensor_anomalies(
        result,
        features=FEATURES,
        window_size=WINDOW_SIZE,
        min_normalized_change=MIN_NORMALIZED_CHANGE,
        min_r_squared=MIN_R_SQUARED,
    )

    # ------------------------------------------------------------
    # No detection records
    # ------------------------------------------------------------

    if detection_data.empty:

        print(
            "Detection records: 0"
        )

        for feature in FEATURES:

            result[
                f"{feature}_adaptive_weight"
            ] = 1.0

        return result

    # ------------------------------------------------------------
    # Keep only observable drift detections
    # ------------------------------------------------------------

    detected_mask = (
        detection_data[
            "observable_drift_detected"
        ]
        .fillna(False)
        .astype(bool)
    )

    detected = detection_data[
        detected_mask
    ].copy()

    print(
        "Detection records:",
        len(detection_data),
    )

    print(
        "Observable drift detections:",
        len(detected),
    )

    # ------------------------------------------------------------
    # Prepare feature-specific adaptive weights
    # ------------------------------------------------------------

    adaptive_weight_columns = []

    for feature in FEATURES:

        weight_column = (
            f"{feature}_adaptive_weight"
        )

        adaptive_weight_columns.append(
            weight_column
        )

        # Start every observation with full
        # adaptive reliability.
        result[
            weight_column
        ] = 1.0

        # --------------------------------------------------------
        # Only detections for this feature
        # --------------------------------------------------------

        feature_detections = detected[
            detected["feature"] == feature
        ][
            [
                "sensor_id",
                "timestamp",
                "normalized_change",
            ]
        ].copy()

        if feature_detections.empty:
            continue

        feature_detections["timestamp"] = (
            pd.to_datetime(
                feature_detections["timestamp"]
            )
        )

        # --------------------------------------------------------
        # Convert detector severity to adaptive reliability
        # --------------------------------------------------------

        feature_detections[
            "adaptive_reliability_weight"
        ] = (
            feature_detections[
                "normalized_change"
            ]
            .apply(
                lambda severity:
                    calculate_adaptive_reliability(
                        severity=float(severity),
                        alpha=ALPHA,
                        min_weight=MIN_WEIGHT,
                        max_weight=MAX_WEIGHT,
                    )
            )
        )

        # --------------------------------------------------------
        # Remove duplicate sensor/timestamp keys.
        #
        # Preserve the established behavior:
        # use the last detection when duplicates exist.
        # --------------------------------------------------------

        feature_detections = (
            feature_detections
            .drop_duplicates(
                subset=[
                    "sensor_id",
                    "timestamp",
                ],
                keep="last",
            )
        )

        # --------------------------------------------------------
        # Create sensor + timestamp lookup
        # --------------------------------------------------------

        feature_lookup = (
            feature_detections
            .set_index(
                [
                    "sensor_id",
                    "timestamp",
                ]
            )[
                "adaptive_reliability_weight"
            ]
        )

        # --------------------------------------------------------
        # Create matching index for sensor data
        # --------------------------------------------------------

        result_index = (
            pd.MultiIndex.from_arrays(
                [
                    result["sensor_id"],
                    result["timestamp"],
                ],
                names=[
                    "sensor_id",
                    "timestamp",
                ],
            )
        )

        # --------------------------------------------------------
        # Match detected weights to sensor observations
        # --------------------------------------------------------

        matched_weights = (
            feature_lookup
            .reindex(result_index)
            .to_numpy()
        )

        matched_mask = pd.notna(
            matched_weights
        )

        result.loc[
            matched_mask,
            weight_column
        ] = matched_weights[
            matched_mask
        ]

    # ------------------------------------------------------------
    # Count observations receiving adaptive weighting
    # ------------------------------------------------------------

    adaptive_mask = (
        result[
            adaptive_weight_columns
        ]
        .lt(1.0)
        .any(axis=1)
    )

    print(
        "Records receiving adaptive weighting:",
        int(
            adaptive_mask.sum()
        ),
    )

    # ------------------------------------------------------------
    # Show feature-specific weight ranges
    # ------------------------------------------------------------

    print(
        "\nAdaptive weighting completed."
    )

    for feature in FEATURES:

        weight_column = (
            f"{feature}_adaptive_weight"
        )

        print(
            f"  {feature}: "
            f"{result[weight_column].min():.6f}"
            " to "
            f"{result[weight_column].max():.6f}"
        )

    return result

# ================================================================
# Final Hybrid V2 weight calculation
# ================================================================

def calculate_hybrid_v2_weights(
    sensor_data: pd.DataFrame,
    adaptive_weights: pd.DataFrame,
    deviation_confidence: pd.DataFrame,
) -> pd.DataFrame:
    """
    Combine the three reliability signals used by Hybrid V2:

        final_weight =
            fixed_reliability
            * adaptive_reliability
            * deviation_confidence

    Alignment is performed explicitly using sensor_id + timestamp.

    If a feature value is unavailable for a sensor, that feature
    receives a final weight of zero so the missing observation does
    not participate in aggregation.
    """

    # ------------------------------------------------------------
    # Base sensor observations
    # ------------------------------------------------------------

    result = sensor_data[
        [
            "timestamp",
            "sensor_id",
            "reliability_weight",
            *FEATURES,
        ]
    ].copy()

    # ------------------------------------------------------------
    # Select adaptive-weight columns
    # ------------------------------------------------------------

    adaptive_columns = [
        "sensor_id",
        "timestamp",
    ] + [
        f"{feature}_adaptive_weight"
        for feature in FEATURES
    ]

    adaptive_selected = adaptive_weights[
        adaptive_columns
    ].copy()

    # ------------------------------------------------------------
    # Select deviation-confidence columns
    # ------------------------------------------------------------

    confidence_columns = [
        "timestamp",
        "sensor_id",
    ] + [
        f"{feature}_deviation_confidence"
        for feature in FEATURES
    ]

    confidence_selected = deviation_confidence[
        confidence_columns
    ].copy()

    # ------------------------------------------------------------
    # Merge adaptive weights
    # ------------------------------------------------------------

    result = result.merge(
        adaptive_selected,
        on=[
            "sensor_id",
            "timestamp",
        ],
        how="left",
        validate="one_to_one",
    )

    # ------------------------------------------------------------
    # Verify adaptive alignment
    # ------------------------------------------------------------

    adaptive_weight_columns = [
        f"{feature}_adaptive_weight"
        for feature in FEATURES
    ]

    adaptive_missing = (
        result[
            adaptive_weight_columns
        ]
        .isna()
        .sum()
        .sum()
    )

    if adaptive_missing > 0:
        raise ValueError(
            "Adaptive weights failed to align with "
            "sensor observations: "
            f"{adaptive_missing} missing values"
        )

    # ------------------------------------------------------------
    # Merge deviation confidence
    # ------------------------------------------------------------

    result = result.merge(
        confidence_selected,
        on=[
            "sensor_id",
            "timestamp",
        ],
        how="left",
        validate="one_to_one",
    )

    # ------------------------------------------------------------
    # Verify confidence alignment.
    #
    # Missing confidence is allowed only when the corresponding
    # sensor feature itself is missing.
    # ------------------------------------------------------------

    deviation_confidence_columns = [
        f"{feature}_deviation_confidence"
        for feature in FEATURES
    ]

    for feature in FEATURES:

        confidence_column = (
            f"{feature}_deviation_confidence"
        )

        feature_missing = (
            result[feature].isna()
        )

        confidence_missing = (
            result[confidence_column].isna()
        )

        unexpected_missing = (
            confidence_missing
            & ~feature_missing
        )

        if unexpected_missing.any():
            raise ValueError(
                f"Unexpected missing deviation confidence "
                f"for feature '{feature}': "
                f"{int(unexpected_missing.sum())} rows"
            )

    # ------------------------------------------------------------
    # Calculate final feature-specific Hybrid V2 weights
    # ------------------------------------------------------------

    final_weight_columns = []

    for feature in FEATURES:

        adaptive_column = (
            f"{feature}_adaptive_weight"
        )

        confidence_column = (
            f"{feature}_deviation_confidence"
        )

        final_column = (
            f"{feature}_hybrid_v2_weight"
        )

        # Missing sensor observations must not contribute.
        confidence = (
            result[confidence_column]
            .fillna(0.0)
        )

        result[final_column] = (
            result["reliability_weight"]
            * result[adaptive_column]
            * confidence
        )

        final_weight_columns.append(
            final_column
        )

    # ------------------------------------------------------------
    # Validate final weights
    # ------------------------------------------------------------

    invalid_weights = (
        result[
            final_weight_columns
        ]
        .lt(0)
        .any(axis=1)
        |
        result[
            final_weight_columns
        ]
        .gt(1)
        .any(axis=1)
    )

    if invalid_weights.any():
        raise ValueError(
            "Invalid Hybrid V2 weights detected: "
            f"{int(invalid_weights.sum())} rows"
        )

    # ------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------

    print(
        "\nHybrid V2 weight calculation completed."
    )

    print(
        "Hybrid V2 weight ranges:"
    )

    for feature in FEATURES:

        final_column = (
            f"{feature}_hybrid_v2_weight"
        )

        print(
            f"  {feature}: "
            f"{result[final_column].min():.6f}"
            " to "
            f"{result[final_column].max():.6f}"
        )

    print(
        "\nHybrid V2 weight dataframe shape:",
        result.shape,
    )

    print(
        "Zero-weight feature observations:"
    )

    for feature in FEATURES:

        final_column = (
            f"{feature}_hybrid_v2_weight"
        )

        zero_count = (
            result[final_column]
            .eq(0)
            .sum()
        )

        print(
            f"  {feature}: "
            f"{int(zero_count)}"
        )

    return result

# ================================================================
# Hybrid V2 resilient aggregation
# ================================================================

def calculate_hybrid_v2_aggregation(
    sensor_data: pd.DataFrame,
    hybrid_v2_weights: pd.DataFrame,
) -> pd.DataFrame:
    """
    Aggregate sensor observations using the final Hybrid V2
    feature-specific weights.

    Formula:

        aggregated_value =
            sum(value * weight) / sum(weight)

    Missing sensor observations have zero effective weight.
    """

    result = pd.DataFrame(
        {
            "timestamp": sorted(
                sensor_data["timestamp"].unique()
            )
        }
    )

    # ------------------------------------------------------------
    # Align the weight dataframe with sensor observations
    # ------------------------------------------------------------

    weight_columns = [
        f"{feature}_hybrid_v2_weight"
        for feature in FEATURES
    ]

    aligned_weights = hybrid_v2_weights[
        [
            "timestamp",
            "sensor_id",
            *weight_columns,
        ]
    ].copy()

    aligned_data = sensor_data[
        [
            "timestamp",
            "sensor_id",
            *FEATURES,
        ]
    ].copy()

    aligned_data = aligned_data.merge(
        aligned_weights,
        on=[
            "timestamp",
            "sensor_id",
        ],
        how="left",
        validate="one_to_one",
    )

    # ------------------------------------------------------------
    # Calculate weighted aggregation feature by feature
    # ------------------------------------------------------------

    for feature in FEATURES:

        weight_column = (
            f"{feature}_hybrid_v2_weight"
        )

        weighted_value = (
            aligned_data[feature]
            .fillna(0.0)
            * aligned_data[weight_column]
        )

        weighted_sum = (
            weighted_value
            .groupby(
                aligned_data["timestamp"]
            )
            .sum()
        )

        weight_sum = (
            aligned_data[weight_column]
            .where(
                aligned_data[feature].notna(),
                0.0,
            )
            .groupby(
                aligned_data["timestamp"]
            )
            .sum()
        )

        aggregated = (
            weighted_sum
            .div(weight_sum)
            .replace(
                [np.inf, -np.inf],
                np.nan,
            )
            .rename(feature)
            .reset_index()
        )

        result = result.merge(
            aggregated,
            on="timestamp",
            how="left",
            validate="one_to_one",
        )

    # ------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------

    print(
        "\nHybrid V2 aggregation completed successfully."
    )

    print(
        "Hybrid V2 aggregation shape:",
        result.shape,
    )

    print(
        "Hybrid V2 aggregation columns:",
        list(result.columns),
    )

    return result

# ================================================================
# Evaluation metrics
# ================================================================

def calculate_metrics(
    reference: pd.Series,
    prediction: pd.Series,
) -> dict:
    """
    Calculate MAE, RMSE, and R-squared.

    Missing reference/prediction values are excluded
    from the metric calculation.
    """

    valid = (
        reference.notna()
        & prediction.notna()
    )

    y_true = reference[
        valid
    ].to_numpy(
        dtype=float
    )

    y_pred = prediction[
        valid
    ].to_numpy(
        dtype=float
    )

    if len(y_true) == 0:
        return {
            "mae": np.nan,
            "rmse": np.nan,
            "r_squared": np.nan,
            "valid_records": 0,
        }

    errors = (
        y_true - y_pred
    )

    mae = np.mean(
        np.abs(errors)
    )

    rmse = np.sqrt(
        np.mean(
            errors ** 2
        )
    )

    ss_res = np.sum(
        errors ** 2
    )

    ss_tot = np.sum(
        (
            y_true
            - np.mean(y_true)
        ) ** 2
    )

    if ss_tot > 0:
        r_squared = (
            1.0
            - ss_res / ss_tot
        )
    else:
        r_squared = np.nan

    return {
        "mae": float(mae),
        "rmse": float(rmse),
        "r_squared": float(r_squared),
        "valid_records": int(
            len(y_true)
        ),
    }



# ================================================================
# Main
# ================================================================

if __name__ == "__main__":

    reference, sensor_data = load_data()

    # ------------------------------------------------------------
    # Step 1: Median consensus
    # ------------------------------------------------------------

    median_aggregation = calculate_median_aggregation(
        sensor_data
    )

    print(
        "\nMedian aggregation calculated successfully."
    )

    print(
        "Median aggregation shape:",
        median_aggregation.shape,
    )

    print(
        "Median aggregation columns:",
        list(median_aggregation.columns),
    )

    # ------------------------------------------------------------
    # Step 2: Sensor deviations
    # ------------------------------------------------------------

    sensor_deviations = calculate_sensor_deviations(
        sensor_data,
        median_aggregation,
    )

    print(
        "\nSensor deviations calculated successfully."
    )

    deviation_columns = [
        f"{feature}_deviation"
        for feature in FEATURES
    ]

    print(
        "Deviation columns:",
        deviation_columns,
    )

    print(
        "Sensor deviation shape:",
        sensor_deviations.shape,
    )

    # ------------------------------------------------------------
    # Step 3: Robust normalization
    # ------------------------------------------------------------

    normalized_deviations = (
        normalize_sensor_deviations(
            sensor_deviations
        )
    )

    print(
        "\nDeviation normalization completed successfully."
    )

    normalized_columns = [
        f"{feature}_normalized_deviation"
        for feature in FEATURES
    ]

    print(
        "Normalized deviation columns:",
        normalized_columns,
    )

    # ------------------------------------------------------------
    # Step 4: Deviation confidence
    # ------------------------------------------------------------

    deviation_confidence = (
        calculate_deviation_confidence(
            normalized_deviations
        )
    )

    print(
        "\nDeviation confidence calculated successfully."
    )

    confidence_columns = [
        f"{feature}_deviation_confidence"
        for feature in FEATURES
    ]

    print(
        "Confidence columns:",
        confidence_columns,
    )

    print(
        "Confidence range:"
    )

    for column in confidence_columns:

        print(
            f"  {column}: "
            f"{deviation_confidence[column].min():.6f}"
            " to "
            f"{deviation_confidence[column].max():.6f}"
        )

    # ------------------------------------------------------------
    # Step 5: Existing Edge-AI adaptive reliability
    # ------------------------------------------------------------

    adaptive_weights = calculate_adaptive_weights(
        sensor_data
    )

    print(
        "\nAdaptive weight calculation completed successfully."
    )

    hybrid_v2_weights = calculate_hybrid_v2_weights(
    sensor_data,
    adaptive_weights,
    deviation_confidence,
    )

    print(
        "\nFinal Hybrid V2 weights are ready."
    )

    hybrid_v2_aggregation = (
        calculate_hybrid_v2_aggregation(
            sensor_data,
            hybrid_v2_weights,
        )
    )

    print(
        "\nFinal Hybrid V2 aggregation is ready."
    )

    results_df, overall = evaluate_all_methods(
    reference=reference,
    sensor_data=sensor_data,
    median_aggregation=median_aggregation,
    hybrid_v2_aggregation=hybrid_v2_aggregation,
    )

    print(
        "\nHybrid V2 evaluation completed successfully."
    )