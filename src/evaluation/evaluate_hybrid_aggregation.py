import os

import numpy as np
import pandas as pd

from src.preprocessing.preprocess import (
    preprocess_sensor_data,
)

from src.anomaly_detection.anomaly_detector import (
    analyze_sensor_anomalies,
)

from src.reliability.reliability_score import (
    calculate_adaptive_reliability,
)

from src.aggregation.resilient_aggregation import (
    adaptive_resilient_aggregate,
)


# ================================================================
# Configuration
# ================================================================

SENSOR_FILE = (
    "data/simulated/simulated_sensor_data.csv"
)

REFERENCE_FILE = (
    "data/processed/weather_cleaned.csv"
)

OUTPUT_FILE = (
    "results/hybrid_adaptive_median_comparison.csv"
)


FEATURES = [
    "temperature_c",
    "dew_point_c",
    "relative_humidity",
    "wind_speed_kmh",
    "sea_level_pressure_hpa",
]


# ================================================================
# Anomaly Detection Configuration
# ================================================================

WINDOW_SIZE = 10

MIN_NORMALIZED_CHANGE = 1.0

MIN_R_SQUARED = 0.20


# ================================================================
# Adaptive Reliability Configuration
# ================================================================

ALPHA = 0.10

MIN_WEIGHT = 0.20

MAX_WEIGHT = 1.00


# ================================================================
# Metrics
# ================================================================

def calculate_metrics(
    reference: pd.Series,
    prediction: pd.Series,
):
    """
    Calculate MAE, RMSE, and R².
    """

    valid = (
        reference.notna()
        & prediction.notna()
    )

    if valid.sum() == 0:
        return {
            "mae": np.nan,
            "rmse": np.nan,
            "r_squared": np.nan,
            "valid_records": 0,
        }

    y_true = reference[valid].to_numpy(
        dtype=float
    )

    y_pred = prediction[valid].to_numpy(
        dtype=float
    )

    error = y_true - y_pred

    mae = np.mean(
        np.abs(error)
    )

    rmse = np.sqrt(
        np.mean(
            error ** 2
        )
    )

    ss_res = np.sum(
        error ** 2
    )

    ss_tot = np.sum(
        (
            y_true
            - np.mean(y_true)
        ) ** 2
    )

    if ss_tot > 0:
        r_squared = (
            1
            - ss_res / ss_tot
        )
    else:
        r_squared = np.nan

    return {
        "mae": mae,
        "rmse": rmse,
        "r_squared": r_squared,
        "valid_records": int(
            valid.sum()
        ),
    }


# ================================================================
# Feature-specific adaptive aggregation
# ================================================================

def aggregate_feature_with_adaptive_weight(
    data: pd.DataFrame,
    feature: str,
    weight_column: str,
) -> pd.Series:
    """
    Perform reliability-weighted aggregation for one feature.

    Missing feature values receive zero effective weight.

    Formula:

        aggregated =
            sum(value * weight)
            /
            sum(weight)
    """

    available = (
        data[feature].notna()
    )

    effective_weight = (
        data[weight_column]
        .where(
            available,
            0.0,
        )
    )

    weighted_value = (
        data[feature]
        .fillna(0.0)
        *
        effective_weight
    )

    grouped = pd.DataFrame({
        "weighted_value":
            weighted_value,
        "effective_weight":
            effective_weight,
    }).groupby(
        data["timestamp"]
    ).sum()

    result = (
        grouped["weighted_value"]
        /
        grouped["effective_weight"]
        .replace(
            0.0,
            np.nan,
        )
    )

    result.name = (
        f"{feature}_hybrid"
    )

    return result


# ================================================================
# Median aggregation
# ================================================================

def median_aggregate(
    data: pd.DataFrame,
    feature: str,
) -> pd.Series:
    """
    Calculate timestamp-level median aggregation.
    """

    result = (
        data.groupby(
            "timestamp"
        )[feature]
        .median()
    )

    result.name = (
        f"{feature}_median"
    )

    return result


# ================================================================
# Main
# ================================================================

def main():

    print("=" * 80)
    print(
        "HYBRID ADAPTIVE + MEDIAN AGGREGATION"
    )
    print("=" * 80)


    # ============================================================
    # 1. Load datasets
    # ============================================================

    print(
        "\n[1/8] Loading datasets..."
    )

    sensor_data = pd.read_csv(
        SENSOR_FILE,
        low_memory=False,
    )

    reference = pd.read_csv(
        REFERENCE_FILE,
        low_memory=False,
    )

    print(
        "Sensor data:",
        sensor_data.shape,
    )

    print(
        "Reference:",
        reference.shape,
    )


    # ============================================================
    # 2. Preprocess sensor data
    # ============================================================

    print(
        "\n[2/8] Preprocessing sensor data..."
    )

    sensor_data = preprocess_sensor_data(
        sensor_data
    )

    print(
        "Preprocessed sensor data:",
        sensor_data.shape,
    )


    # ============================================================
    # 3. Prepare timestamps
    # ============================================================

    print(
        "\n[3/8] Preparing timestamps..."
    )

    sensor_data["timestamp"] = (
        pd.to_datetime(
            sensor_data["timestamp"],
            errors="raise",
        )
    )

    reference["timestamp"] = (
        pd.to_datetime(
            reference["timestamp"],
            errors="raise",
        )
    )

    reference = (
        reference
        .sort_values("timestamp")
        .drop_duplicates(
            "timestamp"
        )
        .set_index("timestamp")
    )

    print(
        "Reference timestamps:",
        len(reference),
    )


    # ============================================================
    # 4. Run Edge-AI detector
    # ============================================================

    print(
        "\n[4/8] Running Edge-AI detector..."
    )

    detection_data = (
        analyze_sensor_anomalies(
            sensor_data,
            features=FEATURES,
            window_size=WINDOW_SIZE,
            min_normalized_change=(
                MIN_NORMALIZED_CHANGE
            ),
            min_r_squared=(
                MIN_R_SQUARED
            ),
        )
    )

    print(
        "Detection records:",
        len(detection_data),
    )

    if detection_data.empty:

        detected_count = 0

    else:

        detected_count = int(
            detection_data[
                "observable_drift_detected"
            ]
            .fillna(False)
            .astype(bool)
            .sum()
        )

    print(
        "Observable drift detections:",
        detected_count,
    )


    # ============================================================
    # 5. Calculate adaptive reliability
    # ============================================================

    print(
        "\n[5/8] Calculating adaptive reliability..."
    )

    adaptive_detection = (
        detection_data.copy()
    )

    if adaptive_detection.empty:

        print(
            "No detector records available."
        )

    else:

        detected_mask = (
            adaptive_detection[
                "observable_drift_detected"
            ]
            .fillna(False)
            .astype(bool)
        )

        # Default weight.
        adaptive_detection[
            "adaptive_reliability_weight"
        ] = MAX_WEIGHT

        # Severity-dependent weight
        # only for detector-confirmed drift.
        adaptive_detection.loc[
            detected_mask,
            "adaptive_reliability_weight",
        ] = (
            adaptive_detection.loc[
                detected_mask,
                "normalized_change",
            ]
            .apply(
                lambda severity:
                    calculate_adaptive_reliability(
                        severity=float(
                            severity
                        ),
                        alpha=ALPHA,
                        min_weight=MIN_WEIGHT,
                        max_weight=MAX_WEIGHT,
                    )
            )
        )

        detected_weights = (
            adaptive_detection.loc[
                detected_mask,
                "adaptive_reliability_weight",
            ]
        )

        if not detected_weights.empty:

            print(
                "Minimum adaptive weight:",
                round(
                    float(
                        detected_weights.min()
                    ),
                    4,
                ),
            )

            print(
                "Maximum adaptive weight:",
                round(
                    float(
                        detected_weights.max()
                    ),
                    4,
                ),
            )


    # ============================================================
    # 6. Prepare feature-specific adaptive weights
    # ============================================================

    print(
        "\n[6/8] Preparing feature-specific adaptive weights..."
    )

    weighted_data = (
        sensor_data.copy()
    )

    adaptive_weight_columns = []


    for feature in FEATURES:

        weight_column = (
            f"adaptive_weight_{feature}"
        )

        adaptive_weight_columns.append(
            weight_column
        )

        # Every observation starts
        # with full adaptive reliability.
        weighted_data[
            weight_column
        ] = 1.0

        if adaptive_detection.empty:
            continue


        # --------------------------------------------------------
        # Only detector-confirmed detections
        # for this feature.
        # --------------------------------------------------------

        feature_detections = (
            adaptive_detection[
                (
                    adaptive_detection[
                        "feature"
                    ]
                    == feature
                )
                &
                (
                    adaptive_detection[
                        "observable_drift_detected"
                    ]
                    .fillna(False)
                    .astype(bool)
                )
            ][
                [
                    "sensor_id",
                    "timestamp",
                    "adaptive_reliability_weight",
                ]
            ]
            .copy()
        )


        if feature_detections.empty:
            continue


        feature_detections[
            "timestamp"
        ] = pd.to_datetime(
            feature_detections[
                "timestamp"
            ],
            errors="raise",
        )


        # Remove duplicate sensor/timestamp
        # detector records.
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
        # Build lookup:
        #
        # sensor_id + timestamp
        #       ->
        # adaptive weight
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
        # Build matching MultiIndex.
        # --------------------------------------------------------

        result_index = (
            pd.MultiIndex.from_arrays(
                [
                    weighted_data[
                        "sensor_id"
                    ],
                    weighted_data[
                        "timestamp"
                    ],
                ],
                names=[
                    "sensor_id",
                    "timestamp",
                ],
            )
        )


        # --------------------------------------------------------
        # Match detector weights
        # to sensor observations.
        # --------------------------------------------------------

        matched_weights = (
            feature_lookup
            .reindex(
                result_index
            )
            .to_numpy()
        )

        matched_mask = pd.notna(
            matched_weights
        )


        weighted_data.loc[
            matched_mask,
            weight_column,
        ] = matched_weights[
            matched_mask
        ]


    adaptive_mask = (
        weighted_data[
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


    # ============================================================
    # 7. Calculate hybrid and median results
    # ============================================================

    print(
        "\n[7/8] Calculating hybrid + median aggregation..."
    )

    all_results = []


    for feature in FEATURES:

        weight_column = (
            f"adaptive_weight_{feature}"
        )


        # --------------------------------------------------------
        # Adaptive resilient aggregation
        # --------------------------------------------------------

        hybrid_prediction = (
            aggregate_feature_with_adaptive_weight(
                data=weighted_data,
                feature=feature,
                weight_column=weight_column,
            )
        )


        # --------------------------------------------------------
        # Median aggregation
        # --------------------------------------------------------

        median_prediction = (
            median_aggregate(
                sensor_data,
                feature,
            )
        )


        # --------------------------------------------------------
        # Align with reference
        # --------------------------------------------------------

        comparison = (
            reference[
                [feature]
            ]
            .join(
                hybrid_prediction,
                how="inner",
            )
            .join(
                median_prediction,
                how="inner",
            )
        )


        # --------------------------------------------------------
        # Hybrid metrics
        # --------------------------------------------------------

        hybrid_metrics = (
            calculate_metrics(
                comparison[feature],
                comparison[
                    f"{feature}_hybrid"
                ],
            )
        )


        # --------------------------------------------------------
        # Median metrics
        # --------------------------------------------------------

        median_metrics = (
            calculate_metrics(
                comparison[feature],
                comparison[
                    f"{feature}_median"
                ],
            )
        )


        # --------------------------------------------------------
        # Determine winner
        # --------------------------------------------------------

        if (
            pd.notna(
                hybrid_metrics["rmse"]
            )
            and pd.notna(
                median_metrics["rmse"]
            )
        ):

            if (
                hybrid_metrics["rmse"]
                < median_metrics["rmse"]
            ):
                best_method = "hybrid"

            elif (
                hybrid_metrics["rmse"]
                > median_metrics["rmse"]
            ):
                best_method = "median"

            else:
                best_method = "tie"

        else:

            best_method = "unknown"


        all_results.append({
            "feature": feature,

            "hybrid_mae":
                hybrid_metrics["mae"],

            "hybrid_rmse":
                hybrid_metrics["rmse"],

            "hybrid_r_squared":
                hybrid_metrics["r_squared"],

            "hybrid_valid_records":
                hybrid_metrics[
                    "valid_records"
                ],

            "median_mae":
                median_metrics["mae"],

            "median_rmse":
                median_metrics["rmse"],

            "median_r_squared":
                median_metrics["r_squared"],

            "median_valid_records":
                median_metrics[
                    "valid_records"
                ],

            "best_method":
                best_method,
        })


        print(
            f"\n{feature}"
        )

        print(
            "  Hybrid:"
            f" MAE={hybrid_metrics['mae']:.6f}"
            f" RMSE={hybrid_metrics['rmse']:.6f}"
            f" R²={hybrid_metrics['r_squared']:.6f}"
        )

        print(
            "  Median:"
            f" MAE={median_metrics['mae']:.6f}"
            f" RMSE={median_metrics['rmse']:.6f}"
            f" R²={median_metrics['r_squared']:.6f}"
        )

        print(
            "  Best:",
            best_method,
        )


    # ============================================================
    # 8. Save results and summary
    # ============================================================

    print(
        "\n[8/8] Saving results..."
    )

    results = pd.DataFrame(
        all_results
    )


    output_directory = (
        os.path.dirname(
            OUTPUT_FILE
        )
    )

    if output_directory:

        os.makedirs(
            output_directory,
            exist_ok=True,
        )


    results.to_csv(
        OUTPUT_FILE,
        index=False,
    )


    # ============================================================
    # Overall comparison
    # ============================================================

    print(
        "\n" + "=" * 80
    )

    print(
        "HYBRID ADAPTIVE + MEDIAN RESULTS"
    )

    print(
        "=" * 80
    )


    print(
        results.to_string(
            index=False
        )
    )


    print(
        "\n" + "-" * 80
    )

    print(
        "OVERALL METHOD COMPARISON"
    )

    print(
        "-" * 80
    )


    overall = pd.DataFrame({
        "method": [
            "hybrid",
            "median",
        ],

        "mean_mae": [
            results[
                "hybrid_mae"
            ].mean(),

            results[
                "median_mae"
            ].mean(),
        ],

        "mean_rmse": [
            results[
                "hybrid_rmse"
            ].mean(),

            results[
                "median_rmse"
            ].mean(),
        ],

        "mean_r_squared": [
            results[
                "hybrid_r_squared"
            ].mean(),

            results[
                "median_r_squared"
            ].mean(),
        ],
    })


    overall = (
        overall
        .sort_values(
            "mean_rmse"
        )
        .reset_index(
            drop=True
        )
    )


    print(
        overall.to_string(
            index=False
        )
    )


    print(
        "\n" + "=" * 80
    )

    print(
        "HYBRID EVALUATION COMPLETED"
    )

    print(
        "=" * 80
    )

    print(
        "Results saved to:",
        OUTPUT_FILE,
    )


# ================================================================
# Program Entry Point
# ================================================================

if __name__ == "__main__":
    main()