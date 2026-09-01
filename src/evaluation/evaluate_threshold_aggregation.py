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
    "results/threshold_aggregation_comparison.csv"
)

FEATURES = [
    "temperature_c",
    "dew_point_c",
    "relative_humidity",
    "wind_speed_kmh",
    "sea_level_pressure_hpa",
]

ALPHA = 0.10
MIN_WEIGHT = 0.20
MAX_WEIGHT = 1.00


# ================================================================
# Candidate detector configurations
# ================================================================

CONFIGURATIONS = [
    {
        "name": "experiment_1",
        "window_size": 10,
        "min_normalized_change": 1.0,
        "min_r_squared": 0.20,
    },
    {
        "name": "experiment_2",
        "window_size": 10,
        "min_normalized_change": 1.5,
        "min_r_squared": 0.20,
    },
    {
        "name": "experiment_7",
        "window_size": 15,
        "min_normalized_change": 1.0,
        "min_r_squared": 0.20,
    },
    {
        "name": "experiment_8",
        "window_size": 15,
        "min_normalized_change": 1.5,
        "min_r_squared": 0.40,
    },
    {
        "name": "experiment_9",
        "window_size": 20,
        "min_normalized_change": 1.5,
        "min_r_squared": 0.40,
    },
]


# ================================================================
# Metrics
# ================================================================

def calculate_metrics(
    reference,
    prediction,
):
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

    r_squared = (
        1 - ss_res / ss_tot
        if ss_tot > 0
        else np.nan
    )

    return {
        "mae": mae,
        "rmse": rmse,
        "r_squared": r_squared,
        "valid_records": int(
            valid.sum()
        ),
    }


# ================================================================
# Adaptive weight calculation
# ================================================================

def add_adaptive_weights(
    sensor_data,
    detection_data,
    min_normalized_change,
    min_r_squared,
):
    """
    Create feature-specific adaptive reliability weights.

    This function is vectorized and avoids iterating through
    individual detection records.
    """

    result = sensor_data.copy()

    weight_columns = []

    for feature in FEATURES:

        weight_column = (
            f"adaptive_weight_{feature}"
        )

        weight_columns.append(
            weight_column
        )

        result[weight_column] = MAX_WEIGHT

    if detection_data.empty:
        return result, 0

    # ------------------------------------------------------------
    # Select only observable detections satisfying the
    # requested configuration thresholds.
    # ------------------------------------------------------------

    detected_mask = (
        detection_data[
            "observable_drift_detected"
        ]
        .fillna(False)
        .astype(bool)
    )

    candidates = detection_data.loc[
        detected_mask
    ].copy()

    if candidates.empty:
        return result, 0

    # The detector already applies its thresholds.
    #
    # We additionally filter here so that a detector result
    # calculated using a lower threshold can be reused for
    # a stricter configuration with the same window size.

    candidates = candidates[
        (
            candidates[
                "normalized_change"
            ]
            >= min_normalized_change
        )
        &
        (
            candidates[
                "r_squared"
            ]
            >= min_r_squared
        )
    ].copy()

    if candidates.empty:
        return result, 0

    # ------------------------------------------------------------
    # Calculate reliability weights.
    # ------------------------------------------------------------

    candidates[
        "adaptive_weight"
    ] = candidates[
        "normalized_change"
    ].apply(
        lambda severity:
            calculate_adaptive_reliability(
                severity=float(severity),
                alpha=ALPHA,
                min_weight=MIN_WEIGHT,
                max_weight=MAX_WEIGHT,
            )
    )

    # ------------------------------------------------------------
    # Process each feature independently.
    # ------------------------------------------------------------

    result_index = pd.MultiIndex.from_arrays(
        [
            result["sensor_id"].to_numpy(),
            result["timestamp"].to_numpy(),
        ],
        names=[
            "sensor_id",
            "timestamp",
        ],
    )

    for feature in FEATURES:

        feature_detections = candidates[
            candidates["feature"] == feature
        ]

        if feature_detections.empty:
            continue

        # Keep one detection per sensor/timestamp.
        feature_detections = (
            feature_detections
            .sort_values(
                [
                    "sensor_id",
                    "timestamp",
                ]
            )
            .drop_duplicates(
                subset=[
                    "sensor_id",
                    "timestamp",
                ],
                keep="last",
            )
        )

        lookup = (
            feature_detections
            .set_index(
                [
                    "sensor_id",
                    "timestamp",
                ]
            )[
                "adaptive_weight"
            ]
        )

        matched_weights = (
            lookup
            .reindex(result_index)
            .to_numpy()
        )

        matched_mask = (
            pd.notna(matched_weights)
            & result[feature].notna().to_numpy()
        )

        result.loc[
            matched_mask,
            f"adaptive_weight_{feature}"
        ] = matched_weights[
            matched_mask
        ]

    adaptive_mask = (
        result[
            weight_columns
        ]
        .lt(MAX_WEIGHT)
        .any(axis=1)
    )

    return (
        result,
        int(adaptive_mask.sum())
    )


# ================================================================
# Aggregation
# ================================================================

def aggregate_configuration(
    weighted_data,
    reference,
):
    """
    Aggregate all five weather features for one detector
    configuration and calculate evaluation metrics.
    """

    configuration_results = []

    for feature in FEATURES:

        weight_column = (
            f"adaptive_weight_{feature}"
        )

        aggregation_data = (
            weighted_data[
                [
                    "timestamp",
                    feature,
                    weight_column,
                ]
            ]
            .rename(
                columns={
                    weight_column:
                        "adaptive_reliability_weight"
                }
            )
        )

        aggregated = (
            adaptive_resilient_aggregate(
                aggregation_data,
                feature,
            )
        )

        prediction = (
            aggregated
            .rename("prediction")
            .to_frame()
        )

        prediction.index = pd.to_datetime(
            prediction.index
        )

        comparison = (
            reference[
                [feature]
            ]
            .join(
                prediction,
                how="inner",
            )
        )

        metrics = calculate_metrics(
            comparison[feature],
            comparison["prediction"],
        )

        configuration_results.append(
            {
                "feature": feature,
                **metrics,
            }
        )

    return configuration_results


# ================================================================
# Main
# ================================================================

def main():

    print("=" * 80)
    print(
        "THRESHOLD → ADAPTIVE AGGREGATION EVALUATION"
    )
    print("=" * 80)

    # ------------------------------------------------------------
    # 1. Load sensor data
    # ------------------------------------------------------------

    print(
        "\n[1/5] Loading sensor data..."
    )

    sensor_data = pd.read_csv(
        SENSOR_FILE,
        low_memory=False,
    )

    sensor_data = preprocess_sensor_data(
        sensor_data
    )

    print(
        "Sensor records:",
        len(sensor_data),
    )

    # ------------------------------------------------------------
    # 2. Load reference data
    # ------------------------------------------------------------

    print(
        "\n[2/5] Loading reference data..."
    )

    reference = pd.read_csv(
        REFERENCE_FILE,
        low_memory=False,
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

    # ------------------------------------------------------------
    # 3. Group configurations by detector window
    # ------------------------------------------------------------

    window_groups = {}

    for config in CONFIGURATIONS:

        window = config[
            "window_size"
        ]

        window_groups.setdefault(
            window,
            []
        ).append(config)

    print(
        "\nDetector runs required:",
        len(window_groups),
    )

    print(
        "Configurations:",
        len(CONFIGURATIONS),
    )

    print(
        "Optimization: configurations with the same "
        "window reuse detector output."
    )

    # ------------------------------------------------------------
    # 4. Run detector once per unique window
    # ------------------------------------------------------------

    all_results = []

    for window_number, (
        window_size,
        configs,
    ) in enumerate(
        window_groups.items(),
        start=1,
    ):

        print("\n" + "=" * 80)

        print(
            f"DETECTOR RUN "
            f"{window_number}/{len(window_groups)}"
        )

        print(
            "window_size:",
            window_size,
        )

        # --------------------------------------------------------
        # Find the least restrictive thresholds required for
        # every configuration using this window.
        # --------------------------------------------------------

        base_normalized_change = min(
            config[
                "min_normalized_change"
            ]
            for config in configs
        )

        base_r_squared = min(
            config[
                "min_r_squared"
            ]
            for config in configs
        )

        print(
            "Base min_normalized_change:",
            base_normalized_change,
        )

        print(
            "Base min_r_squared:",
            base_r_squared,
        )

        # --------------------------------------------------------
        # Run detector
        # --------------------------------------------------------

        print(
            "\nRunning detector..."
        )

        detection_data = (
            analyze_sensor_anomalies(
                sensor_data,
                features=FEATURES,
                window_size=window_size,
                min_normalized_change=(
                    base_normalized_change
                ),
                min_r_squared=(
                    base_r_squared
                ),
            )
        )

        print(
            "Detection records:",
            len(detection_data),
        )

        base_detection_mask = (
            detection_data[
                "observable_drift_detected"
            ]
            .fillna(False)
            .astype(bool)
        )

        print(
            "Base observable detections:",
            int(base_detection_mask.sum()),
        )

        # --------------------------------------------------------
        # Evaluate all configurations sharing this window
        # --------------------------------------------------------

        for config_number, config in enumerate(
            configs,
            start=1,
        ):

            print("\n" + "-" * 80)

            print(
                f"Configuration "
                f"{config_number}/{len(configs)} "
                f"for window {window_size}"
            )

            print(
                config["name"]
            )

            print(
                "min_normalized_change:",
                config[
                    "min_normalized_change"
                ],
            )

            print(
                "min_r_squared:",
                config[
                    "min_r_squared"
                ],
            )

            # ----------------------------------------------------
            # Prepare feature-specific adaptive weights
            # ----------------------------------------------------

            weighted_data, adaptive_count = (
                add_adaptive_weights(
                    sensor_data=sensor_data,
                    detection_data=detection_data,
                    min_normalized_change=(
                        config[
                            "min_normalized_change"
                        ]
                    ),
                    min_r_squared=(
                        config[
                            "min_r_squared"
                        ]
                    ),
                )
            )

            # Count detections for this exact configuration.
            exact_detection_mask = (
                base_detection_mask
                &
                (
                    detection_data[
                        "normalized_change"
                    ]
                    >= config[
                        "min_normalized_change"
                    ]
                )
                &
                (
                    detection_data[
                        "r_squared"
                    ]
                    >= config[
                        "min_r_squared"
                    ]
                )
            )

            detected_count = int(
                exact_detection_mask.sum()
            )

            print(
                "Observable detections:",
                detected_count,
            )

            print(
                "Records receiving adaptive weighting:",
                adaptive_count,
            )

            # ----------------------------------------------------
            # Aggregate
            # ----------------------------------------------------

            print(
                "\nPerforming aggregation..."
            )

            metrics_results = (
                aggregate_configuration(
                    weighted_data,
                    reference,
                )
            )

            for metric_result in metrics_results:

                feature = metric_result[
                    "feature"
                ]

                all_results.append(
                    {
                        "configuration":
                            config["name"],

                        "window_size":
                            config[
                                "window_size"
                            ],

                        "min_normalized_change":
                            config[
                                "min_normalized_change"
                            ],

                        "min_r_squared":
                            config[
                                "min_r_squared"
                            ],

                        "feature":
                            feature,

                        "detected_records":
                            detected_count,

                        "adaptive_weighted_records":
                            adaptive_count,

                        "mae":
                            metric_result[
                                "mae"
                            ],

                        "rmse":
                            metric_result[
                                "rmse"
                            ],

                        "r_squared":
                            metric_result[
                                "r_squared"
                            ],

                        "valid_records":
                            metric_result[
                                "valid_records"
                            ],
                    }
                )

                print(
                    f"{feature}: "
                    f"RMSE="
                    f"{metric_result['rmse']:.6f}, "
                    f"MAE="
                    f"{metric_result['mae']:.6f}, "
                    f"R²="
                    f"{metric_result['r_squared']:.6f}"
                )

    # ------------------------------------------------------------
    # 5. Save results
    # ------------------------------------------------------------

    results = pd.DataFrame(
        all_results
    )

    output_directory = os.path.dirname(
        OUTPUT_FILE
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

    # ------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------

    print("\n" + "=" * 80)

    print(
        "THRESHOLD → AGGREGATION RESULTS"
    )

    print("=" * 80)

    summary = (
        results
        .groupby(
            "configuration",
            as_index=False,
        )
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
            detected_records=(
                "detected_records",
                "first",
            ),
            adaptive_weighted_records=(
                "adaptive_weighted_records",
                "first",
            ),
        )
        .sort_values(
            "mean_rmse"
        )
    )

    print(
        summary.to_string(
            index=False
        )
    )

    print("\n" + "=" * 80)
    print(
        "EXPERIMENT COMPLETED"
    )
    print("=" * 80)

    print(
        "Results saved to:",
        OUTPUT_FILE,
    )


if __name__ == "__main__":
    main()