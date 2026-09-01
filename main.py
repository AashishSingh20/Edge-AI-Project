import os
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


# ================================================================
# Configuration
# ================================================================

INPUT_FILE = (
    "data/simulated/simulated_sensor_data.csv"
)

OUTPUT_FILE = (
    "results/edge_ai_aggregated_output.csv"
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
# Dataset Configuration
# ================================================================

# None = use the complete dataset.
#
# For a quick integration test, this can temporarily be changed
# to a smaller value such as 10000.
MAX_INPUT_ROWS = None


# ================================================================
# Main Pipeline
# ================================================================

def main():

    print("=" * 70)
    print("EDGE AI RESILIENT AGGREGATION PIPELINE")
    print("=" * 70)


    # ------------------------------------------------------------
    # 1. Load sensor data
    # ------------------------------------------------------------

    print("\n[1/6] Loading sensor data...")

    read_kwargs = {}

    if MAX_INPUT_ROWS is not None:
        read_kwargs["nrows"] = MAX_INPUT_ROWS

    sensor_data = pd.read_csv(
        INPUT_FILE,
        **read_kwargs
    )

    if MAX_INPUT_ROWS is not None:

        print(
            "Loaded records:",
            len(sensor_data),
            "(integration-test subset)"
        )

    else:

        print(
            "Loaded records:",
            len(sensor_data)
        )


    # ------------------------------------------------------------
    # 2. Preprocess sensor data
    # ------------------------------------------------------------

    print("\n[2/6] Preprocessing sensor data...")

    sensor_data = preprocess_sensor_data(
        sensor_data
    )

    print(
        "Preprocessed records:",
        len(sensor_data)
    )


    # ------------------------------------------------------------
    # 3. Peer-consensus anomaly/drift detection
    # ------------------------------------------------------------

    print("\n[3/6] Running Edge-AI detection...")

    detection_data = analyze_sensor_anomalies(
        sensor_data,
        features=FEATURES,
        window_size=WINDOW_SIZE,
        min_normalized_change=MIN_NORMALIZED_CHANGE,
        min_r_squared=MIN_R_SQUARED,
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
        "Detection records:",
        len(detection_data)
    )

    print(
        "Observable drift detections:",
        detected_count
    )


    # ------------------------------------------------------------
    # 4. Calculate adaptive reliability
    # ------------------------------------------------------------

    print("\n[4/6] Calculating reliability...")

    adaptive_detection = detection_data.copy()

    if not adaptive_detection.empty:

        detected_mask = (
            adaptive_detection[
                "observable_drift_detected"
            ]
            .fillna(False)
            .astype(bool)
        )

        # Default reliability for observations
        # without observable drift.
        adaptive_detection[
            "adaptive_reliability_weight"
        ] = MAX_WEIGHT

        # Only observable detector-confirmed drift
        # receives severity-dependent weighting.
        adaptive_detection.loc[
            detected_mask,
            "adaptive_reliability_weight"
        ] = (
            adaptive_detection.loc[
                detected_mask,
                "normalized_change"
            ]
            .apply(
                lambda severity:
                    calculate_adaptive_reliability(
                        severity=severity,
                        alpha=ALPHA,
                        min_weight=MIN_WEIGHT,
                        max_weight=MAX_WEIGHT,
                    )
            )
        )

    print(
        "Adaptive reliability records:",
        len(adaptive_detection)
    )


    # ------------------------------------------------------------
    # Show adaptive weight statistics
    # ------------------------------------------------------------

    if not adaptive_detection.empty:

        detected_weights = (
            adaptive_detection.loc[
                adaptive_detection[
                    "observable_drift_detected"
                ]
                .fillna(False)
                .astype(bool),
                "adaptive_reliability_weight"
            ]
        )

        if not detected_weights.empty:

            print(
                "Minimum adaptive weight:",
                round(
                    float(
                        detected_weights.min()
                    ),
                    4
                )
            )

            print(
                "Maximum adaptive weight:",
                round(
                    float(
                        detected_weights.max()
                    ),
                    4
                )
            )


    # ------------------------------------------------------------
    # 5. Prepare feature-specific aggregation weights
    # ------------------------------------------------------------

    print(
        "\n[5/6] Preparing aggregation weights..."
    )

    result_data = sensor_data.copy()


    # ------------------------------------------------------------
    # IMPORTANT
    #
    # Every weather feature gets its own adaptive
    # reliability weight.
    #
    # Example:
    #
    # sensor_3 + timestamp X + temperature_c
    #     -> adaptive_weight_temperature_c
    #
    # sensor_3 + timestamp X + relative_humidity
    #     -> adaptive_weight_relative_humidity
    #
    # Therefore, a temperature drift cannot
    # accidentally reduce the humidity contribution.
    # ------------------------------------------------------------

    adaptive_weight_columns = []


    for feature in FEATURES:

        weight_column = (
            f"adaptive_weight_{feature}"
        )

        adaptive_weight_columns.append(
            weight_column
        )

        # Start every observation with full adaptive
        # reliability.
        result_data[
            weight_column
        ] = 1.0


        if adaptive_detection.empty:
            continue


        # --------------------------------------------------------
        # Only use observable detections for THIS feature.
        # --------------------------------------------------------

        feature_detections = adaptive_detection[
            (
                adaptive_detection["feature"]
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
        ].copy()


        if feature_detections.empty:
            continue


        feature_detections["timestamp"] = (
            pd.to_datetime(
                feature_detections["timestamp"]
            )
        )


        # Remove accidental duplicate sensor/timestamp
        # detection keys.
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
        # Create sensor + timestamp lookup.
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
        # Create matching index for complete sensor data.
        # --------------------------------------------------------

        result_index = pd.MultiIndex.from_arrays(
            [
                result_data["sensor_id"],
                result_data["timestamp"],
            ],
            names=[
                "sensor_id",
                "timestamp",
            ],
        )


        # --------------------------------------------------------
        # Match detected weights to sensor observations.
        # --------------------------------------------------------

        matched_weights = (
            feature_lookup
            .reindex(result_index)
            .to_numpy()
        )


        matched_mask = pd.notna(
            matched_weights
        )


        result_data.loc[
            matched_mask,
            weight_column
        ] = matched_weights[
            matched_mask
        ]


    # ------------------------------------------------------------
    # Count adaptive-weighted records
    # ------------------------------------------------------------

    adaptive_mask = (
        result_data[
            adaptive_weight_columns
        ]
        .lt(1.0)
        .any(axis=1)
    )

    print(
        "Records receiving adaptive weighting:",
        int(
            adaptive_mask.sum()
        )
    )


    # ------------------------------------------------------------
    # 6. Adaptive resilient aggregation
    # ------------------------------------------------------------

    print(
        "\n[6/6] Performing resilient aggregation..."
    )

    aggregation_results = []


    for feature in FEATURES:

        weight_column = (
            f"adaptive_weight_{feature}"
        )

        aggregated = (
            _aggregate_feature_with_weight(
                data=result_data,
                feature=feature,
                weight_column=weight_column,
            )
        )

        aggregation_results.append(
            aggregated
        )


    # ------------------------------------------------------------
    # Combine all aggregated features
    # ------------------------------------------------------------

    final_output = pd.concat(
        aggregation_results,
        axis=1,
    )


    # ============================================================
    # IMPORTANT FIX
    #
    # The aggregation functions group by timestamp, so timestamp
    # becomes the DataFrame index.
    #
    # Convert that index back into a normal CSV column.
    # ============================================================

    final_output.index.name = "timestamp"

    final_output = (
        final_output
        .reset_index()
    )


    # ------------------------------------------------------------
    # Ensure correct column order
    # ------------------------------------------------------------

    expected_output_columns = [
        "timestamp",
        "temperature_c_resilient",
        "dew_point_c_resilient",
        "relative_humidity_resilient",
        "wind_speed_kmh_resilient",
        "sea_level_pressure_hpa_resilient",
    ]

    final_output = final_output[
        expected_output_columns
    ]


    # ------------------------------------------------------------
    # Save result
    # ------------------------------------------------------------

    output_directory = os.path.dirname(
        OUTPUT_FILE
    )

    if output_directory:

        os.makedirs(
            output_directory,
            exist_ok=True
        )


    final_output.to_csv(
        OUTPUT_FILE,
        index=False,
    )


    # ------------------------------------------------------------
    # Final information
    # ------------------------------------------------------------

    print(
        "\nAggregated records:",
        len(final_output)
    )

    print(
        "Output columns:",
        len(final_output.columns)
    )

    print(
        "Output saved to:",
        OUTPUT_FILE
    )


    print(
        "\nSample aggregated output:"
    )

    print(
        final_output.head()
    )


    print(
        "\n" + "=" * 70
    )

    print(
        "EDGE AI PIPELINE COMPLETED"
    )

    print(
        "=" * 70
    )


# ================================================================
# Feature-specific resilient aggregation
# ================================================================

def _aggregate_feature_with_weight(
    data: pd.DataFrame,
    feature: str,
    weight_column: str,
) -> pd.Series:
    """
    Perform reliability-weighted resilient aggregation
    using a feature-specific adaptive weight.

    Missing feature values receive zero effective weight.

    Formula:

        aggregated_value =
            sum(value * weight)
            /
            sum(weight)

    Missing values do not contribute to either
    the numerator or denominator.
    """

    available = (
        data[feature]
        .notna()
    )


    # ------------------------------------------------------------
    # Missing readings receive zero effective weight.
    # ------------------------------------------------------------

    effective_weight = (
        data[weight_column]
        .where(
            available,
            0.0
        )
    )


    # ------------------------------------------------------------
    # Weighted sensor value.
    # ------------------------------------------------------------

    weighted_value = (
        data[feature]
        .fillna(0.0)
        *
        effective_weight
    )


    # ------------------------------------------------------------
    # Aggregate by timestamp.
    # ------------------------------------------------------------

    grouped = pd.DataFrame({
        "weighted_value": weighted_value,
        "effective_weight": effective_weight,
    }).groupby(
        data["timestamp"]
    ).sum()


    # ------------------------------------------------------------
    # Avoid division by zero.
    # ------------------------------------------------------------

    result = (
        grouped["weighted_value"]
        /
        grouped[
            "effective_weight"
        ].replace(
            0.0,
            float("nan")
        )
    )


    result.name = (
        f"{feature}_resilient"
    )


    return result


# ================================================================
# Program Entry Point
# ================================================================

if __name__ == "__main__":
    main()