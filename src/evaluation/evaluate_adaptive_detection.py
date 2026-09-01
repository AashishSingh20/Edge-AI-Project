import pandas as pd


# ================================================================
# CONFIGURATION
# ================================================================

FAULTED_SENSOR_FILE = (
    "data/processed/weather_with_anomalies.csv"
)

OUTPUT_FILE = (
    "results/adaptive_detection_evaluation.csv"
)

FEATURES = [
    "temperature_c",
    "dew_point_c",
    "relative_humidity",
    "wind_speed_kmh",
    "sea_level_pressure_hpa",
]

WINDOW_SIZE = 10
MIN_NORMALIZED_CHANGE = 1.0
MIN_R_SQUARED = 0.20


# ================================================================
# MAIN
# ================================================================

def main():

    print("=" * 80)
    print("ADAPTIVE DRIFT DETECTOR EVALUATION")
    print("=" * 80)

    # ------------------------------------------------------------
    # 1. Load faulted sensor data
    # ------------------------------------------------------------

    print("\n[1/4] Loading faulted sensor data...")

    data = pd.read_csv(
        FAULTED_SENSOR_FILE,
        low_memory=False,
    )

    data["timestamp"] = pd.to_datetime(
        data["timestamp"],
        errors="raise",
    )

    print(
        "Loaded records:",
        len(data),
    )

    # ------------------------------------------------------------
    # 2. Run the SAME observable detector used by the pipeline
    # ------------------------------------------------------------

    print(
        "\n[2/4] Running observable drift detector..."
    )

    from src.anomaly_detection.anomaly_detector import (
        analyze_sensor_anomalies,
    )

    detection_data = analyze_sensor_anomalies(
        data,
        features=FEATURES,
        window_size=WINDOW_SIZE,
        min_normalized_change=MIN_NORMALIZED_CHANGE,
        min_r_squared=MIN_R_SQUARED,
    )

    detection_data["timestamp"] = pd.to_datetime(
        detection_data["timestamp"],
        errors="raise",
    )

    print(
        "Detection records:",
        len(detection_data),
    )

    print(
        "Observable detections:",
        int(
            detection_data[
                "observable_drift_detected"
            ].sum()
        ),
    )

    # ------------------------------------------------------------
    # 3. Evaluate each feature independently
    # ------------------------------------------------------------

    print(
        "\n[3/4] Calculating detection metrics..."
    )

    evaluation_rows = []

    for feature in FEATURES:

        print(
            f"\nEvaluating: {feature}"
        )

        # --------------------------------------------------------
        # Ground-truth labels
        #
        # These are used ONLY for offline evaluation.
        # They are NOT used by the runtime detector.
        # --------------------------------------------------------

        ground_truth = (
            data[
                f"{feature}_cross_sensor_anomaly"
            ]
            .fillna(False)
            .astype(bool)
            |
            data[
                f"{feature}_gradual_drift"
            ]
            .fillna(False)
            .astype(bool)
        )

        # --------------------------------------------------------
        # Detector output for this feature
        # --------------------------------------------------------

        feature_detection = detection_data[
            detection_data["feature"] == feature
        ][
            [
                "timestamp",
                "sensor_id",
                "observable_drift_detected",
            ]
        ].copy()

        # There should be at most one detector result
        # for each sensor/timestamp pair.
        feature_detection = (
            feature_detection
            .drop_duplicates(
                [
                    "timestamp",
                    "sensor_id",
                ]
            )
        )

        # --------------------------------------------------------
        # Align detector output with original sensor data
        # --------------------------------------------------------

        evaluation_data = data[
            [
                "timestamp",
                "sensor_id",
            ]
        ].copy()

        evaluation_data = evaluation_data.merge(
            feature_detection,
            on=[
                "timestamp",
                "sensor_id",
            ],
            how="left",
        )

        evaluation_data[
            "observable_drift_detected"
        ] = (
            evaluation_data[
                "observable_drift_detected"
            ]
            .fillna(False)
            .astype(bool)
        )

        detected = (
            evaluation_data[
                "observable_drift_detected"
            ]
        )

        # --------------------------------------------------------
        # Confusion matrix
        # --------------------------------------------------------

        true_positive = int(
            (ground_truth & detected).sum()
        )

        false_positive = int(
            (~ground_truth & detected).sum()
        )

        false_negative = int(
            (ground_truth & ~detected).sum()
        )

        true_negative = int(
            (~ground_truth & ~detected).sum()
        )

        # --------------------------------------------------------
        # Metrics
        # --------------------------------------------------------

        precision = (
            true_positive
            / (true_positive + false_positive)
            if (true_positive + false_positive) > 0
            else 0.0
        )

        recall = (
            true_positive
            / (true_positive + false_negative)
            if (true_positive + false_negative) > 0
            else 0.0
        )

        f1_score = (
            2
            * precision
            * recall
            / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )

        false_positive_rate = (
            false_positive
            / (false_positive + true_negative)
            if (false_positive + true_negative) > 0
            else 0.0
        )

        ground_truth_count = int(
            ground_truth.sum()
        )

        detected_count = int(
            detected.sum()
        )

        # --------------------------------------------------------
        # Store results
        # --------------------------------------------------------

        evaluation_rows.append({
            "feature": feature,
            "true_positive": true_positive,
            "false_positive": false_positive,
            "false_negative": false_negative,
            "true_negative": true_negative,
            "precision": precision,
            "recall": recall,
            "f1_score": f1_score,
            "false_positive_rate": false_positive_rate,
            "ground_truth_fault_records":
                ground_truth_count,
            "detected_records":
                detected_count,
        })

        print(
            f"  Ground-truth faults: {ground_truth_count}"
        )

        print(
            f"  Detector detections: {detected_count}"
        )

        print(
            f"  Precision: {precision:.4f}"
        )

        print(
            f"  Recall: {recall:.4f}"
        )

        print(
            f"  F1 score: {f1_score:.4f}"
        )

        print(
            f"  False-positive rate: "
            f"{false_positive_rate:.4f}"
        )

    # ------------------------------------------------------------
    # 4. Save evaluation results
    # ------------------------------------------------------------

    print(
        "\n[4/4] Saving evaluation results..."
    )

    evaluation = pd.DataFrame(
        evaluation_rows
    )

    print("\n" + "=" * 80)
    print("ADAPTIVE DETECTION RESULTS")
    print("=" * 80)

    print(
        evaluation.to_string(
            index=False
        )
    )

    evaluation.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    print("\n" + "=" * 80)
    print("ADAPTIVE DETECTION EVALUATION COMPLETED")
    print("=" * 80)

    print(
        "Results saved to:",
        OUTPUT_FILE,
    )


if __name__ == "__main__":
    main()