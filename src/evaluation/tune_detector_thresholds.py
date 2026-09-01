import os

import pandas as pd

from src.anomaly_detection.anomaly_detector import (
    analyze_sensor_anomalies,
)


# ================================================================
# Configuration
# ================================================================

INPUT_FILE = (
    "data/processed/weather_with_anomalies.csv"
)

OUTPUT_FILE = (
    "results/detector_threshold_sensitivity.csv"
)

FEATURES = [
    "temperature_c",
    "dew_point_c",
    "relative_humidity",
    "wind_speed_kmh",
    "sea_level_pressure_hpa",
]


# ================================================================
# Threshold combinations
# ================================================================

THRESHOLDS = [
    {
        "window_size": 10,
        "min_normalized_change": 1.0,
        "min_r_squared": 0.20,
    },
    {
        "window_size": 10,
        "min_normalized_change": 1.5,
        "min_r_squared": 0.20,
    },
    {
        "window_size": 10,
        "min_normalized_change": 2.0,
        "min_r_squared": 0.20,
    },
    {
        "window_size": 10,
        "min_normalized_change": 1.0,
        "min_r_squared": 0.40,
    },
    {
        "window_size": 10,
        "min_normalized_change": 1.5,
        "min_r_squared": 0.40,
    },
    {
        "window_size": 10,
        "min_normalized_change": 2.0,
        "min_r_squared": 0.40,
    },
    {
        "window_size": 15,
        "min_normalized_change": 1.0,
        "min_r_squared": 0.20,
    },
    {
        "window_size": 15,
        "min_normalized_change": 1.5,
        "min_r_squared": 0.40,
    },
    {
        "window_size": 20,
        "min_normalized_change": 1.5,
        "min_r_squared": 0.40,
    },
]


# ================================================================
# Main
# ================================================================

def main():

    print("=" * 80)
    print("ADAPTIVE DETECTOR THRESHOLD SENSITIVITY")
    print("=" * 80)

    # ------------------------------------------------------------
    # Load data
    # ------------------------------------------------------------

    print("\nLoading faulted sensor data...")

    data = pd.read_csv(
        INPUT_FILE,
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

    all_results = []

    # ------------------------------------------------------------
    # Test each threshold combination
    # ------------------------------------------------------------

    for experiment_number, config in enumerate(
        THRESHOLDS,
        start=1,
    ):

        print("\n" + "-" * 80)

        print(
            f"Experiment {experiment_number}/{len(THRESHOLDS)}"
        )

        print(
            "window_size =",
            config["window_size"],
        )

        print(
            "min_normalized_change =",
            config["min_normalized_change"],
        )

        print(
            "min_r_squared =",
            config["min_r_squared"],
        )

        detection = analyze_sensor_anomalies(
            data,
            features=FEATURES,
            window_size=config["window_size"],
            min_normalized_change=(
                config["min_normalized_change"]
            ),
            min_r_squared=(
                config["min_r_squared"]
            ),
        )

        # --------------------------------------------------------
        # Evaluate every feature independently.
        # --------------------------------------------------------

        for feature in FEATURES:

            feature_detection = detection[
                detection["feature"] == feature
            ][
                [
                    "timestamp",
                    "sensor_id",
                    "observable_drift_detected",
                ]
            ].copy()

            feature_detection = (
                feature_detection
                .drop_duplicates(
                    [
                        "timestamp",
                        "sensor_id",
                    ]
                )
            )

            evaluation_data = data[
                [
                    "timestamp",
                    "sensor_id",
                    f"{feature}_cross_sensor_anomaly",
                    f"{feature}_gradual_drift",
                ]
            ].merge(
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

            ground_truth = (
                evaluation_data[
                    f"{feature}_cross_sensor_anomaly"
                ]
                .fillna(False)
                .astype(bool)
                |
                evaluation_data[
                    f"{feature}_gradual_drift"
                ]
                .fillna(False)
                .astype(bool)
            )

            detected = evaluation_data[
                "observable_drift_detected"
            ]

            tp = int(
                (ground_truth & detected).sum()
            )

            fp = int(
                (~ground_truth & detected).sum()
            )

            fn = int(
                (ground_truth & ~detected).sum()
            )

            tn = int(
                (~ground_truth & ~detected).sum()
            )

            precision = (
                tp / (tp + fp)
                if tp + fp > 0
                else 0.0
            )

            recall = (
                tp / (tp + fn)
                if tp + fn > 0
                else 0.0
            )

            f1 = (
                2 * precision * recall
                / (precision + recall)
                if precision + recall > 0
                else 0.0
            )

            fpr = (
                fp / (fp + tn)
                if fp + tn > 0
                else 0.0
            )

            all_results.append({
                "experiment": experiment_number,
                "window_size": config[
                    "window_size"
                ],
                "min_normalized_change": config[
                    "min_normalized_change"
                ],
                "min_r_squared": config[
                    "min_r_squared"
                ],
                "feature": feature,
                "true_positive": tp,
                "false_positive": fp,
                "false_negative": fn,
                "true_negative": tn,
                "precision": precision,
                "recall": recall,
                "f1_score": f1,
                "false_positive_rate": fpr,
                "ground_truth_fault_records":
                    int(ground_truth.sum()),
                "detected_records":
                    int(detected.sum()),
            })

        # --------------------------------------------------------
        # Experiment summary
        # --------------------------------------------------------

        experiment_results = [
            row
            for row in all_results
            if row["experiment"]
            == experiment_number
        ]

        mean_f1 = sum(
            row["f1_score"]
            for row in experiment_results
        ) / len(experiment_results)

        mean_fpr = sum(
            row["false_positive_rate"]
            for row in experiment_results
        ) / len(experiment_results)

        total_detections = sum(
            row["detected_records"]
            for row in experiment_results
        )

        print(
            "Average F1:",
            round(mean_f1, 4),
        )

        print(
            "Average false-positive rate:",
            round(mean_fpr, 4),
        )

        print(
            "Total detections:",
            total_detections,
        )

    # ------------------------------------------------------------
    # Save results
    # ------------------------------------------------------------

    results = pd.DataFrame(
        all_results
    )

    os.makedirs(
        os.path.dirname(
            OUTPUT_FILE
        ),
        exist_ok=True,
    )

    results.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    # ------------------------------------------------------------
    # Summary table
    # ------------------------------------------------------------

    summary = (
        results
        .groupby(
            [
                "experiment",
                "window_size",
                "min_normalized_change",
                "min_r_squared",
            ],
            as_index=False,
        )
        .agg(
            mean_precision=(
                "precision",
                "mean",
            ),
            mean_recall=(
                "recall",
                "mean",
            ),
            mean_f1=(
                "f1_score",
                "mean",
            ),
            mean_false_positive_rate=(
                "false_positive_rate",
                "mean",
            ),
            total_detections=(
                "detected_records",
                "sum",
            ),
        )
    )

    print("\n" + "=" * 80)
    print("THRESHOLD SENSITIVITY SUMMARY")
    print("=" * 80)

    print(
        summary.to_string(
            index=False
        )
    )

    print("\n" + "=" * 80)
    print("THRESHOLD EXPERIMENT COMPLETED")
    print("=" * 80)

    print(
        "Results saved to:",
        OUTPUT_FILE,
    )


if __name__ == "__main__":
    main()