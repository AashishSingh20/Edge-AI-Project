import os

import numpy as np
import pandas as pd


# ================================================================
# Configuration
# ================================================================

REFERENCE_FILE = (
    "data/processed/weather_cleaned.csv"
)

SENSOR_FILE = (
    "data/simulated/simulated_sensor_data.csv"
)

ADAPTIVE_FILE = (
    "results/edge_ai_aggregated_output.csv"
)

OUTPUT_FILE = (
    "results/aggregation_method_comparison.csv"
)

FEATURES = [
    "temperature_c",
    "dew_point_c",
    "relative_humidity",
    "wind_speed_kmh",
    "sea_level_pressure_hpa",
]


# ================================================================
# Metric calculation
# ================================================================

def calculate_metrics(
    reference,
    prediction,
):
    valid = (
        reference.notna()
        & prediction.notna()
    )

    y_true = reference[valid].to_numpy(
        dtype=float
    )

    y_pred = prediction[valid].to_numpy(
        dtype=float
    )

    if len(y_true) == 0:
        return {
            "mae": np.nan,
            "rmse": np.nan,
            "r_squared": np.nan,
        }

    error = y_true - y_pred

    mae = np.mean(
        np.abs(error)
    )

    rmse = np.sqrt(
        np.mean(error ** 2)
    )

    ss_res = np.sum(
        error ** 2
    )

    ss_tot = np.sum(
        (y_true - np.mean(y_true)) ** 2
    )

    r_squared = (
        1.0 - ss_res / ss_tot
        if ss_tot > 0
        else np.nan
    )

    return {
        "mae": float(mae),
        "rmse": float(rmse),
        "r_squared": float(r_squared),
    }


# ================================================================
# Simple mean aggregation
# ================================================================

def mean_aggregate(
    sensor_data,
    feature,
):
    """
    Conventional arithmetic mean across
    available sensor readings.
    """

    return (
        sensor_data
        .groupby("timestamp")[feature]
        .mean()
    )


# ================================================================
# Main
# ================================================================

def main():

    print("=" * 70)
    print("AGGREGATION METHOD COMPARISON")
    print("=" * 70)

    # ------------------------------------------------------------
    # 1. Load datasets
    # ------------------------------------------------------------

    print("\n[1/5] Loading datasets...")

    reference = pd.read_csv(
        REFERENCE_FILE
    )

    sensor_data = pd.read_csv(
        SENSOR_FILE
    )

    adaptive = pd.read_csv(
        ADAPTIVE_FILE
    )

    print(
        "Reference:",
        reference.shape
    )

    print(
        "Sensor data:",
        sensor_data.shape
    )

    print(
        "Adaptive output:",
        adaptive.shape
    )

    # ------------------------------------------------------------
    # 2. Prepare timestamps
    # ------------------------------------------------------------

    print("\n[2/5] Preparing timestamps...")

    reference["timestamp"] = pd.to_datetime(
        reference["timestamp"],
        errors="raise",
    )

    sensor_data["timestamp"] = pd.to_datetime(
        sensor_data["timestamp"],
        errors="raise",
    )

    adaptive["timestamp"] = pd.to_datetime(
        adaptive["timestamp"],
        errors="raise",
    )

    # ------------------------------------------------------------
    # 3. Build mean baseline
    # ------------------------------------------------------------

    print("\n[3/5] Calculating mean baseline...")

    mean_results = pd.DataFrame(
        index=reference["timestamp"]
    )

    mean_results.index.name = "timestamp"

    for feature in FEATURES:

        mean_results[
            f"{feature}_mean"
        ] = (
            mean_aggregate(
                sensor_data,
                feature,
            )
        )

    mean_results = (
        mean_results
        .reset_index()
    )

    # ------------------------------------------------------------
    # 4. Align all methods with reference
    # ------------------------------------------------------------

    print("\n[4/5] Comparing methods...")

    comparison = reference[
        [
            "timestamp",
            *FEATURES,
        ]
    ].merge(
        mean_results,
        on="timestamp",
        how="inner",
        validate="one_to_one",
    )

    comparison = comparison.merge(
        adaptive,
        on="timestamp",
        how="inner",
        validate="one_to_one",
    )

    assert len(comparison) == len(
        reference
    )

    print(
        "Matched timestamps:",
        len(comparison)
    )

    # ------------------------------------------------------------
    # 5. Calculate metrics
    # ------------------------------------------------------------

    rows = []

    for feature in FEATURES:

        reference_values = comparison[
            feature
        ]

        mean_values = comparison[
            f"{feature}_mean"
        ]

        adaptive_values = comparison[
            f"{feature}_resilient"
        ]

        mean_metrics = calculate_metrics(
            reference_values,
            mean_values,
        )

        adaptive_metrics = calculate_metrics(
            reference_values,
            adaptive_values,
        )

        rows.append({
            "feature": feature,
            "method": "simple_mean",
            "mae": mean_metrics["mae"],
            "rmse": mean_metrics["rmse"],
            "r_squared": mean_metrics[
                "r_squared"
            ],
        })

        rows.append({
            "feature": feature,
            "method": "adaptive_resilient",
            "mae": adaptive_metrics["mae"],
            "rmse": adaptive_metrics["rmse"],
            "r_squared": adaptive_metrics[
                "r_squared"
            ],
        })

    results = pd.DataFrame(
        rows
    )

    # ------------------------------------------------------------
    # Save results
    # ------------------------------------------------------------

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
    # Display
    # ------------------------------------------------------------

    print("\n" + "=" * 70)
    print("COMPARISON RESULTS")
    print("=" * 70)

    print(
        results.to_string(
            index=False
        )
    )

    print("\n" + "=" * 70)
    print("COMPARISON COMPLETED")
    print("=" * 70)

    print(
        "Results saved to:",
        OUTPUT_FILE
    )


if __name__ == "__main__":
    main()