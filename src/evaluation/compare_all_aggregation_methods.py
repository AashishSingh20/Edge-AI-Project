import os

import numpy as np
import pandas as pd

from src.reliability.reliability_score import (
    calculate_fixed_reliability,
)

from src.aggregation.resilient_aggregation import (
    resilient_aggregate,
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

ADAPTIVE_FILE = (
    "results/edge_ai_aggregated_output.csv"
)

OUTPUT_FILE = (
    "results/aggregation_all_methods_comparison.csv"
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
    reference: pd.Series,
    prediction: pd.Series,
) -> dict:
    """
    Calculate MAE, RMSE, and R-squared.
    """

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
            "valid_records": 0,
        }

    errors = y_true - y_pred

    mae = np.mean(
        np.abs(errors)
    )

    rmse = np.sqrt(
        np.mean(errors ** 2)
    )

    ss_res = np.sum(
        errors ** 2
    )

    ss_tot = np.sum(
        (y_true - np.mean(y_true)) ** 2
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
        "valid_records": int(len(y_true)),
    }


# ================================================================
# Simple mean aggregation
# ================================================================

def calculate_mean_aggregation(
    sensor_data: pd.DataFrame,
) -> pd.DataFrame:
    """
    Calculate conventional arithmetic mean
    across available sensor readings.
    """

    result = pd.DataFrame(
        {
            "timestamp": sorted(
                sensor_data["timestamp"]
                .unique()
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

def calculate_fixed_aggregation(
    faulted_sensor_data: pd.DataFrame,
) -> pd.DataFrame:
    """
    Calculate aggregation using the project's
    established fixed reliability rules.

    Rules:

        normal              -> 1.0
        gradual drift       -> 0.4
        cross-sensor fault  -> 0.0
        unavailable         -> 0.0
    """

    weighted_data = (
        calculate_fixed_reliability(
            faulted_sensor_data
        )
    )

    aggregation_columns = []

    for feature in FEATURES:

        aggregated = resilient_aggregate(
            data=weighted_data,
            feature=feature,
            weight_column="reliability_weight",
        )

        aggregated.name = (
            f"{feature}_fixed"
        )

        aggregation_columns.append(
            aggregated
        )

    result = pd.concat(
        aggregation_columns,
        axis=1,
    )

    result.index.name = "timestamp"

    return result.reset_index()


# ================================================================
# Main
# ================================================================

def main():

    print("=" * 75)
    print("ALL AGGREGATION METHODS COMPARISON")
    print("=" * 75)

    # ------------------------------------------------------------
    # 1. Load datasets
    # ------------------------------------------------------------

    print("\n[1/6] Loading datasets...")

    reference = pd.read_csv(
        REFERENCE_FILE
    )

    faulted_sensor_data = pd.read_csv(
        FAULTED_SENSOR_FILE,
        low_memory=False,
    )

    adaptive = pd.read_csv(
        ADAPTIVE_FILE
    )

    print(
        "Reference:",
        reference.shape
    )

    print(
        "Faulted sensor data:",
        faulted_sensor_data.shape
    )

    print(
        "Adaptive output:",
        adaptive.shape
    )

    # ------------------------------------------------------------
    # 2. Prepare timestamps
    # ------------------------------------------------------------

    print("\n[2/6] Preparing timestamps...")

    reference["timestamp"] = pd.to_datetime(
        reference["timestamp"],
        errors="raise",
    )

    faulted_sensor_data["timestamp"] = (
        pd.to_datetime(
            faulted_sensor_data["timestamp"],
            errors="raise",
        )
    )

    adaptive["timestamp"] = pd.to_datetime(
        adaptive["timestamp"],
        errors="raise",
    )

    # ------------------------------------------------------------
    # 3. Calculate simple mean
    # ------------------------------------------------------------

    print("\n[3/6] Calculating simple mean...")

    mean_aggregation = (
        calculate_mean_aggregation(
            faulted_sensor_data
        )
    )

    # ------------------------------------------------------------
    # 4. Calculate fixed reliability
    # ------------------------------------------------------------

    print(
        "\n[4/6] Calculating fixed reliability..."
    )

    fixed_aggregation = (
        calculate_fixed_aggregation(
            faulted_sensor_data
        )
    )

    # ------------------------------------------------------------
    # 5. Align all methods
    # ------------------------------------------------------------

    print(
        "\n[5/6] Aligning aggregation results..."
    )

    comparison = reference[
        [
            "timestamp",
            *FEATURES,
        ]
    ].merge(
        mean_aggregation,
        on="timestamp",
        how="inner",
        validate="one_to_one",
    )

    comparison = comparison.merge(
        fixed_aggregation,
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

    print(
        "Matched timestamps:",
        len(comparison)
    )

    assert len(comparison) == len(
        reference
    )

    # ------------------------------------------------------------
    # 6. Calculate metrics
    # ------------------------------------------------------------

    print(
        "\n[6/6] Calculating metrics..."
    )

    results = []

    for feature in FEATURES:

        reference_values = comparison[
            feature
        ]

        methods = {
            "simple_mean": comparison[
                f"{feature}_mean"
            ],
            "fixed_reliability": comparison[
                f"{feature}_fixed"
            ],
            "adaptive_resilient": comparison[
                f"{feature}_resilient"
            ],
        }

        for method, prediction in methods.items():

            metrics = calculate_metrics(
                reference_values,
                prediction,
            )

            results.append({
                "feature": feature,
                "method": method,
                "mae": metrics["mae"],
                "rmse": metrics["rmse"],
                "r_squared": metrics[
                    "r_squared"
                ],
                "valid_records": metrics[
                    "valid_records"
                ],
            })

    results_df = pd.DataFrame(
        results
    )

    # ------------------------------------------------------------
    # Save
    # ------------------------------------------------------------

    os.makedirs(
        os.path.dirname(
            OUTPUT_FILE
        ),
        exist_ok=True,
    )

    results_df.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    # ------------------------------------------------------------
    # Display results
    # ------------------------------------------------------------

    print("\n" + "=" * 75)
    print("ALL METHODS — RESULTS")
    print("=" * 75)

    print(
        results_df.to_string(
            index=False
        )
    )

    # ------------------------------------------------------------
    # RMSE improvement summary
    # ------------------------------------------------------------

    print("\n" + "=" * 75)
    print("ADAPTIVE IMPROVEMENT OVER BASELINES")
    print("=" * 75)

    for feature in FEATURES:

        feature_results = results_df[
            results_df["feature"] == feature
        ]

        mean_rmse = feature_results.loc[
            feature_results["method"]
            == "simple_mean",
            "rmse",
        ].iloc[0]

        fixed_rmse = feature_results.loc[
            feature_results["method"]
            == "fixed_reliability",
            "rmse",
        ].iloc[0]

        adaptive_rmse = feature_results.loc[
            feature_results["method"]
            == "adaptive_resilient",
            "rmse",
        ].iloc[0]

        mean_improvement = (
            (
                mean_rmse
                - adaptive_rmse
            )
            / mean_rmse
            * 100
        )

        fixed_improvement = (
            (
                fixed_rmse
                - adaptive_rmse
            )
            / fixed_rmse
            * 100
        )

        print(
            f"\n{feature}"
        )

        print(
            f"  Adaptive vs Mean:  "
            f"{mean_improvement:.2f}% RMSE improvement"
        )

        print(
            f"  Adaptive vs Fixed: "
            f"{fixed_improvement:.2f}% RMSE improvement"
        )

    print("\n" + "=" * 75)
    print("COMPARISON COMPLETED")
    print("=" * 75)

    print(
        "Results saved to:",
        OUTPUT_FILE
    )


if __name__ == "__main__":
    main()