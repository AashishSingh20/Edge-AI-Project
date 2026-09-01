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
    "results/aggregation_all_methods_with_median.csv"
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

    result = pd.DataFrame(
        {
            "timestamp": sorted(
                sensor_data["timestamp"].unique()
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
# Median aggregation
# ================================================================

def calculate_median_aggregation(
    sensor_data: pd.DataFrame,
) -> pd.DataFrame:

    result = pd.DataFrame(
        {
            "timestamp": sorted(
                sensor_data["timestamp"].unique()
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
# Fixed reliability aggregation
# ================================================================

def calculate_fixed_aggregation(
    faulted_sensor_data: pd.DataFrame,
) -> pd.DataFrame:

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
    print("ALL AGGREGATION METHODS + MEDIAN COMPARISON")
    print("=" * 75)

    # ------------------------------------------------------------
    # 1. Load datasets
    # ------------------------------------------------------------

    print("\n[1/7] Loading datasets...")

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

    print("\n[2/7] Preparing timestamps...")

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

    print("\n[3/7] Calculating simple mean...")

    mean_aggregation = (
        calculate_mean_aggregation(
            faulted_sensor_data
        )
    )

    # ------------------------------------------------------------
    # 4. Calculate median
    # ------------------------------------------------------------

    print("\n[4/7] Calculating median...")

    median_aggregation = (
        calculate_median_aggregation(
            faulted_sensor_data
        )
    )

    # ------------------------------------------------------------
    # 5. Calculate fixed reliability
    # ------------------------------------------------------------

    print(
        "\n[5/7] Calculating fixed reliability..."
    )

    fixed_aggregation = (
        calculate_fixed_aggregation(
            faulted_sensor_data
        )
    )

    # ------------------------------------------------------------
    # 6. Align all methods
    # ------------------------------------------------------------

    print(
        "\n[6/7] Aligning aggregation results..."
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
        median_aggregation,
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
    # 7. Calculate metrics
    # ------------------------------------------------------------

    print(
        "\n[7/7] Calculating metrics..."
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

            "median": comparison[
                f"{feature}_median"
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
    print("ALL METHODS + MEDIAN — RESULTS")
    print("=" * 75)

    print(
        results_df.to_string(
            index=False
        )
    )

    # ------------------------------------------------------------
    # Best method by feature
    # ------------------------------------------------------------

    print("\n" + "=" * 75)
    print("BEST METHOD BY FEATURE — RMSE")
    print("=" * 75)

    for feature in FEATURES:

        feature_results = results_df[
            results_df["feature"] == feature
        ]

        best = feature_results.loc[
            feature_results["rmse"].idxmin()
        ]

        print(
            f"\n{feature}"
        )

        print(
            f"  Best method: {best['method']}"
        )

        print(
            f"  RMSE: {best['rmse']:.6f}"
        )

        print(
            f"  MAE: {best['mae']:.6f}"
        )

        print(
            f"  R²: {best['r_squared']:.6f}"
        )

    # ------------------------------------------------------------
    # Overall average comparison
    # ------------------------------------------------------------

    print("\n" + "=" * 75)
    print("OVERALL METHOD COMPARISON")
    print("=" * 75)

    overall = (
        results_df
        .groupby("method")
        .agg(
            mean_mae=("mae", "mean"),
            mean_rmse=("rmse", "mean"),
            mean_r_squared=("r_squared", "mean"),
        )
        .sort_values("mean_rmse")
    )

    print(
        overall.to_string()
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