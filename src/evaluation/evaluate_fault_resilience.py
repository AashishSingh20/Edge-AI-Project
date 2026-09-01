import os
import numpy as np
import pandas as pd

from src.reliability.reliability_score import calculate_fixed_reliability
from src.aggregation.resilient_aggregation import resilient_aggregate


REFERENCE_FILE = "data/processed/weather_cleaned.csv"
FAULTED_FILE = "data/processed/weather_with_anomalies.csv"
ADAPTIVE_FILE = "results/edge_ai_aggregated_output.csv"

OUTPUT_FILE = "results/fault_resilience_evaluation.csv"

FEATURES = [
    "temperature_c",
    "dew_point_c",
    "relative_humidity",
    "wind_speed_kmh",
    "sea_level_pressure_hpa",
]


def calculate_metrics(y_true, y_pred):
    valid = y_true.notna() & y_pred.notna()

    y_true = y_true[valid].to_numpy(dtype=float)
    y_pred = y_pred[valid].to_numpy(dtype=float)

    if len(y_true) == 0:
        return np.nan, np.nan, np.nan, 0

    error = y_true - y_pred

    mae = np.mean(np.abs(error))
    rmse = np.sqrt(np.mean(error ** 2))

    ss_res = np.sum(error ** 2)
    ss_tot = np.sum(
        (y_true - np.mean(y_true)) ** 2
    )

    r_squared = (
        1 - ss_res / ss_tot
        if ss_tot > 0
        else np.nan
    )

    return (
        float(mae),
        float(rmse),
        float(r_squared),
        int(len(y_true)),
    )


def classify_fault_condition(row):
    """
    Determine the dominant fault condition for a sensor timestamp.
    """

    if row["communication_gap"] == 1:
        return "communication_gap"

    if row["isolated_missing"] == 1:
        return "isolated_missing"

    if row["fault_injected"] == 1:
        return "injected_fault"

    if row["missing_reading"] == 1:
        return "missing_reading"

    return "normal"


def main():

    print("=" * 75)
    print("FAULT RESILIENCE EVALUATION")
    print("=" * 75)

    # ============================================================
    # 1. Load data
    # ============================================================

    print("\n[1/6] Loading datasets...")

    reference = pd.read_csv(
        REFERENCE_FILE
    )

    faulted = pd.read_csv(
        FAULTED_FILE,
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
        faulted.shape
    )

    print(
        "Adaptive output:",
        adaptive.shape
    )

    # ============================================================
    # 2. Prepare timestamps
    # ============================================================

    print("\n[2/6] Preparing timestamps...")

    reference["timestamp"] = pd.to_datetime(
        reference["timestamp"],
        errors="raise",
    )

    faulted["timestamp"] = pd.to_datetime(
        faulted["timestamp"],
        errors="raise",
    )

    adaptive["timestamp"] = pd.to_datetime(
        adaptive["timestamp"],
        errors="raise",
    )

    # ============================================================
    # 3. Create fault-condition labels
    # ============================================================

    print(
        "\n[3/6] Classifying fault conditions..."
    )

    fault_columns = [
        "fault_injected",
        "isolated_missing",
        "communication_gap",
        "missing_reading",
    ]

    for column in fault_columns:

        if column not in faulted.columns:
            faulted[column] = 0

        faulted[column] = (
            pd.to_numeric(
                faulted[column],
                errors="coerce",
            )
            .fillna(0)
            .astype(int)
        )

    faulted["fault_condition"] = (
        faulted.apply(
            classify_fault_condition,
            axis=1,
        )
    )

    condition_counts = (
        faulted["fault_condition"]
        .value_counts()
    )

    print("\nFault condition counts:")

    print(
        condition_counts.to_string()
    )

    # ============================================================
    # 4. Build timestamp-level fault condition
    # ============================================================

    print(
        "\n[4/6] Building timestamp-level fault map..."
    )

    condition_priority = {
        "normal": 0,
        "missing_reading": 1,
        "isolated_missing": 2,
        "communication_gap": 3,
        "injected_fault": 4,
    }

    faulted["condition_priority"] = (
        faulted["fault_condition"]
        .map(condition_priority)
    )

    timestamp_conditions = (
        faulted
        .groupby("timestamp")[
            [
                "fault_condition",
                "condition_priority",
            ]
        ]
        .apply(
            lambda group: group.loc[
                group["condition_priority"].idxmax(),
                "fault_condition",
            ]
        )
        .rename("fault_condition")
        .reset_index()
    )

    # ============================================================
    # 5. Calculate aggregation methods
    # ============================================================

    print(
        "\n[5/6] Calculating aggregation methods..."
    )

    # -----------------------------
    # Median
    # -----------------------------

    median = (
        faulted
        .groupby("timestamp")[FEATURES]
        .median()
        .reset_index()
    )

    median = median.rename(
        columns={
            feature: f"{feature}_median"
            for feature in FEATURES
        }
    )

    # -----------------------------
    # Fixed reliability
    # -----------------------------

    print(
        "Calculating fixed reliability aggregation..."
    )

    weighted = calculate_fixed_reliability(
        faulted
    )

    fixed_series = []

    for feature in FEATURES:

        result = resilient_aggregate(
            data=weighted,
            feature=feature,
            weight_column="reliability_weight",
        )

        result.name = f"{feature}_fixed"

        fixed_series.append(result)

    fixed = pd.concat(
        fixed_series,
        axis=1,
    )

    fixed.index.name = "timestamp"

    fixed = fixed.reset_index()

    # -----------------------------
    # Merge all methods
    # -----------------------------

    comparison = reference[
        ["timestamp"] + FEATURES
    ].merge(
        timestamp_conditions,
        on="timestamp",
        how="inner",
        validate="one_to_one",
    )

    comparison = comparison.merge(
        median,
        on="timestamp",
        how="inner",
        validate="one_to_one",
    )

    comparison = comparison.merge(
        fixed,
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

    # ============================================================
    # 6. Evaluate each fault condition
    # ============================================================

    print(
        "\n[6/6] Evaluating resilience..."
    )

    results = []

    methods = {
        "median": lambda feature:
            comparison[f"{feature}_median"],

        "fixed_reliability": lambda feature:
            comparison[f"{feature}_fixed"],

        "adaptive_resilient": lambda feature:
            comparison[f"{feature}_resilient"],
    }

    conditions = [
        "normal",
        "missing_reading",
        "isolated_missing",
        "communication_gap",
        "injected_fault",
    ]

    for condition in conditions:

        subset = comparison[
            comparison["fault_condition"]
            == condition
        ]

        print(
            f"\nCondition: {condition}"
        )

        print(
            "Records:",
            len(subset)
        )

        if len(subset) == 0:
            continue

        for feature in FEATURES:

            y_true = subset[feature]

            for method, prediction_func in methods.items():

                y_pred = prediction_func(
                    feature
                ).loc[
                    subset.index
                ]

                mae, rmse, r2, valid = (
                    calculate_metrics(
                        y_true,
                        y_pred,
                    )
                )

                results.append({
                    "fault_condition": condition,
                    "feature": feature,
                    "method": method,
                    "mae": mae,
                    "rmse": rmse,
                    "r_squared": r2,
                    "valid_records": valid,
                })

    results_df = pd.DataFrame(
        results
    )

    # ============================================================
    # Save
    # ============================================================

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

    # ============================================================
    # Display summary
    # ============================================================

    print("\n" + "=" * 75)
    print("FAULT RESILIENCE RESULTS")
    print("=" * 75)

    print(
        results_df.to_string(
            index=False
        )
    )

    print("\n" + "=" * 75)
    print("AVERAGE RMSE BY FAULT CONDITION")
    print("=" * 75)

    summary = (
        results_df
        .groupby(
            [
                "fault_condition",
                "method",
            ]
        )["rmse"]
        .mean()
        .unstack()
    )

    print(
        summary.to_string()
    )

    print("\n" + "=" * 75)
    print("FAULT RESILIENCE EVALUATION COMPLETED")
    print("=" * 75)

    print(
        "Results saved to:",
        OUTPUT_FILE
    )


if __name__ == "__main__":
    main()