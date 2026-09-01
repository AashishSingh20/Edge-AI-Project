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
# Reuse the validated Hybrid V2 implementation
# ================================================================

from src.evaluation.evaluate_hybrid_v2 import (
    FEATURES,
    load_data,
    calculate_median_aggregation,
    calculate_mean_aggregation,
    calculate_fixed_reliability_aggregation,
    calculate_sensor_deviations,
    normalize_sensor_deviations,
    calculate_deviation_confidence,
    calculate_adaptive_weights,
    calculate_hybrid_v2_weights,
    calculate_hybrid_v2_aggregation,
    calculate_metrics,
)


# ================================================================
# Configuration
# ================================================================

RESULTS_DIR = os.path.join(
    PROJECT_ROOT,
    "results",
)

FAULT_ANALYSIS_FILE = os.path.join(
    RESULTS_DIR,
    "hybrid_v2_fault_condition_evaluation.csv",
)

FAULT_COMPARISON_FILE = os.path.join(
    RESULTS_DIR,
    "hybrid_v2_fault_condition_summary.csv",
)


# ================================================================
# Build timestamp-level condition masks
# ================================================================

def build_condition_masks(sensor_data: pd.DataFrame) -> pd.DataFrame:
    """
    Convert sensor-level fault/anomaly labels into timestamp-level
    evaluation conditions.

    Conditions are intentionally allowed to overlap because a single
    timestamp may contain more than one type of sensor event.

    Gradual drift is treated as a persistent background condition:
    sensor_3 has gradual drift throughout the dataset. Therefore it is
    NOT used to define the clean/no-transient-fault subset.
    """

    required_columns = {
        "timestamp",
        "fault_injected",
        "isolated_missing",
        "communication_gap",
        "cross_sensor_anomaly",
        "gradual_drift",
    }

    missing = required_columns - set(sensor_data.columns)

    if missing:
        raise ValueError(
            "Missing required fault/anomaly columns: "
            f"{sorted(missing)}"
        )

    data = sensor_data.copy()

    boolean_columns = [
        "fault_injected",
        "isolated_missing",
        "communication_gap",
        "cross_sensor_anomaly",
        "gradual_drift",
    ]

    for column in boolean_columns:
        data[column] = (
            data[column]
            .fillna(False)
            .astype(bool)
        )

    grouped = (
        data.groupby("timestamp")
        .agg(
            fault_injected=("fault_injected", "any"),
            isolated_missing=("isolated_missing", "any"),
            communication_gap=("communication_gap", "any"),
            cross_sensor_anomaly=("cross_sensor_anomaly", "any"),
            gradual_drift=("gradual_drift", "any"),
        )
        .reset_index()
    )

    # No transient fault condition.
    # Gradual drift is intentionally excluded because it is persistent
    # in sensor_3 across the dataset.
    grouped["no_transient_fault"] = ~(
        grouped["fault_injected"]
        | grouped["isolated_missing"]
        | grouped["communication_gap"]
        | grouped["cross_sensor_anomaly"]
    )

    # All timestamps with gradual drift evidence.
    grouped["gradual_drift_present"] = grouped[
        "gradual_drift"
    ]

    return grouped


# ================================================================
# Build complete timestamp-level prediction table
# ================================================================

def build_prediction_table(
    reference: pd.DataFrame,
    sensor_data: pd.DataFrame,
) -> pd.DataFrame:
    """
    Recreate the five already-established aggregation methods using
    the validated Hybrid V2 implementation.

    No algorithmic parameters are changed.
    """

    print("\nBuilding timestamp-level predictions...")

    median_aggregation = calculate_median_aggregation(
        sensor_data
    )

    mean_aggregation = calculate_mean_aggregation(
        sensor_data
    )

    fixed_aggregation = (
        calculate_fixed_reliability_aggregation(
            sensor_data
        )
    )

    # ------------------------------------------------------------
    # Existing validated adaptive aggregation
    # ------------------------------------------------------------

    adaptive_file = os.path.join(
        PROJECT_ROOT,
        "results",
        "edge_ai_aggregated_output.csv",
    )

    if not os.path.exists(adaptive_file):
        raise FileNotFoundError(
            "Existing adaptive aggregation output was not found:\n"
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

    expected_adaptive_columns = [
        "timestamp",
    ] + [
        f"{feature}_resilient"
        for feature in FEATURES
    ]

    missing_adaptive = [
        column
        for column in expected_adaptive_columns
        if column not in adaptive.columns
    ]

    if missing_adaptive:
        raise ValueError(
            "Existing adaptive aggregation is missing required "
            f"columns: {missing_adaptive}"
        )

    adaptive_selected = adaptive[
        expected_adaptive_columns
    ].copy()

    adaptive_selected = adaptive_selected.rename(
        columns={
            f"{feature}_resilient":
                f"{feature}_adaptive"
            for feature in FEATURES
        }
    )

    # ------------------------------------------------------------
    # Recreate the validated Hybrid V2 aggregation
    # ------------------------------------------------------------

    sensor_deviations = calculate_sensor_deviations(
        sensor_data,
        median_aggregation,
    )

    normalized_deviations = normalize_sensor_deviations(
        sensor_deviations
    )

    deviation_confidence = calculate_deviation_confidence(
        normalized_deviations
    )

    adaptive_weights = calculate_adaptive_weights(
        sensor_data
    )

    hybrid_v2_weights = calculate_hybrid_v2_weights(
        sensor_data,
        adaptive_weights,
        deviation_confidence,
    )

    hybrid_v2_aggregation = calculate_hybrid_v2_aggregation(
        sensor_data,
        hybrid_v2_weights,
    )

    # ------------------------------------------------------------
    # Merge all timestamp-level predictions
    # ------------------------------------------------------------

    comparison = reference[
        [
            "timestamp",
            *FEATURES,
        ]
    ].copy()

    comparison = comparison.merge(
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
        adaptive_selected,
        on="timestamp",
        how="inner",
        validate="one_to_one",
    )

    hybrid_selected = (
        hybrid_v2_aggregation[
            [
                "timestamp",
                *FEATURES,
            ]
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

    if len(comparison) != len(reference):
        raise ValueError(
            "Prediction timestamp alignment failed. "
            f"Reference={len(reference)}, "
            f"comparison={len(comparison)}"
        )

    return comparison


# ================================================================
# Condition-level evaluation
# ================================================================

def evaluate_fault_conditions(
    comparison: pd.DataFrame,
    condition_masks: pd.DataFrame,
) -> pd.DataFrame:
    """
    Calculate MAE, RMSE and R² for every method under every
    fault/anomaly condition.

    Conditions overlap intentionally.
    """

    comparison = comparison.merge(
        condition_masks,
        on="timestamp",
        how="inner",
        validate="one_to_one",
    )

    conditions = {
        "no_transient_fault": "no_transient_fault",
        "fault_injected": "fault_injected",
        "communication_gap": "communication_gap",
        "isolated_missing": "isolated_missing",
        "cross_sensor_anomaly": "cross_sensor_anomaly",
        "gradual_drift_present": "gradual_drift_present",
    }

    methods = {
        "simple_mean": "{feature}_mean",
        "median": "{feature}_median",
        "fixed_reliability": "{feature}_fixed",
        "adaptive_resilient": "{feature}_adaptive",
        "hybrid_v2": "{feature}_hybrid_v2",
    }

    rows = []

    for condition_name, condition_column in conditions.items():

        subset = comparison[
            comparison[condition_column]
        ].copy()

        for feature in FEATURES:

            reference_values = subset[
                feature
            ]

            for method, template in methods.items():

                prediction = subset[
                    template.format(
                        feature=feature
                    )
                ]

                metrics = calculate_metrics(
                    reference_values,
                    prediction,
                )

                rows.append(
                    {
                        "condition": condition_name,
                        "feature": feature,
                        "method": method,
                        "mae": metrics["mae"],
                        "rmse": metrics["rmse"],
                        "r_squared": metrics["r_squared"],
                        "valid_records": metrics[
                            "valid_records"
                        ],
                        "condition_records": len(subset),
                    }
                )

    return pd.DataFrame(rows)


# ================================================================
# Condition summary
# ================================================================

def create_condition_summary(
    results: pd.DataFrame,
) -> pd.DataFrame:

    summary = (
        results
        .groupby(
            [
                "condition",
                "method",
            ],
            as_index=False,
        )
        .agg(
            mean_mae=("mae", "mean"),
            mean_rmse=("rmse", "mean"),
            mean_r_squared=("r_squared", "mean"),
            total_valid_records=(
                "valid_records",
                "sum",
            ),
            feature_count=(
                "feature",
                "nunique",
            ),
        )
    )

    return summary.sort_values(
        [
            "condition",
            "mean_mae",
        ],
        ascending=[
            True,
            True,
        ],
    )


# ================================================================
# Main
# ================================================================

if __name__ == "__main__":

    print("=" * 75)
    print("HYBRID V2 FAULT-CONDITION EVALUATION")
    print("=" * 75)

    # ------------------------------------------------------------
    # Load the same validated datasets used by Hybrid V2
    # ------------------------------------------------------------

    reference, sensor_data = load_data()

    # ------------------------------------------------------------
    # Build timestamp-level condition labels
    # ------------------------------------------------------------

    print("\nBuilding fault-condition masks...")

    condition_masks = build_condition_masks(
        sensor_data
    )

    print(
        "\nTimestamp-level condition counts:"
    )

    for column in [
        "no_transient_fault",
        "fault_injected",
        "communication_gap",
        "isolated_missing",
        "cross_sensor_anomaly",
        "gradual_drift_present",
    ]:
        print(
            f"  {column}: "
            f"{int(condition_masks[column].sum())}"
        )

    # ------------------------------------------------------------
    # Build predictions
    # ------------------------------------------------------------

    comparison = build_prediction_table(
        reference,
        sensor_data,
    )

    print(
        "\nTimestamp-level prediction table ready."
    )

    print(
        "Prediction table shape:",
        comparison.shape,
    )

    # ------------------------------------------------------------
    # Evaluate conditions
    # ------------------------------------------------------------

    results = evaluate_fault_conditions(
        comparison,
        condition_masks,
    )

    summary = create_condition_summary(
        results
    )

    # ------------------------------------------------------------
    # Save detailed results
    # ------------------------------------------------------------

    os.makedirs(
        RESULTS_DIR,
        exist_ok=True,
    )

    results.to_csv(
        FAULT_ANALYSIS_FILE,
        index=False,
    )

    summary.to_csv(
        FAULT_COMPARISON_FILE,
        index=False,
    )

    # ------------------------------------------------------------
    # Display results
    # ------------------------------------------------------------

    print(
        "\n"
        + "=" * 75
    )

    print(
        "FAULT-CONDITION FEATURE RESULTS"
    )

    print(
        "=" * 75
    )

    print(
        results.to_string(
            index=False
        )
    )

    print(
        "\n"
        + "=" * 75
    )

    print(
        "FAULT-CONDITION METHOD SUMMARY"
    )

    print(
        "=" * 75
    )

    print(
        summary.to_string(
            index=False
        )
    )

    print(
        "\nFiles saved:"
    )

    print(
        FAULT_ANALYSIS_FILE
    )

    print(
        FAULT_COMPARISON_FILE
    )

    print(
        "\nFault-condition evaluation completed successfully."
    )
