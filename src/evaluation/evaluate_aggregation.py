import os

import numpy as np
import pandas as pd


# ================================================================
# Configuration
# ================================================================

REFERENCE_FILE = (
    "data/processed/weather_cleaned.csv"
)

AGGREGATED_FILE = (
    "results/edge_ai_aggregated_output.csv"
)

OUTPUT_FILE = (
    "results/aggregation_evaluation.csv"
)

FEATURES = [
    "temperature_c",
    "dew_point_c",
    "relative_humidity",
    "wind_speed_kmh",
    "sea_level_pressure_hpa",
]


# ================================================================
# Evaluation utilities
# ================================================================

def calculate_metrics(
    reference: pd.Series,
    prediction: pd.Series,
) -> dict:
    """
    Calculate MAE, RMSE, and R-squared.

    Parameters
    ----------
    reference:
        Ground-truth/reference values.

    prediction:
        Aggregated predicted values.

    Returns
    -------
    dict
        Evaluation metrics.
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
# Main evaluation
# ================================================================

def main():

    print("=" * 70)
    print("EDGE AI AGGREGATION EVALUATION")
    print("=" * 70)

    # ------------------------------------------------------------
    # 1. Load reference data
    # ------------------------------------------------------------

    print("\n[1/4] Loading reference data...")

    reference = pd.read_csv(
        REFERENCE_FILE
    )

    aggregated = pd.read_csv(
        AGGREGATED_FILE
    )

    print(
        "Reference shape:",
        reference.shape
    )

    print(
        "Aggregated shape:",
        aggregated.shape
    )

    # ------------------------------------------------------------
    # 2. Prepare timestamps
    # ------------------------------------------------------------

    print("\n[2/4] Aligning timestamps...")

    reference["timestamp"] = pd.to_datetime(
        reference["timestamp"],
        errors="raise",
    )

    aggregated["timestamp"] = pd.to_datetime(
        aggregated["timestamp"],
        errors="raise",
    )

    # Ensure one record per timestamp.
    assert not reference[
        "timestamp"
    ].duplicated().any()

    assert not aggregated[
        "timestamp"
    ].duplicated().any()

    # ------------------------------------------------------------
    # 3. Merge reference and aggregation
    # ------------------------------------------------------------

    comparison = reference[
        [
            "timestamp",
            *FEATURES,
        ]
    ].merge(
        aggregated,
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

    assert len(comparison) == len(
        aggregated
    )

    # ------------------------------------------------------------
    # 4. Calculate metrics
    # ------------------------------------------------------------

    print("\n[3/4] Calculating evaluation metrics...")

    results = []

    for feature in FEATURES:

        aggregated_feature = (
            f"{feature}_resilient"
        )

        metrics = calculate_metrics(
            reference=comparison[
                feature
            ],
            prediction=comparison[
                aggregated_feature
            ],
        )

        results.append({
            "feature": feature,
            "mae": metrics["mae"],
            "rmse": metrics["rmse"],
            "r_squared": metrics["r_squared"],
            "valid_records": metrics[
                "valid_records"
            ],
        })

    evaluation = pd.DataFrame(
        results
    )

    # ------------------------------------------------------------
    # Save evaluation
    # ------------------------------------------------------------

    os.makedirs(
        os.path.dirname(
            OUTPUT_FILE
        ),
        exist_ok=True,
    )

    evaluation.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    # ------------------------------------------------------------
    # Display results
    # ------------------------------------------------------------

    print("\n[4/4] Evaluation results")
    print("-" * 70)

    print(
        evaluation.to_string(
            index=False
        )
    )

    print("\n" + "=" * 70)
    print("EVALUATION COMPLETED")
    print("=" * 70)

    print(
        "Evaluation saved to:",
        OUTPUT_FILE
    )


if __name__ == "__main__":
    main()