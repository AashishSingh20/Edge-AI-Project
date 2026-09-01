import os
import numpy as np
import pandas as pd


SENSOR_FILE = "data/processed/weather_with_anomalies.csv"
REFERENCE_FILE = "data/processed/weather_cleaned.csv"
OUTPUT_FILE = "results/median_aggregation_evaluation.csv"

FEATURES = [
    "temperature_c",
    "dew_point_c",
    "relative_humidity",
    "wind_speed_kmh",
    "sea_level_pressure_hpa",
]


def calculate_metrics(reference, predicted):
    valid = reference.notna() & predicted.notna()

    reference = reference[valid].to_numpy(dtype=float)
    predicted = predicted[valid].to_numpy(dtype=float)

    if len(reference) == 0:
        return np.nan, np.nan, np.nan, 0

    errors = predicted - reference

    mae = np.mean(np.abs(errors))
    rmse = np.sqrt(np.mean(errors ** 2))

    ss_res = np.sum(errors ** 2)
    ss_tot = np.sum((reference - np.mean(reference)) ** 2)

    if ss_tot == 0:
        r2 = np.nan
    else:
        r2 = 1 - (ss_res / ss_tot)

    return mae, rmse, r2, len(reference)


def main():

    print("=" * 72)
    print("MEDIAN AGGREGATION EVALUATION")
    print("=" * 72)

    # ---------------------------------------------------------
    # 1. Load datasets
    # ---------------------------------------------------------
    print("\n[1/4] Loading datasets...")

    sensor_data = pd.read_csv(
        SENSOR_FILE,
        low_memory=False
    )

    reference = pd.read_csv(
        REFERENCE_FILE,
        low_memory=False
    )

    print(f"Sensor records: {len(sensor_data)}")
    print(f"Reference records: {len(reference)}")

    # ---------------------------------------------------------
    # 2. Prepare timestamps
    # ---------------------------------------------------------
    print("\n[2/4] Preparing timestamps...")

    sensor_data["timestamp"] = pd.to_datetime(
        sensor_data["timestamp"],
        errors="coerce"
    )

    reference["timestamp"] = pd.to_datetime(
        reference["timestamp"],
        errors="coerce"
    )

    sensor_data = sensor_data.dropna(subset=["timestamp"])
    reference = reference.dropna(subset=["timestamp"])

    # ---------------------------------------------------------
    # 3. Median aggregation
    # ---------------------------------------------------------
    print("\n[3/4] Performing median aggregation...")

    median_data = (
        sensor_data
        .groupby("timestamp")[FEATURES]
        .median()
        .reset_index()
    )

    print(f"Median aggregated timestamps: {len(median_data)}")

    # ---------------------------------------------------------
    # 4. Align and evaluate
    # ---------------------------------------------------------
    print("\n[4/4] Aligning with reference and calculating metrics...")

    merged = pd.merge(
        reference[["timestamp"] + FEATURES],
        median_data,
        on="timestamp",
        how="inner",
        suffixes=("_reference", "_median")
    )

    print(f"Matched timestamps: {len(merged)}")

    results = []

    for feature in FEATURES:

        mae, rmse, r2, valid_records = calculate_metrics(
            merged[f"{feature}_reference"],
            merged[f"{feature}_median"]
        )

        results.append({
            "feature": feature,
            "method": "median",
            "mae": mae,
            "rmse": rmse,
            "r_squared": r2,
            "valid_records": valid_records
        })

        print(
            f"{feature}: "
            f"MAE={mae:.6f}, "
            f"RMSE={rmse:.6f}, "
            f"R²={r2:.6f}"
        )

    results_df = pd.DataFrame(results)

    # ---------------------------------------------------------
    # Save results
    # ---------------------------------------------------------
    os.makedirs("results", exist_ok=True)

    results_df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\n" + "=" * 72)
    print("MEDIAN AGGREGATION RESULTS")
    print("=" * 72)

    print(results_df.to_string(index=False))

    print("\n" + "=" * 72)
    print("MEDIAN EVALUATION COMPLETED")
    print("=" * 72)

    print(f"Results saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()