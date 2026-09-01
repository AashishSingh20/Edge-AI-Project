import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


DATA_PATH = "data/processed/weather_with_anomalies.csv"


def normalize_binary(series):
    """
    Convert common boolean/binary representations to 0/1.
    """

    if series.dtype == bool:
        return series.astype(int)

    if pd.api.types.is_numeric_dtype(series):
        return series.fillna(0).astype(int)

    mapping = {
        "true": 1,
        "false": 0,
        "1": 1,
        "0": 0,
        "yes": 1,
        "no": 0,
    }

    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .map(mapping)
        .fillna(0)
        .astype(int)
    )


def main():

    print("=" * 80)
    print("EDGE-AI FAULT DETECTION METRICS")
    print("=" * 80)

    print("\n[1/5] Loading data...")

    df = pd.read_csv(DATA_PATH)

    print(f"Records: {len(df)}")

    required_columns = {
        "fault_injected",
        "cross_sensor_anomaly"
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    print("\n[2/5] Preparing ground truth and predictions...")

    y_true = normalize_binary(df["fault_injected"])
    y_pred = normalize_binary(df["cross_sensor_anomaly"])

    print(f"Actual faults: {y_true.sum()}")
    print(f"Detected sudden faults: {y_pred.sum()}")

    print("\n[3/5] Calculating detection metrics...")

    accuracy = accuracy_score(y_true, y_pred)

    precision = precision_score(
        y_true,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_true,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        y_pred,
        zero_division=0
    )

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    print("\n" + "=" * 80)
    print("DETECTION RESULTS")
    print("=" * 80)

    print(f"\nAccuracy : {accuracy:.6f}")
    print(f"Precision: {precision:.6f}")
    print(f"Recall   : {recall:.6f}")
    print(f"F1-score : {f1:.6f}")

    print("\nConfusion Matrix:")
    print("-----------------")
    print(f"True Negatives : {tn}")
    print(f"False Positives: {fp}")
    print(f"False Negatives: {fn}")
    print(f"True Positives : {tp}")

    print("\n[4/5] Fault distribution...")

    if "anomaly_type" in df.columns:

        print("\nAnomaly types:")
        print(
            df["anomaly_type"]
            .value_counts(dropna=False)
            .to_string()
        )

    print("\n[5/5] Saving results...")

    results = pd.DataFrame({
        "metric": [
            "accuracy",
            "precision",
            "recall",
            "f1_score",
            "true_negative",
            "false_positive",
            "false_negative",
            "true_positive"
        ],
        "value": [
            accuracy,
            precision,
            recall,
            f1,
            tn,
            fp,
            fn,
            tp
        ]
    })

    output_path = "results/detection_metrics.csv"

    results.to_csv(
        output_path,
        index=False
    )

    print(f"\nResults saved to: {output_path}")

    print("\n" + "=" * 80)
    print("DETECTION METRICS EVALUATION COMPLETED")
    print("=" * 80)


if __name__ == "__main__":
    main()