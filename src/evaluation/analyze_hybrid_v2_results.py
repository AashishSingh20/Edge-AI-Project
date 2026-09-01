"""
Final numerical analysis for Hybrid V2.

Calculates:
1. Overall improvement of Hybrid V2 over every baseline
2. Fault-condition improvement
3. Feature-wise Hybrid V2 performance
4. Best/worst fault conditions
5. Summary statistics for report/presentation

Input:
    results/hybrid_v2_method_comparison.csv
    results/hybrid_v2_fault_condition_summary.csv
    results/hybrid_v2_evaluation.csv

Output:
    results/hybrid_v2_final_analysis.csv
    results/hybrid_v2_fault_condition_improvement.csv
    results/hybrid_v2_feature_analysis.csv
"""

from pathlib import Path

import pandas as pd
import numpy as np


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RESULTS_DIR = PROJECT_ROOT / "results"

OVERALL_FILE = RESULTS_DIR / "hybrid_v2_method_comparison.csv"
FAULT_FILE = RESULTS_DIR / "hybrid_v2_fault_condition_summary.csv"
FEATURE_FILE = RESULTS_DIR / "hybrid_v2_evaluation.csv"

OVERALL_OUTPUT = RESULTS_DIR / "hybrid_v2_final_analysis.csv"
FAULT_OUTPUT = RESULTS_DIR / "hybrid_v2_fault_condition_improvement.csv"
FEATURE_OUTPUT = RESULTS_DIR / "hybrid_v2_feature_analysis.csv"


# ============================================================
# CONFIGURATION
# ============================================================

HYBRID_METHOD = "hybrid_v2"

BASELINES = [
    "median",
    "fixed_reliability",
    "adaptive_resilient",
    "simple_mean",
]

FEATURE_ORDER = [
    "temperature_c",
    "dew_point_c",
    "relative_humidity",
    "wind_speed_kmh",
    "sea_level_pressure_hpa",
]

CONDITION_ORDER = [
    "communication_gap",
    "cross_sensor_anomaly",
    "fault_injected",
    "gradual_drift_present",
    "isolated_missing",
    "no_transient_fault",
]


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def check_file(path):
    if not path.exists():
        raise FileNotFoundError(
            f"\nRequired file not found:\n{path}"
        )


def percentage_improvement(baseline, hybrid):
    """
    Percentage improvement when LOWER is better.

    Example:
        baseline = 0.20
        hybrid = 0.18

        improvement = 10%
    """

    if baseline == 0:
        return np.nan

    return ((baseline - hybrid) / baseline) * 100.0


def percentage_gain(hybrid, baseline):
    """
    Percentage gain when HIGHER is better.

    Used for R².
    """

    if baseline == 0:
        return np.nan

    return ((hybrid - baseline) / baseline) * 100.0


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 75)
print("HYBRID V2 FINAL NUMERICAL ANALYSIS")
print("=" * 75)

for path in [
    OVERALL_FILE,
    FAULT_FILE,
    FEATURE_FILE,
]:
    check_file(path)


print("\nLoading result files...")

overall = pd.read_csv(
    OVERALL_FILE,
    low_memory=False,
)

fault = pd.read_csv(
    FAULT_FILE,
    low_memory=False,
)

feature = pd.read_csv(
    FEATURE_FILE,
    low_memory=False,
)


print(f"Overall results: {overall.shape}")
print(f"Fault-condition results: {fault.shape}")
print(f"Feature results: {feature.shape}")


# ============================================================
# CLEAN METHOD NAMES
# ============================================================

for df in [
    overall,
    fault,
    feature,
]:
    if "method" in df.columns:
        df["method"] = (
            df["method"]
            .astype(str)
            .str.strip()
        )


# ============================================================
# 1. OVERALL COMPARISON
# ============================================================

print("\n" + "=" * 75)
print("1. OVERALL HYBRID V2 COMPARISON")
print("=" * 75)

hybrid_rows = overall[
    overall["method"] == HYBRID_METHOD
]

if hybrid_rows.empty:
    raise ValueError(
        "hybrid_v2 was not found in overall results."
    )

hybrid = hybrid_rows.iloc[0]

hybrid_mae = float(hybrid["mean_mae"])
hybrid_rmse = float(hybrid["mean_rmse"])
hybrid_r2 = float(hybrid["mean_r_squared"])


print(f"\nHybrid V2:")
print(f"  MAE  : {hybrid_mae:.6f}")
print(f"  RMSE : {hybrid_rmse:.6f}")
print(f"  R²   : {hybrid_r2:.6f}")


overall_rows = []

for baseline_method in BASELINES:

    baseline_rows = overall[
        overall["method"] == baseline_method
    ]

    if baseline_rows.empty:
        print(
            f"\nWARNING: {baseline_method} not found."
        )
        continue

    baseline = baseline_rows.iloc[0]

    baseline_mae = float(
        baseline["mean_mae"]
    )

    baseline_rmse = float(
        baseline["mean_rmse"]
    )

    baseline_r2 = float(
        baseline["mean_r_squared"]
    )

    mae_improvement = percentage_improvement(
        baseline_mae,
        hybrid_mae,
    )

    rmse_improvement = percentage_improvement(
        baseline_rmse,
        hybrid_rmse,
    )

    r2_gain = percentage_gain(
        hybrid_r2,
        baseline_r2,
    )

    overall_rows.append(
        {
            "hybrid_method": HYBRID_METHOD,
            "baseline_method": baseline_method,

            "hybrid_mae": hybrid_mae,
            "baseline_mae": baseline_mae,
            "mae_improvement_percent": mae_improvement,

            "hybrid_rmse": hybrid_rmse,
            "baseline_rmse": baseline_rmse,
            "rmse_improvement_percent": rmse_improvement,

            "hybrid_r_squared": hybrid_r2,
            "baseline_r_squared": baseline_r2,
            "r_squared_gain_percent": r2_gain,
        }
    )

    print(f"\nCompared with {baseline_method}:")
    print(
        f"  MAE  : {baseline_mae:.6f} -> "
        f"{hybrid_mae:.6f} "
        f"({mae_improvement:.2f}% improvement)"
    )

    print(
        f"  RMSE : {baseline_rmse:.6f} -> "
        f"{hybrid_rmse:.6f} "
        f"({rmse_improvement:.2f}% improvement)"
    )

    print(
        f"  R²   : {baseline_r2:.6f} -> "
        f"{hybrid_r2:.6f} "
        f"({r2_gain:.4f}% gain)"
    )


overall_analysis = pd.DataFrame(
    overall_rows
)

overall_analysis.to_csv(
    OVERALL_OUTPUT,
    index=False,
)

print(
    f"\nSaved overall analysis:\n"
    f"{OVERALL_OUTPUT}"
)


# ============================================================
# 2. FAULT-CONDITION ANALYSIS
# ============================================================

print("\n" + "=" * 75)
print("2. FAULT-CONDITION ANALYSIS")
print("=" * 75)


fault["condition"] = (
    fault["condition"]
    .astype(str)
    .str.strip()
)


fault_rows = []


for condition in CONDITION_ORDER:

    condition_data = fault[
        fault["condition"] == condition
    ]

    if condition_data.empty:
        print(
            f"\nWARNING: No data for {condition}"
        )
        continue

    hybrid_condition = condition_data[
        condition_data["method"] == HYBRID_METHOD
    ]

    if hybrid_condition.empty:
        print(
            f"\nWARNING: Hybrid V2 missing for "
            f"{condition}"
        )
        continue

    h = hybrid_condition.iloc[0]

    h_mae = float(h["mean_mae"])
    h_rmse = float(h["mean_rmse"])
    h_r2 = float(h["mean_r_squared"])

    for baseline_method in BASELINES:

        baseline_condition = condition_data[
            condition_data["method"] == baseline_method
        ]

        if baseline_condition.empty:
            continue

        b = baseline_condition.iloc[0]

        b_mae = float(b["mean_mae"])
        b_rmse = float(b["mean_rmse"])
        b_r2 = float(b["mean_r_squared"])

        mae_imp = percentage_improvement(
            b_mae,
            h_mae,
        )

        rmse_imp = percentage_improvement(
            b_rmse,
            h_rmse,
        )

        r2_gain = percentage_gain(
            h_r2,
            b_r2,
        )

        fault_rows.append(
            {
                "condition": condition,
                "hybrid_method": HYBRID_METHOD,
                "baseline_method": baseline_method,

                "hybrid_mae": h_mae,
                "baseline_mae": b_mae,
                "mae_improvement_percent": mae_imp,

                "hybrid_rmse": h_rmse,
                "baseline_rmse": b_rmse,
                "rmse_improvement_percent": rmse_imp,

                "hybrid_r_squared": h_r2,
                "baseline_r_squared": b_r2,
                "r_squared_gain_percent": r2_gain,
            }
        )


fault_analysis = pd.DataFrame(
    fault_rows
)

fault_analysis.to_csv(
    FAULT_OUTPUT,
    index=False,
)

print(
    f"\nSaved fault-condition analysis:\n"
    f"{FAULT_OUTPUT}"
)


# ============================================================
# 3. BEST/WORST FAULT CONDITIONS
# ============================================================

print("\n" + "=" * 75)
print("3. HYBRID V2 FAULT-CONDITION PERFORMANCE")
print("=" * 75)


hybrid_fault = fault[
    fault["method"] == HYBRID_METHOD
].copy()


if not hybrid_fault.empty:

    best_mae_row = hybrid_fault.loc[
        hybrid_fault["mean_mae"].idxmin()
    ]

    worst_mae_row = hybrid_fault.loc[
        hybrid_fault["mean_mae"].idxmax()
    ]

    best_rmse_row = hybrid_fault.loc[
        hybrid_fault["mean_rmse"].idxmin()
    ]

    worst_rmse_row = hybrid_fault.loc[
        hybrid_fault["mean_rmse"].idxmax()
    ]

    best_r2_row = hybrid_fault.loc[
        hybrid_fault["mean_r_squared"].idxmax()
    ]

    worst_r2_row = hybrid_fault.loc[
        hybrid_fault["mean_r_squared"].idxmin()
    ]


    print("\nBest Hybrid V2 condition by MAE:")
    print(
        f"  {best_mae_row['condition']}"
        f" -> MAE = "
        f"{best_mae_row['mean_mae']:.6f}"
    )

    print("\nWorst Hybrid V2 condition by MAE:")
    print(
        f"  {worst_mae_row['condition']}"
        f" -> MAE = "
        f"{worst_mae_row['mean_mae']:.6f}"
    )

    print("\nBest Hybrid V2 condition by RMSE:")
    print(
        f"  {best_rmse_row['condition']}"
        f" -> RMSE = "
        f"{best_rmse_row['mean_rmse']:.6f}"
    )

    print("\nWorst Hybrid V2 condition by RMSE:")
    print(
        f"  {worst_rmse_row['condition']}"
        f" -> RMSE = "
        f"{worst_rmse_row['mean_rmse']:.6f}"
    )

    print("\nBest Hybrid V2 condition by R²:")
    print(
        f"  {best_r2_row['condition']}"
        f" -> R² = "
        f"{best_r2_row['mean_r_squared']:.6f}"
    )

    print("\nLowest Hybrid V2 R² condition:")
    print(
        f"  {worst_r2_row['condition']}"
        f" -> R² = "
        f"{worst_r2_row['mean_r_squared']:.6f}"
    )


# ============================================================
# 4. FEATURE-WISE ANALYSIS
# ============================================================

print("\n" + "=" * 75)
print("4. HYBRID V2 FEATURE-WISE ANALYSIS")
print("=" * 75)


feature_hybrid = feature[
    feature["method"] == HYBRID_METHOD
].copy()


if feature_hybrid.empty:
    raise ValueError(
        "No hybrid_v2 feature records found."
    )


feature_hybrid["feature"] = (
    feature_hybrid["feature"]
    .astype(str)
    .str.strip()
)


feature_hybrid["feature"] = pd.Categorical(
    feature_hybrid["feature"],
    categories=FEATURE_ORDER,
    ordered=True,
)


feature_hybrid = feature_hybrid.sort_values(
    "feature"
)


feature_columns = [
    "feature",
    "mae",
    "rmse",
    "r_squared",
    "valid_records",
]


feature_analysis = feature_hybrid[
    [
        c
        for c in feature_columns
        if c in feature_hybrid.columns
    ]
].copy()


feature_analysis = feature_analysis.rename(
    columns={
        "mae": "hybrid_v2_mae",
        "rmse": "hybrid_v2_rmse",
        "r_squared": "hybrid_v2_r_squared",
    }
)


feature_analysis.to_csv(
    FEATURE_OUTPUT,
    index=False,
)


print(
    f"\nSaved feature analysis:\n"
    f"{FEATURE_OUTPUT}"
)


print("\nFeature-wise Hybrid V2 results:")

for _, row in feature_analysis.iterrows():

    print(
        f"  {row['feature']}: "
        f"MAE={row['hybrid_v2_mae']:.6f}, "
        f"RMSE={row['hybrid_v2_rmse']:.6f}, "
        f"R²={row['hybrid_v2_r_squared']:.6f}"
    )


# ============================================================
# 5. OVERALL RANKING
# ============================================================

print("\n" + "=" * 75)
print("5. OVERALL METHOD RANKING")
print("=" * 75)


ranking = overall[
    [
        "method",
        "mean_mae",
        "mean_rmse",
        "mean_r_squared",
    ]
].copy()


ranking["mae_rank"] = (
    ranking["mean_mae"]
    .rank(
        ascending=True,
        method="min",
    )
)

ranking["rmse_rank"] = (
    ranking["mean_rmse"]
    .rank(
        ascending=True,
        method="min",
    )
)

ranking["r_squared_rank"] = (
    ranking["mean_r_squared"]
    .rank(
        ascending=False,
        method="min",
    )
)

ranking["average_rank"] = ranking[
    [
        "mae_rank",
        "rmse_rank",
        "r_squared_rank",
    ]
].mean(axis=1)


ranking = ranking.sort_values(
    "average_rank"
)


print(
    ranking.to_string(
        index=False
    )
)


# ============================================================
# 6. FINAL PROJECT SUMMARY
# ============================================================

print("\n" + "=" * 75)
print("FINAL HYBRID V2 FINDINGS")
print("=" * 75)


print(
    f"""
Hybrid V2 Overall Performance
-----------------------------
Mean MAE  : {hybrid_mae:.6f}
Mean RMSE : {hybrid_rmse:.6f}
Mean R²   : {hybrid_r2:.6f}
"""
)


if not overall_analysis.empty:

    print(
        "Overall improvements over baselines:"
    )

    for _, row in overall_analysis.iterrows():

        print(
            f"  {row['baseline_method']}: "
            f"MAE {row['mae_improvement_percent']:.2f}% better, "
            f"RMSE {row['rmse_improvement_percent']:.2f}% better"
        )


print(
    "\nFinal numerical analysis completed successfully."
)

print(
    "\nGenerated files:"
)

print(
    f"  {OVERALL_OUTPUT.name}"
)

print(
    f"  {FAULT_OUTPUT.name}"
)

print(
    f"  {FEATURE_OUTPUT.name}"
)

print("\n" + "=" * 75)