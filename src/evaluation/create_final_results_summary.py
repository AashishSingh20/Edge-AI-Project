from pathlib import Path
import pandas as pd


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RESULTS_DIR = PROJECT_ROOT / "results"

METRICS_DIR = RESULTS_DIR / "metrics"
COMPARISONS_DIR = RESULTS_DIR / "comparisons"

METRICS_DIR.mkdir(parents=True, exist_ok=True)
COMPARISONS_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# INPUT FILES
# ============================================================

OVERALL_FILE = RESULTS_DIR / "hybrid_v2_final_analysis.csv"
FAULT_FILE = RESULTS_DIR / "hybrid_v2_fault_condition_improvement.csv"
FEATURE_FILE = RESULTS_DIR / "hybrid_v2_feature_analysis.csv"

for file in [OVERALL_FILE, FAULT_FILE, FEATURE_FILE]:
    if not file.exists():
        raise FileNotFoundError(
            f"Required file not found:\n{file}"
        )


# ============================================================
# LOAD
# ============================================================

print("=" * 70)
print("CREATING FINAL RESULTS PACKAGE")
print("=" * 70)

overall = pd.read_csv(OVERALL_FILE)
fault = pd.read_csv(FAULT_FILE)
feature = pd.read_csv(FEATURE_FILE)


# ============================================================
# 1. FINAL METHOD COMPARISON
# ============================================================

method_comparison = []

for _, row in overall.iterrows():

    method_comparison.append({
        "Baseline Method": row["baseline_method"],
        "Hybrid V2 MAE": row["hybrid_mae"],
        "Baseline MAE": row["baseline_mae"],
        "MAE Improvement (%)": row["mae_improvement_percent"],
        "Hybrid V2 RMSE": row["hybrid_rmse"],
        "Baseline RMSE": row["baseline_rmse"],
        "RMSE Improvement (%)": row["rmse_improvement_percent"],
        "Hybrid V2 R2": row["hybrid_r_squared"],
        "Baseline R2": row["baseline_r_squared"],
        "R2 Gain (%)": row["r_squared_gain_percent"],
    })


method_comparison = pd.DataFrame(method_comparison)

method_output = (
    COMPARISONS_DIR /
    "final_hybrid_v2_method_comparison.csv"
)

method_comparison.to_csv(
    method_output,
    index=False
)


# ============================================================
# 2. FAULT CONDITION COMPARISON
# ============================================================

fault_comparison = fault.copy()

fault_comparison = fault_comparison.rename(
    columns={
        "condition": "Fault Condition",
        "baseline_method": "Baseline Method",
        "hybrid_mae": "Hybrid V2 MAE",
        "baseline_mae": "Baseline MAE",
        "mae_improvement_percent": "MAE Improvement (%)",
        "hybrid_rmse": "Hybrid V2 RMSE",
        "baseline_rmse": "Baseline RMSE",
        "rmse_improvement_percent": "RMSE Improvement (%)",
        "hybrid_r_squared": "Hybrid V2 R2",
        "baseline_r_squared": "Baseline R2",
        "r_squared_gain_percent": "R2 Gain (%)",
    }
)

fault_output = (
    COMPARISONS_DIR /
    "final_hybrid_v2_fault_comparison.csv"
)

fault_comparison.to_csv(
    fault_output,
    index=False
)


# ============================================================
# 3. FEATURE PERFORMANCE
# ============================================================

feature_comparison = feature.copy()

feature_comparison = feature_comparison.rename(
    columns={
        "feature": "Feature",
        "hybrid_v2_mae": "MAE",
        "hybrid_v2_rmse": "RMSE",
        "hybrid_v2_r_squared": "R2",
        "valid_records": "Valid Records",
    }
)

feature_output = (
    METRICS_DIR /
    "final_hybrid_v2_feature_metrics.csv"
)

feature_comparison.to_csv(
    feature_output,
    index=False
)


# ============================================================
# 4. BEST BASELINE VS HYBRID V2
# ============================================================

best_baseline = overall.loc[
    overall["mae_improvement_percent"].idxmin()
]

# The baseline with the smallest improvement is the
# strongest baseline relative to Hybrid V2.

strongest_baseline = best_baseline["baseline_method"]


# ============================================================
# 5. SUMMARY
# ============================================================

hybrid_mae = overall.iloc[0]["hybrid_mae"]
hybrid_rmse = overall.iloc[0]["hybrid_rmse"]
hybrid_r2 = overall.iloc[0]["hybrid_r_squared"]

average_mae_improvement = (
    overall["mae_improvement_percent"].mean()
)

average_rmse_improvement = (
    overall["rmse_improvement_percent"].mean()
)


summary = pd.DataFrame([
    {
        "Metric": "Overall Mean MAE",
        "Value": hybrid_mae
    },
    {
        "Metric": "Overall Mean RMSE",
        "Value": hybrid_rmse
    },
    {
        "Metric": "Overall Mean R2",
        "Value": hybrid_r2
    },
    {
        "Metric": "Average MAE Improvement vs Baselines (%)",
        "Value": average_mae_improvement
    },
    {
        "Metric": "Average RMSE Improvement vs Baselines (%)",
        "Value": average_rmse_improvement
    },
    {
        "Metric": "Number of Baselines Compared",
        "Value": len(overall)
    },
])


summary_output = (
    METRICS_DIR /
    "final_hybrid_v2_summary.csv"
)

summary.to_csv(
    summary_output,
    index=False
)


# ============================================================
# 6. PRINT RESULTS
# ============================================================

print("\nFinal Hybrid V2 metrics:")
print(f"  MAE  : {hybrid_mae:.6f}")
print(f"  RMSE : {hybrid_rmse:.6f}")
print(f"  R2   : {hybrid_r2:.6f}")

print(
    f"\nAverage MAE improvement: "
    f"{average_mae_improvement:.2f}%"
)

print(
    f"Average RMSE improvement: "
    f"{average_rmse_improvement:.2f}%"
)

print(
    f"\nStrongest baseline: "
    f"{strongest_baseline}"
)


print("\nFiles created:")

print(f"  {method_output}")
print(f"  {fault_output}")
print(f"  {feature_output}")
print(f"  {summary_output}")

print("\n" + "=" * 70)
print("FINAL RESULTS PACKAGE CREATED SUCCESSFULLY")
print("=" * 70)