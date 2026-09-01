"""
Hybrid V2 Visualization
-----------------------
Creates publication/report-ready plots from the Hybrid V2 evaluation results.

Input files:
    results/hybrid_v2_evaluation.csv
    results/hybrid_v2_method_comparison.csv
    results/hybrid_v2_fault_condition_evaluation.csv
    results/hybrid_v2_fault_condition_summary.csv

Output:
    results/plots/
"""

import os
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# PROJECT PATHS
# ============================================================

BASE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)

RESULTS_DIR = os.path.join(BASE_DIR, "results")
PLOTS_DIR = os.path.join(RESULTS_DIR, "plots")

# Existing folder — do not create another plots folder
os.makedirs(PLOTS_DIR, exist_ok=True)


# ============================================================
# INPUT FILES
# ============================================================

FILES = {
    "evaluation": os.path.join(
        RESULTS_DIR,
        "hybrid_v2_evaluation.csv"
    ),

    "method_comparison": os.path.join(
        RESULTS_DIR,
        "hybrid_v2_method_comparison.csv"
    ),

    "fault_evaluation": os.path.join(
        RESULTS_DIR,
        "hybrid_v2_fault_condition_evaluation.csv"
    ),

    "fault_summary": os.path.join(
        RESULTS_DIR,
        "hybrid_v2_fault_condition_summary.csv"
    ),
}


# ============================================================
# DISPLAY
# ============================================================

print("=" * 75)
print("HYBRID V2 VISUALIZATION")
print("=" * 75)


# ============================================================
# CHECK INPUT FILES
# ============================================================

print("\nChecking input files...")

missing_files = []

for name, path in FILES.items():
    if os.path.exists(path):
        print(f"[OK] {name}: {path}")
    else:
        print(f"[MISSING] {name}: {path}")
        missing_files.append(path)

if missing_files:
    print("\nERROR: Required input file(s) are missing.")

    print("\nExpected files:")

    for path in missing_files:
        print(f"  {path}")

    raise FileNotFoundError(
        "One or more Hybrid V2 result CSV files are missing."
    )


# ============================================================
# LOAD DATA
# ============================================================

print("\nLoading result files...")

evaluation_df = pd.read_csv(
    FILES["evaluation"]
)

method_df = pd.read_csv(
    FILES["method_comparison"]
)

fault_df = pd.read_csv(
    FILES["fault_evaluation"]
)

fault_summary_df = pd.read_csv(
    FILES["fault_summary"]
)


print("\nLoaded successfully.")

print(f"  Feature evaluation: {evaluation_df.shape}")
print(f"  Method comparison:  {method_df.shape}")
print(f"  Fault evaluation:   {fault_df.shape}")
print(f"  Fault summary:      {fault_summary_df.shape}")


# ============================================================
# HELPER FUNCTION
# ============================================================

def save_current_plot(filename):
    """
    Save the currently active matplotlib figure.
    """
    output_path = os.path.join(
        PLOTS_DIR,
        filename
    )

    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"[SAVED] {filename}")


# ============================================================
# METHOD ORDER
# ============================================================

METHOD_ORDER = [
    "hybrid_v2",
    "median",
    "fixed_reliability",
    "adaptive_resilient",
    "simple_mean",
]


# ============================================================
# 1. OVERALL MAE
# ============================================================

print("\n[1/7] Overall MAE comparison...")

required_columns = [
    "method",
    "mean_mae"
]

for column in required_columns:
    if column not in method_df.columns:
        raise KeyError(
            f"Column '{column}' not found in method comparison CSV."
        )

plot_df = method_df.copy()

plot_df["method"] = pd.Categorical(
    plot_df["method"],
    categories=METHOD_ORDER,
    ordered=True
)

plot_df = plot_df.sort_values("method")

plt.figure(figsize=(10, 6))

plt.bar(
    plot_df["method"].astype(str),
    plot_df["mean_mae"]
)

plt.xlabel("Method")
plt.ylabel("Mean MAE")
plt.title("Overall Mean MAE Comparison")

plt.xticks(
    rotation=20,
    ha="right"
)

save_current_plot(
    "01_overall_mae_comparison.png"
)


# ============================================================
# 2. OVERALL RMSE
# ============================================================

print("\n[2/7] Overall RMSE comparison...")

if "mean_rmse" not in method_df.columns:
    raise KeyError(
        "Column 'mean_rmse' not found in method comparison CSV."
    )

plot_df = method_df.copy()

plot_df["method"] = pd.Categorical(
    plot_df["method"],
    categories=METHOD_ORDER,
    ordered=True
)

plot_df = plot_df.sort_values("method")

plt.figure(figsize=(10, 6))

plt.bar(
    plot_df["method"].astype(str),
    plot_df["mean_rmse"]
)

plt.xlabel("Method")
plt.ylabel("Mean RMSE")
plt.title("Overall Mean RMSE Comparison")

plt.xticks(
    rotation=20,
    ha="right"
)

save_current_plot(
    "02_overall_rmse_comparison.png"
)


# ============================================================
# 3. OVERALL R-SQUARED
# ============================================================

print("\n[3/7] Overall R² comparison...")

if "mean_r_squared" not in method_df.columns:
    raise KeyError(
        "Column 'mean_r_squared' not found in method comparison CSV."
    )

plot_df = method_df.copy()

plot_df["method"] = pd.Categorical(
    plot_df["method"],
    categories=METHOD_ORDER,
    ordered=True
)

plot_df = plot_df.sort_values("method")

plt.figure(figsize=(10, 6))

plt.bar(
    plot_df["method"].astype(str),
    plot_df["mean_r_squared"]
)

plt.xlabel("Method")
plt.ylabel("Mean R²")
plt.title("Overall Mean R² Comparison")

plt.xticks(
    rotation=20,
    ha="right"
)

save_current_plot(
    "03_overall_r_squared_comparison.png"
)


# ============================================================
# 4. FAULT CONDITION — MAE
# ============================================================

print("\n[4/7] Fault-condition MAE comparison...")

required = [
    "condition",
    "method",
    "mean_mae"
]

for column in required:
    if column not in fault_summary_df.columns:
        raise KeyError(
            f"Column '{column}' not found in fault summary CSV."
        )

pivot_mae = fault_summary_df.pivot(
    index="condition",
    columns="method",
    values="mean_mae"
)

available_methods = [
    method
    for method in METHOD_ORDER
    if method in pivot_mae.columns
]

pivot_mae = pivot_mae[
    available_methods
]

ax = pivot_mae.plot(
    kind="bar",
    figsize=(14, 7)
)

ax.set_xlabel("Fault Condition")
ax.set_ylabel("Mean MAE")
ax.set_title(
    "Mean MAE Under Different Fault Conditions"
)

plt.xticks(
    rotation=25,
    ha="right"
)

plt.legend(
    title="Method"
)

save_current_plot(
    "04_fault_condition_mae.png"
)


# ============================================================
# 5. FEATURE-WISE HYBRID V2 MAE
# ============================================================

print("\n[5/7] Hybrid V2 feature-wise MAE...")

required = [
    "feature",
    "method",
    "mae"
]

for column in required:
    if column not in evaluation_df.columns:
        raise KeyError(
            f"Column '{column}' not found in evaluation CSV."
        )

hybrid_df = evaluation_df[
    evaluation_df["method"] == "hybrid_v2"
].copy()

hybrid_df = hybrid_df.sort_values(
    "mae",
    ascending=True
)

plt.figure(figsize=(11, 6))

plt.bar(
    hybrid_df["feature"],
    hybrid_df["mae"]
)

plt.xlabel("Feature")
plt.ylabel("MAE")
plt.title(
    "Hybrid V2 Feature-wise MAE"
)

plt.xticks(
    rotation=25,
    ha="right"
)

save_current_plot(
    "05_hybrid_v2_feature_mae.png"
)


# ============================================================
# 6. FAULT CONDITION — RMSE
# ============================================================

print("\n[6/7] Fault-condition RMSE comparison...")

if "mean_rmse" not in fault_summary_df.columns:
    raise KeyError(
        "Column 'mean_rmse' not found in fault summary CSV."
    )

pivot_rmse = fault_summary_df.pivot(
    index="condition",
    columns="method",
    values="mean_rmse"
)

available_methods = [
    method
    for method in METHOD_ORDER
    if method in pivot_rmse.columns
]

pivot_rmse = pivot_rmse[
    available_methods
]

ax = pivot_rmse.plot(
    kind="bar",
    figsize=(14, 7)
)

ax.set_xlabel("Fault Condition")
ax.set_ylabel("Mean RMSE")
ax.set_title(
    "Mean RMSE Under Different Fault Conditions"
)

plt.xticks(
    rotation=25,
    ha="right"
)

plt.legend(
    title="Method"
)

save_current_plot(
    "06_fault_condition_rmse.png"
)


# ============================================================
# 7. FAULT CONDITION — R²
# ============================================================

print("\n[7/7] Fault-condition R² comparison...")

if "mean_r_squared" not in fault_summary_df.columns:
    raise KeyError(
        "Column 'mean_r_squared' not found in fault summary CSV."
    )

pivot_r2 = fault_summary_df.pivot(
    index="condition",
    columns="method",
    values="mean_r_squared"
)

available_methods = [
    method
    for method in METHOD_ORDER
    if method in pivot_r2.columns
]

pivot_r2 = pivot_r2[
    available_methods
]

ax = pivot_r2.plot(
    kind="bar",
    figsize=(14, 7)
)

ax.set_xlabel("Fault Condition")
ax.set_ylabel("Mean R²")
ax.set_title(
    "Mean R² Under Different Fault Conditions"
)

plt.xticks(
    rotation=25,
    ha="right"
)

plt.legend(
    title="Method"
)

save_current_plot(
    "07_fault_condition_r_squared.png"
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 75)
print("VISUALIZATION COMPLETED SUCCESSFULLY")
print("=" * 75)

print("\nPlots directory:")
print(PLOTS_DIR)

print("\nGenerated files:")

generated_files = sorted(
    filename
    for filename in os.listdir(PLOTS_DIR)
    if filename.endswith(".png")
)

for filename in generated_files:
    print(f"  {filename}")

print(f"\nTotal plots generated: {len(generated_files)}")

print("\nHybrid V2 visualization stage completed.")