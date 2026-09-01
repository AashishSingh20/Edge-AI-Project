"""
Final visualization script for Hybrid V2 evaluation.

Reads:
    results/hybrid_v2_evaluation.csv
    results/hybrid_v2_method_comparison.csv
    results/hybrid_v2_fault_condition_evaluation.csv
    results/hybrid_v2_fault_condition_summary.csv

Creates final report-quality figures in:
    results/plots/
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RESULTS_DIR = PROJECT_ROOT / "results"
PLOTS_DIR = RESULTS_DIR / "plots"

PLOTS_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# CONFIGURATION
# ============================================================

METHOD_ORDER = [
    "hybrid_v2",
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

def save_plot(filename):
    """
    Save current matplotlib figure as a high-resolution PNG.
    """
    output_path = PLOTS_DIR / filename

    plt.tight_layout()
    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    print(f"Saved: {output_path}")


def check_file(path):
    """
    Check that an expected input file exists.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"\nRequired file not found:\n{path}\n"
        )


def add_bar_labels(ax, bars, decimals=3):
    """
    Add numeric labels above bars.
    """
    for bar in bars:
        height = bar.get_height()

        ax.annotate(
            f"{height:.{decimals}f}",
            xy=(
                bar.get_x() + bar.get_width() / 2,
                height,
            ),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
        )


def ordered_methods(df):
    """
    Return dataframe ordered according to METHOD_ORDER.
    """
    df = df.copy()

    available = [
        method
        for method in METHOD_ORDER
        if method in df["method"].astype(str).unique()
    ]

    df["method"] = pd.Categorical(
        df["method"],
        categories=available,
        ordered=True,
    )

    return df.sort_values("method")


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 70)
print("HYBRID V2 FINAL VISUALIZATION")
print("=" * 70)

overall_eval_path = RESULTS_DIR / "hybrid_v2_evaluation.csv"
overall_summary_path = RESULTS_DIR / "hybrid_v2_method_comparison.csv"
fault_eval_path = RESULTS_DIR / "hybrid_v2_fault_condition_evaluation.csv"
fault_summary_path = RESULTS_DIR / "hybrid_v2_fault_condition_summary.csv"

for path in [
    overall_eval_path,
    overall_summary_path,
    fault_eval_path,
    fault_summary_path,
]:
    check_file(path)


print("\nLoading evaluation files...")

overall_eval = pd.read_csv(
    overall_eval_path,
    low_memory=False,
)

overall_summary = pd.read_csv(
    overall_summary_path,
    low_memory=False,
)

fault_eval = pd.read_csv(
    fault_eval_path,
    low_memory=False,
)

fault_summary = pd.read_csv(
    fault_summary_path,
    low_memory=False,
)


print(f"Overall evaluation shape: {overall_eval.shape}")
print(f"Overall summary shape: {overall_summary.shape}")
print(f"Fault evaluation shape: {fault_eval.shape}")
print(f"Fault summary shape: {fault_summary.shape}")


# ============================================================
# NORMALIZE METHOD COLUMN
# ============================================================

for df in [
    overall_eval,
    overall_summary,
    fault_eval,
    fault_summary,
]:
    if "method" in df.columns:
        df["method"] = df["method"].astype(str).str.strip()


# ============================================================
# 1. OVERALL MAE
# ============================================================

print("\n[1/8] Creating overall MAE plot...")

df = ordered_methods(overall_summary)

fig, ax = plt.subplots(figsize=(11, 7))

bars = ax.bar(
    df["method"].astype(str),
    df["mean_mae"],
)

add_bar_labels(ax, bars)

ax.set_title(
    "Overall Mean MAE Comparison",
    fontsize=16,
    fontweight="bold",
)

ax.set_xlabel(
    "Method",
    fontsize=12,
)

ax.set_ylabel(
    "Mean MAE",
    fontsize=12,
)

ax.tick_params(
    axis="x",
    rotation=20,
)

ax.grid(
    axis="y",
    alpha=0.25,
)

save_plot("01_overall_mean_mae.png")


# ============================================================
# 2. OVERALL RMSE
# ============================================================

print("[2/8] Creating overall RMSE plot...")

fig, ax = plt.subplots(figsize=(11, 7))

bars = ax.bar(
    df["method"].astype(str),
    df["mean_rmse"],
)

add_bar_labels(ax, bars)

ax.set_title(
    "Overall Mean RMSE Comparison",
    fontsize=16,
    fontweight="bold",
)

ax.set_xlabel(
    "Method",
    fontsize=12,
)

ax.set_ylabel(
    "Mean RMSE",
    fontsize=12,
)

ax.tick_params(
    axis="x",
    rotation=20,
)

ax.grid(
    axis="y",
    alpha=0.25,
)

save_plot("02_overall_mean_rmse.png")


# ============================================================
# 3. ZOOMED OVERALL R²
# ============================================================

print("[3/8] Creating zoomed overall R² plot...")

fig, ax = plt.subplots(figsize=(11, 7))

bars = ax.bar(
    df["method"].astype(str),
    df["mean_r_squared"],
)

add_bar_labels(
    ax,
    bars,
    decimals=6,
)

min_r2 = float(df["mean_r_squared"].min())
max_r2 = float(df["mean_r_squared"].max())

margin = max(
    (max_r2 - min_r2) * 0.35,
    0.00005,
)

lower = max(
    0.0,
    min_r2 - margin,
)

upper = min(
    1.0,
    max_r2 + margin,
)

ax.set_ylim(lower, upper)

ax.set_title(
    "Overall Mean R² Comparison",
    fontsize=16,
    fontweight="bold",
)

ax.set_xlabel(
    "Method",
    fontsize=12,
)

ax.set_ylabel(
    "Mean R²",
    fontsize=12,
)

ax.tick_params(
    axis="x",
    rotation=20,
)

ax.grid(
    axis="y",
    alpha=0.25,
)

save_plot("03_overall_mean_r2_zoomed.png")


# ============================================================
# 4. FAULT-CONDITION MAE
# ============================================================

print("[4/8] Creating fault-condition MAE plot...")

df_fault = fault_summary.copy()

df_fault["condition"] = df_fault["condition"].astype(str)

df_fault["method"] = pd.Categorical(
    df_fault["method"],
    categories=METHOD_ORDER,
    ordered=True,
)

df_fault["condition"] = pd.Categorical(
    df_fault["condition"],
    categories=CONDITION_ORDER,
    ordered=True,
)

df_fault = df_fault.sort_values(
    ["condition", "method"]
)

pivot_mae = df_fault.pivot(
    index="condition",
    columns="method",
    values="mean_mae",
)

pivot_mae = pivot_mae.reindex(
    index=[
        c
        for c in CONDITION_ORDER
        if c in pivot_mae.index
    ],
    columns=[
        m
        for m in METHOD_ORDER
        if m in pivot_mae.columns
    ],
)

ax = pivot_mae.plot(
    kind="bar",
    figsize=(14, 8),
)

ax.set_title(
    "Mean MAE Under Different Fault Conditions",
    fontsize=16,
    fontweight="bold",
)

ax.set_xlabel(
    "Fault Condition",
    fontsize=12,
)

ax.set_ylabel(
    "Mean MAE",
    fontsize=12,
)

ax.tick_params(
    axis="x",
    rotation=25,
)

ax.legend(
    title="Method",
)

ax.grid(
    axis="y",
    alpha=0.25,
)

save_plot("04_fault_condition_mean_mae.png")


# ============================================================
# 5. FAULT-CONDITION RMSE
# ============================================================

print("[5/8] Creating fault-condition RMSE plot...")

pivot_rmse = df_fault.pivot(
    index="condition",
    columns="method",
    values="mean_rmse",
)

pivot_rmse = pivot_rmse.reindex(
    index=[
        c
        for c in CONDITION_ORDER
        if c in pivot_rmse.index
    ],
    columns=[
        m
        for m in METHOD_ORDER
        if m in pivot_rmse.columns
    ],
)

ax = pivot_rmse.plot(
    kind="bar",
    figsize=(14, 8),
)

ax.set_title(
    "Mean RMSE Under Different Fault Conditions",
    fontsize=16,
    fontweight="bold",
)

ax.set_xlabel(
    "Fault Condition",
    fontsize=12,
)

ax.set_ylabel(
    "Mean RMSE",
    fontsize=12,
)

ax.tick_params(
    axis="x",
    rotation=25,
)

ax.legend(
    title="Method",
)

ax.grid(
    axis="y",
    alpha=0.25,
)

save_plot("05_fault_condition_mean_rmse.png")


# ============================================================
# 6. ZOOMED FAULT-CONDITION R²
# ============================================================

print("[6/8] Creating zoomed fault-condition R² plot...")

pivot_r2 = df_fault.pivot(
    index="condition",
    columns="method",
    values="mean_r_squared",
)

pivot_r2 = pivot_r2.reindex(
    index=[
        c
        for c in CONDITION_ORDER
        if c in pivot_r2.index
    ],
    columns=[
        m
        for m in METHOD_ORDER
        if m in pivot_r2.columns
    ],
)

fig, ax = plt.subplots(figsize=(14, 8))

pivot_r2.plot(
    kind="bar",
    ax=ax,
)

all_values = pivot_r2.to_numpy(dtype=float)

min_r2_fault = np.nanmin(all_values)
max_r2_fault = np.nanmax(all_values)

margin = max(
    (max_r2_fault - min_r2_fault) * 0.35,
    0.0001,
)

lower = max(
    0.0,
    min_r2_fault - margin,
)

upper = min(
    1.0,
    max_r2_fault + margin,
)

ax.set_ylim(
    lower,
    upper,
)

ax.set_title(
    "Mean R² Under Different Fault Conditions",
    fontsize=16,
    fontweight="bold",
)

ax.set_xlabel(
    "Fault Condition",
    fontsize=12,
)

ax.set_ylabel(
    "Mean R²",
    fontsize=12,
)

ax.tick_params(
    axis="x",
    rotation=25,
)

ax.legend(
    title="Method",
)

ax.grid(
    axis="y",
    alpha=0.25,
)

save_plot("06_fault_condition_mean_r2_zoomed.png")


# ============================================================
# 7. HYBRID V2 FEATURE-WISE MAE
# ============================================================

print("[7/8] Creating Hybrid V2 feature-wise MAE plot...")

feature_df = overall_eval[
    overall_eval["method"] == "hybrid_v2"
].copy()

if feature_df.empty:
    raise ValueError(
        "No hybrid_v2 records found in hybrid_v2_evaluation.csv"
    )


feature_df["feature"] = pd.Categorical(
    feature_df["feature"],
    categories=FEATURE_ORDER,
    ordered=True,
)

feature_df = feature_df.sort_values("feature")


fig, ax = plt.subplots(figsize=(12, 7))

bars = ax.bar(
    feature_df["feature"].astype(str),
    feature_df["mae"],
)

add_bar_labels(
    ax,
    bars,
)

ax.set_title(
    "Hybrid V2 Feature-wise MAE",
    fontsize=16,
    fontweight="bold",
)

ax.set_xlabel(
    "Feature",
    fontsize=12,
)

ax.set_ylabel(
    "MAE",
    fontsize=12,
)

ax.tick_params(
    axis="x",
    rotation=25,
)

ax.grid(
    axis="y",
    alpha=0.25,
)

save_plot("07_hybrid_v2_feature_wise_mae.png")


# ============================================================
# 8. HYBRID V2 IMPROVEMENT OVER NEXT-BEST METHOD
# ============================================================

print("[8/8] Creating Hybrid V2 improvement plot...")


# Sort by MAE because lower MAE is better.
mae_ranking = (
    overall_summary[
        ["method", "mean_mae"]
    ]
    .sort_values("mean_mae")
    .reset_index(drop=True)
)

best_method = mae_ranking.iloc[0]["method"]
best_mae = float(mae_ranking.iloc[0]["mean_mae"])


if len(mae_ranking) > 1:
    second_best_method = mae_ranking.iloc[1]["method"]
    second_best_mae = float(
        mae_ranking.iloc[1]["mean_mae"]
    )

    improvement = (
        (second_best_mae - best_mae)
        / second_best_mae
        * 100
    )
else:
    second_best_method = "N/A"
    second_best_mae = np.nan
    improvement = np.nan


print("\nOverall MAE ranking:")
print(mae_ranking.to_string(index=False))

print(f"\nBest method: {best_method}")

if not np.isnan(improvement):
    print(
        f"Improvement over next-best method "
        f"({second_best_method}): {improvement:.2f}%"
    )


fig, ax = plt.subplots(figsize=(10, 7))

if not np.isnan(improvement):

    bars = ax.bar(
        [
            best_method,
            second_best_method,
        ],
        [
            best_mae,
            second_best_mae,
        ],
    )

    add_bar_labels(
        ax,
        bars,
    )

    ax.set_title(
        "Best Two Methods — Overall MAE",
        fontsize=16,
        fontweight="bold",
    )

    ax.set_xlabel(
        "Method",
        fontsize=12,
    )

    ax.set_ylabel(
        "Mean MAE",
        fontsize=12,
    )

    ax.grid(
        axis="y",
        alpha=0.25,
    )

    ax.text(
        0.5,
        0.92,
        f"Hybrid V2 improvement: {improvement:.2f}%",
        transform=ax.transAxes,
        ha="center",
        fontsize=12,
    )

else:

    ax.text(
        0.5,
        0.5,
        "Insufficient methods for comparison",
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=14,
    )

    ax.axis("off")


save_plot("08_hybrid_v2_improvement.png")


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("FINAL VISUALIZATION COMPLETE")
print("=" * 70)

print(f"\nPlots saved to:")
print(PLOTS_DIR)

print("\nGenerated files:")

for path in sorted(PLOTS_DIR.glob("*.png")):
    print(f"  {path.name}")

print("\n" + "=" * 70)