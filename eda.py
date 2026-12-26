"""
Exploratory Data Analysis (EDA) module for Smart Food Delivery Time Prediction.

This script loads the original food delivery dataset, performs data quality
checks (missing values, duplicates, unique categories, summary statistics),
computes correlations and group-level insights, and saves high-resolution
visualisations to `reports/eda_plots/`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, Any

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for script/server execution
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# ---------------------------------------------------------------------------
# Project Paths & Constants
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "dataset" / "06_food_delivery_time.csv"
FALLBACK_DATA_PATH = PROJECT_ROOT / "06_food_delivery_time.csv"
PLOTS_DIR = PROJECT_ROOT / "reports" / "eda_plots"
SUMMARY_JSON_PATH = PROJECT_ROOT / "reports" / "eda_summary.json"

TARGET_COL = "delivery_time_min"
ID_COL = "order_id"
NUMERIC_FEATURES = [
    "preparation_time_min",
    "distance_km",
    "active_orders_nearby",
    "order_hour",
]
CATEGORICAL_FEATURES = ["traffic", "weather"]

# Publication-friendly styling for saved report figures
PALETTE_PRIMARY = "#1D4ED8"
PALETTE_ACCENT = "#0EA5E9"
PALETTE_DARK = "#0F172A"
PALETTE_TEAL = "#14B8A6"
PALETTE_AMBER = "#F59E0B"
PALETTE_CORAL = "#EF4444"


def resolve_data_path() -> Path:
    """Locate the supplied dataset without modifying it."""
    if DATA_PATH.exists():
        return DATA_PATH
    if FALLBACK_DATA_PATH.exists():
        return FALLBACK_DATA_PATH
    raise FileNotFoundError(
        f"Dataset not found. Expected '{DATA_PATH}' or '{FALLBACK_DATA_PATH}'."
    )


def load_dataset(path: Path | None = None) -> pd.DataFrame:
    """Load the food delivery CSV dataset and validate required columns."""
    csv_path = path or resolve_data_path()
    df = pd.read_csv(csv_path)

    expected_cols = {ID_COL, *NUMERIC_FEATURES, *CATEGORICAL_FEATURES, TARGET_COL}
    missing_cols = expected_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing_cols)}")

    return df


def compute_eda_summary(df: pd.DataFrame) -> Dict[str, Any]:
    """Compute structured data quality and statistical summary metrics."""
    missing_counts = {col: int(cnt) for col, cnt in df.isna().sum().items()}
    duplicate_rows = int(df.duplicated().sum())
    feature_cols = [c for c in df.columns if c not in (ID_COL, TARGET_COL)]
    duplicate_features = int(df.duplicated(subset=feature_cols).sum())

    corr_matrix = df[[*NUMERIC_FEATURES, TARGET_COL]].corr(numeric_only=True)
    target_corr = {
        col: round(float(val), 4)
        for col, val in corr_matrix[TARGET_COL].drop(TARGET_COL).sort_values(ascending=False).items()
    }

    summary = {
        "n_rows": int(len(df)),
        "n_columns": int(df.shape[1]),
        "n_input_features": len(feature_cols),
        "input_features": feature_cols,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "target_column": TARGET_COL,
        "missing_values": missing_counts,
        "total_missing_values": int(sum(missing_counts.values())),
        "duplicate_rows": duplicate_rows,
        "duplicate_feature_rows": duplicate_features,
        "unique_order_ids": int(df[ID_COL].nunique()),
        "target_stats": {
            "mean": round(float(df[TARGET_COL].mean()), 2),
            "median": round(float(df[TARGET_COL].median()), 2),
            "std": round(float(df[TARGET_COL].std()), 2),
            "min": round(float(df[TARGET_COL].min()), 2),
            "max": round(float(df[TARGET_COL].max()), 2),
            "q25": round(float(df[TARGET_COL].quantile(0.25)), 2),
            "q75": round(float(df[TARGET_COL].quantile(0.75)), 2),
        },
        "feature_ranges": {
            col: {
                "min": float(df[col].min()),
                "max": float(df[col].max()),
                "mean": round(float(df[col].mean()), 2),
            }
            for col in NUMERIC_FEATURES
        },
        "categorical_counts": {
            col: {str(k): int(v) for k, v in df[col].value_counts().items()}
            for col in CATEGORICAL_FEATURES
        },
        "mean_delivery_by_traffic": {
            str(k): round(float(v), 2)
            for k, v in df.groupby("traffic")[TARGET_COL].mean().sort_values().items()
        },
        "mean_delivery_by_weather": {
            str(k): round(float(v), 2)
            for k, v in df.groupby("weather")[TARGET_COL].mean().sort_values().items()
        },
        "target_correlations": target_corr,
    }
    return summary


def _configure_plot_style() -> None:
    """Apply clean, modern styling to Matplotlib/Seaborn report charts."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#F8FAFC",
        "axes.edgecolor": "#CBD5E1",
        "axes.titleweight": "bold",
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "grid.color": "#E2E8F0",
        "grid.linestyle": "--",
        "grid.alpha": 0.7,
    })


def generate_eda_plots(df: pd.DataFrame, output_dir: Path = PLOTS_DIR) -> list[Path]:
    """Generate and save all EDA visualisations."""
    output_dir.mkdir(parents=True, exist_ok=True)
    _configure_plot_style()
    saved_paths: list[Path] = []

    # 1. Delivery Time Distribution
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.histplot(df[TARGET_COL], bins=35, kde=True, color=PALETTE_PRIMARY, ax=ax, edgecolor="white")
    mean_val = df[TARGET_COL].mean()
    median_val = df[TARGET_COL].median()
    ax.axvline(mean_val, color=PALETTE_CORAL, linestyle="--", linewidth=2, label=f"Mean: {mean_val:.2f} min")
    ax.axvline(median_val, color=PALETTE_AMBER, linestyle=":", linewidth=2, label=f"Median: {median_val:.2f} min")
    ax.set_title("Distribution of Food Delivery Time")
    ax.set_xlabel("Delivery Time (minutes)")
    ax.set_ylabel("Number of Orders")
    ax.legend()
    p = output_dir / "delivery_time_distribution.png"
    fig.tight_layout()
    fig.savefig(p, dpi=150)
    plt.close(fig)
    saved_paths.append(p)

    # 2. Traffic Distribution
    traffic_order = [t for t in ["low", "medium", "high"] if t in df["traffic"].unique()]
    if not traffic_order:
        traffic_order = sorted(df["traffic"].unique().tolist())
    fig, ax = plt.subplots(figsize=(8, 5))
    counts = df["traffic"].value_counts().reindex(traffic_order)
    bars = ax.bar(
        [t.title() for t in counts.index],
        counts.values,
        color=[PALETTE_TEAL, PALETTE_AMBER, PALETTE_CORAL][: len(counts)],
        edgecolor="white",
        width=0.58,
    )
    for bar, val in zip(bars, counts.values):
        pct = 100 * val / len(df)
        ax.text(bar.get_x() + bar.get_width() / 2, val + 35, f"{val:,}\n({pct:.1f}%)", ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.set_ylim(0, counts.max() * 1.2)
    ax.set_title("Order Distribution by Traffic Condition")
    ax.set_xlabel("Traffic Condition")
    ax.set_ylabel("Number of Orders")
    p = output_dir / "traffic_distribution.png"
    fig.tight_layout()
    fig.savefig(p, dpi=150)
    plt.close(fig)
    saved_paths.append(p)

    # 3. Weather Distribution
    weather_counts = df["weather"].value_counts()
    fig, ax = plt.subplots(figsize=(8, 5))
    weather_colors = [PALETTE_ACCENT, PALETTE_PRIMARY, "#6366F1", PALETTE_TEAL][: len(weather_counts)]
    bars = ax.bar(
        [w.title() for w in weather_counts.index],
        weather_counts.values,
        color=weather_colors,
        edgecolor="white",
        width=0.58,
    )
    for bar, val in zip(bars, weather_counts.values):
        pct = 100 * val / len(df)
        ax.text(bar.get_x() + bar.get_width() / 2, val + 50, f"{val:,}\n({pct:.1f}%)", ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.set_ylim(0, weather_counts.max() * 1.2)
    ax.set_title("Order Distribution by Weather Condition")
    ax.set_xlabel("Weather Condition")
    ax.set_ylabel("Number of Orders")
    p = output_dir / "weather_distribution.png"
    fig.tight_layout()
    fig.savefig(p, dpi=150)
    plt.close(fig)
    saved_paths.append(p)

    # 4. Distance vs Delivery Time
    fig, ax = plt.subplots(figsize=(9, 5.5))
    sample_df = df.sample(n=min(1500, len(df)), random_state=42)
    sns.scatterplot(
        data=sample_df,
        x="distance_km",
        y=TARGET_COL,
        hue="traffic",
        hue_order=traffic_order,
        palette={"low": PALETTE_TEAL, "medium": PALETTE_AMBER, "high": PALETTE_CORAL},
        alpha=0.6,
        s=32,
        ax=ax,
    )
    sns.regplot(data=df, x="distance_km", y=TARGET_COL, scatter=False, color=PALETTE_DARK, line_kws={"linewidth": 2, "label": "Linear Trend"}, ax=ax)
    ax.set_title("Delivery Distance vs. Delivery Time (coloured by Traffic)")
    ax.set_xlabel("Delivery Distance (km)")
    ax.set_ylabel("Delivery Time (minutes)")
    ax.legend(title="Traffic")
    p = output_dir / "distance_vs_delivery_time.png"
    fig.tight_layout()
    fig.savefig(p, dpi=150)
    plt.close(fig)
    saved_paths.append(p)

    # 5. Preparation Time vs Delivery Time
    fig, ax = plt.subplots(figsize=(9, 5.5))
    sns.scatterplot(
        data=sample_df,
        x="preparation_time_min",
        y=TARGET_COL,
        color=PALETTE_PRIMARY,
        alpha=0.45,
        s=28,
        ax=ax,
    )
    sns.regplot(data=df, x="preparation_time_min", y=TARGET_COL, scatter=False, color=PALETTE_CORAL, line_kws={"linewidth": 2}, ax=ax)
    ax.set_title("Preparation Time vs. Delivery Time")
    ax.set_xlabel("Preparation Time (minutes)")
    ax.set_ylabel("Delivery Time (minutes)")
    p = output_dir / "prep_time_vs_delivery_time.png"
    fig.tight_layout()
    fig.savefig(p, dpi=150)
    plt.close(fig)
    saved_paths.append(p)

    # 6. Average Delivery Time by Order Hour
    hourly = df.groupby("order_hour")[TARGET_COL].agg(["mean", "count"]).reset_index()
    fig, ax = plt.subplots(figsize=(9.5, 5))
    ax.plot(hourly["order_hour"], hourly["mean"], marker="o", linewidth=2.4, color=PALETTE_PRIMARY, markersize=7)
    ax.fill_between(hourly["order_hour"], hourly["mean"] - 1.5, hourly["mean"] + 1.5, color=PALETTE_ACCENT, alpha=0.15)
    ax.set_xticks(hourly["order_hour"])
    ax.set_title("Average Delivery Time by Order Hour")
    ax.set_xlabel("Order Hour (24-hour clock)")
    ax.set_ylabel("Average Delivery Time (minutes)")
    p = output_dir / "order_hour_vs_delivery_time.png"
    fig.tight_layout()
    fig.savefig(p, dpi=150)
    plt.close(fig)
    saved_paths.append(p)

    # 7. Active Orders Nearby vs Delivery Time
    active_grp = df.groupby("active_orders_nearby")[TARGET_COL].mean().reset_index()
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(data=active_grp, x="active_orders_nearby", y=TARGET_COL, color=PALETTE_ACCENT, edgecolor="white", ax=ax)
    ax.set_title("Average Delivery Time by Active Orders Nearby")
    ax.set_xlabel("Number of Active Orders Nearby")
    ax.set_ylabel("Average Delivery Time (minutes)")
    p = output_dir / "active_orders_vs_delivery_time.png"
    fig.tight_layout()
    fig.savefig(p, dpi=150)
    plt.close(fig)
    saved_paths.append(p)

    # 8. Categorical Boxplots (Traffic & Weather)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sns.boxplot(
        data=df,
        x="traffic",
        y=TARGET_COL,
        hue="traffic",
        order=traffic_order,
        hue_order=traffic_order,
        palette=[PALETTE_TEAL, PALETTE_AMBER, PALETTE_CORAL][: len(traffic_order)],
        legend=False,
        ax=axes[0],
    )
    axes[0].set_title("Delivery Time by Traffic Condition")
    axes[0].set_xlabel("Traffic Condition")
    axes[0].set_ylabel("Delivery Time (minutes)")
    axes[0].set_xticks(range(len(traffic_order)))
    axes[0].set_xticklabels([t.title() for t in traffic_order])

    weather_order = weather_counts.index.tolist()
    sns.boxplot(
        data=df,
        x="weather",
        y=TARGET_COL,
        hue="weather",
        order=weather_order,
        hue_order=weather_order,
        palette=[PALETTE_ACCENT, PALETTE_PRIMARY, "#6366F1"][: len(weather_order)],
        legend=False,
        ax=axes[1],
    )
    axes[1].set_title("Delivery Time by Weather Condition")
    axes[1].set_xlabel("Weather Condition")
    axes[1].set_ylabel("Delivery Time (minutes)")
    axes[1].set_xticks(range(len(weather_order)))
    axes[1].set_xticklabels([w.title() for w in weather_order])

    p = output_dir / "categorical_boxplots.png"
    fig.tight_layout()
    fig.savefig(p, dpi=150)
    plt.close(fig)
    saved_paths.append(p)

    # 9. Correlation Heatmap (numeric features + target)
    corr_cols = [*NUMERIC_FEATURES, TARGET_COL]
    corr = df[corr_cols].corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(8, 6.2))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".3f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        center=0,
        linewidths=0.6,
        square=True,
        ax=ax,
        cbar_kws={"shrink": 0.85},
    )
    ax.set_title("Correlation Heatmap (Numerical Features & Delivery Time)")
    p = output_dir / "correlation_heatmap.png"
    fig.tight_layout()
    fig.savefig(p, dpi=150)
    plt.close(fig)
    saved_paths.append(p)

    return saved_paths


def run_eda() -> Dict[str, Any]:
    """Execute full EDA workflow and persist summary JSON + charts."""
    df = load_dataset()
    summary = compute_eda_summary(df)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARY_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)

    with SUMMARY_JSON_PATH.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    saved_plots = generate_eda_plots(df, PLOTS_DIR)

    print("=== Exploratory Data Analysis Complete ===")
    print(f"Dataset shape         : {df.shape[0]:,} rows x {df.shape[1]} columns")
    print(f"Total missing values  : {summary['total_missing_values']}")
    print(f"Exact duplicate rows  : {summary['duplicate_rows']}")
    print(f"Unique order IDs      : {summary['unique_order_ids']:,}")
    print(f"Traffic categories    : {summary['categorical_counts']['traffic']}")
    print(f"Weather categories    : {summary['categorical_counts']['weather']}")
    print(
        f"Delivery time stats   : mean={summary['target_stats']['mean']} min, "
        f"median={summary['target_stats']['median']} min, "
        f"min={summary['target_stats']['min']} min, max={summary['target_stats']['max']} min"
    )
    print(f"Target correlations   : {summary['target_correlations']}")
    print(f"Saved {len(saved_plots)} plots to: {PLOTS_DIR}")
    print(f"Saved summary JSON to : {SUMMARY_JSON_PATH}")
    return summary


if __name__ == "__main__":
    try:
        run_eda()
    except Exception as exc:
        print(f"EDA failed: {exc}", file=sys.stderr)
        sys.exit(1)
