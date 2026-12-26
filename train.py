"""
Model Training & Evaluation Script for Smart Food Delivery Time Prediction.

This script:
1. Loads the original food delivery dataset (`06_food_delivery_time.csv`).
2. Excludes `order_id` and separates features (X) from target (y).
3. Splits the data into stratified-free train/test sets (80/20, fixed seed).
4. Builds leakage-free scikit-learn Pipelines combining ColumnTransformer
   (median imputation + StandardScaler for numeric features, most-frequent
   imputation + OneHotEncoder for categorical features) with four regressors:
      - Linear Regression
      - K-Nearest Neighbors Regressor
      - Decision Tree Regressor
      - Random Forest Regressor
5. Evaluates each model with 5-fold cross-validation on the training set AND
   actual held-out test metrics: MAE, RMSE, and R^2.
6. Selects the best model strictly based on test RMSE (lowest wins, tie-broken
   by highest test R^2).
7. Saves:
      - `models/best_model.pkl` (full Pipeline: preprocessor + best regressor)
      - `models/model_metadata.json` (schema, categories, metrics, diagnostics)
      - `reports/model_comparison.csv`
      - `reports/test_predictions.csv`
      - diagnostic charts in `reports/model_plots/`
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_validate, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "dataset" / "06_food_delivery_time.csv"
FALLBACK_DATA_PATH = PROJECT_ROOT / "06_food_delivery_time.csv"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
MODEL_PLOTS_DIR = REPORTS_DIR / "model_plots"

BEST_MODEL_PATH = MODELS_DIR / "best_model.pkl"
METADATA_PATH = MODELS_DIR / "model_metadata.json"
COMPARISON_CSV_PATH = REPORTS_DIR / "model_comparison.csv"
TEST_PREDICTIONS_CSV_PATH = REPORTS_DIR / "test_predictions.csv"

ID_COL = "order_id"
TARGET_COL = "delivery_time_min"
NUMERIC_FEATURES = [
    "preparation_time_min",
    "distance_km",
    "active_orders_nearby",
    "order_hour",
]
CATEGORICAL_FEATURES = ["traffic", "weather"]
FEATURE_COLUMNS = [*NUMERIC_FEATURES, *CATEGORICAL_FEATURES]

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5


def load_data() -> pd.DataFrame:
    """Load the original dataset and verify expected columns exist."""
    path = DATA_PATH if DATA_PATH.exists() else FALLBACK_DATA_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{DATA_PATH}' or '{FALLBACK_DATA_PATH}'."
        )
    df = pd.read_csv(path)
    required = {ID_COL, *FEATURE_COLUMNS, TARGET_COL}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    return df


def build_preprocessor() -> ColumnTransformer:
    """
    Create a leakage-free preprocessing ColumnTransformer.

    All transformers (imputers, scaler, one-hot encoder) are fit strictly
    inside each Pipeline on training folds only.
    """
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def get_candidate_models() -> Dict[str, Any]:
    """Instantiate the four regression algorithms required for comparison."""
    return {
        "Linear Regression": LinearRegression(),
        "K-Nearest Neighbors Regressor": KNeighborsRegressor(
            n_neighbors=11,
            weights="distance",
        ),
        "Decision Tree Regressor": DecisionTreeRegressor(
            max_depth=10,
            min_samples_leaf=5,
            random_state=RANDOM_STATE,
        ),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=200,
            max_depth=16,
            min_samples_leaf=2,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[float, float, float]:
    """Return (MAE, RMSE, R^2) computed directly from predictions."""
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    return mae, rmse, r2


def generate_model_plots(
    comparison_df: pd.DataFrame,
    y_test: pd.Series,
    best_preds: np.ndarray,
    best_model_name: str,
    importance_df: pd.DataFrame,
    output_dir: Path = MODEL_PLOTS_DIR,
) -> None:
    """Save model comparison, diagnostic, and feature importance charts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#F8FAFC",
        "axes.edgecolor": "#CBD5E1",
        "axes.titleweight": "bold",
    })

    # 1. Comparison bar charts (MAE, RMSE, R^2)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    labels = [
        name.replace(" Regressor", "") for name in comparison_df["Model"]
    ]
    colors = [
        "#0EA5E9" if name == best_model_name else "#64748B"
        for name in comparison_df["Model"]
    ]

    metrics = [
        ("MAE", "MAE (minutes) — Lower is Better", "{:.3f}"),
        ("RMSE", "RMSE (minutes) — Lower is Better", "{:.3f}"),
        ("R2", "R² Score — Higher is Better", "{:.4f}"),
    ]

    for ax, (col, title, fmt) in zip(axes, metrics):
        vals = comparison_df[col].values
        bars = ax.bar(labels, vals, color=colors, edgecolor="white", width=0.6)
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val,
                fmt.format(val),
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
            )
        ax.set_title(title, fontsize=11.5)
        ax.tick_params(axis="x", rotation=18)
        ax.set_ylim(0, max(vals) * 1.22 if col != "R2" else min(1.08, max(vals) * 1.15))

    fig.suptitle(f"Model Performance Comparison (Best: {best_model_name})", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_dir / "model_comparison_metrics.png", dpi=150)
    plt.close(fig)

    # 2. Actual vs Predicted (Best Model)
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    ax.scatter(y_test, best_preds, alpha=0.45, s=26, color="#1D4ED8", edgecolor="none")
    lims = [min(y_test.min(), best_preds.min()), max(y_test.max(), best_preds.max())]
    ax.plot(lims, lims, "r--", linewidth=2, label="Perfect Prediction (y = x)")
    ax.set_title(f"Actual vs. Predicted Delivery Time — {best_model_name}")
    ax.set_xlabel("Actual Delivery Time (minutes)")
    ax.set_ylabel("Predicted Delivery Time (minutes)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "actual_vs_predicted.png", dpi=150)
    plt.close(fig)

    # 3. Residuals Distribution
    residuals = y_test.values - best_preds
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.histplot(residuals, bins=35, kde=True, color="#0EA5E9", edgecolor="white", ax=axes[0])
    axes[0].axvline(0, color="#EF4444", linestyle="--", linewidth=2)
    axes[0].set_title(f"Residual Error Distribution ({best_model_name})")
    axes[0].set_xlabel("Residual = Actual − Predicted (minutes)")
    axes[0].set_ylabel("Count")

    axes[1].scatter(best_preds, residuals, alpha=0.4, s=24, color="#6366F1")
    axes[1].axhline(0, color="#EF4444", linestyle="--", linewidth=2)
    axes[1].set_title("Residuals vs. Predicted Values")
    axes[1].set_xlabel("Predicted Delivery Time (minutes)")
    axes[1].set_ylabel("Residual (minutes)")
    fig.tight_layout()
    fig.savefig(output_dir / "residuals_distribution.png", dpi=150)
    plt.close(fig)

    # 4. Permutation Feature Importance (Best Model)
    fig, ax = plt.subplots(figsize=(8.5, 5))
    imp_sorted = importance_df.sort_values("importance", ascending=True)
    ax.barh(imp_sorted["feature"], imp_sorted["importance"], color="#1D4ED8", edgecolor="white")
    ax.set_title(f"Permutation Feature Importance — {best_model_name}")
    ax.set_xlabel("Decrease in R² Score When Shuffled")
    fig.tight_layout()
    fig.savefig(output_dir / "feature_importance.png", dpi=150)
    plt.close(fig)


def train_and_evaluate() -> Dict[str, Any]:
    """Run the end-to-end training, evaluation, model selection, and artifact saving."""
    df = load_data()

    # Check data quality before splitting (read-only reporting)
    total_missing = int(df.isna().sum().sum())
    exact_dups = int(df.duplicated().sum())
    print(f"Loaded dataset: {df.shape[0]:,} rows x {df.shape[1]} columns")
    print(f"Missing values: {total_missing} | Exact duplicates: {exact_dups}")

    # Exclude order_id from model training as required
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COL].copy()

    # Train / test split (80% train, 20% test)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    print(f"Train samples : {len(X_train):,} | Test samples: {len(X_test):,}")

    candidate_models = get_candidate_models()
    results = []
    trained_pipelines: Dict[str, Pipeline] = {}
    test_preds_map: Dict[str, np.ndarray] = {}

    scoring = {
        "mae": "neg_mean_absolute_error",
        "rmse": "neg_root_mean_squared_error",
        "r2": "r2",
    }

    for model_name, estimator in candidate_models.items():
        # Fresh preprocessor instance inside each model's Pipeline
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("regressor", estimator),
            ]
        )

        # 5-fold cross-validation strictly on the training set
        cv_scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=CV_FOLDS,
            scoring=scoring,
            n_jobs=-1,
        )

        # Fit on full training split & evaluate on held-out test split
        start_time = time.perf_counter()
        pipeline.fit(X_train, y_train)
        fit_time = time.perf_counter() - start_time

        train_pred = pipeline.predict(X_train)
        test_pred = pipeline.predict(X_test)

        train_mae, train_rmse, train_r2 = _compute_metrics(y_train.values, train_pred)
        test_mae, test_rmse, test_r2 = _compute_metrics(y_test.values, test_pred)

        trained_pipelines[model_name] = pipeline
        test_preds_map[model_name] = test_pred

        results.append({
            "Model": model_name,
            "MAE": round(test_mae, 4),
            "RMSE": round(test_rmse, 4),
            "R2": round(test_r2, 4),
            "Train_MAE": round(train_mae, 4),
            "Train_RMSE": round(train_rmse, 4),
            "Train_R2": round(train_r2, 4),
            "CV_MAE": round(float(-cv_scores["test_mae"].mean()), 4),
            "CV_RMSE": round(float(-cv_scores["test_rmse"].mean()), 4),
            "CV_R2": round(float(cv_scores["test_r2"].mean()), 4),
            "Fit_Time_Sec": round(fit_time, 4),
        })

    # Rank models: lowest test RMSE, tie-broken by highest test R^2
    comparison_df = (
        pd.DataFrame(results)
        .sort_values(by=["RMSE", "R2"], ascending=[True, False])
        .reset_index(drop=True)
    )
    comparison_df.insert(0, "Rank", range(1, len(comparison_df) + 1))

    best_row = comparison_df.iloc[0]
    best_model_name = str(best_row["Model"])
    best_pipeline = trained_pipelines[best_model_name]
    best_preds = test_preds_map[best_model_name]

    # Permutation feature importance on held-out test set (model-agnostic)
    perm_result = permutation_importance(
        best_pipeline,
        X_test,
        y_test,
        n_repeats=15,
        random_state=RANDOM_STATE,
        scoring="r2",
        n_jobs=-1,
    )
    importance_df = (
        pd.DataFrame({
            "feature": FEATURE_COLUMNS,
            "importance": np.round(perm_result.importances_mean, 4),
            "std": np.round(perm_result.importances_std, 4),
        })
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )

    # Extract linear coefficients if the best model is Linear Regression
    linear_coefficients: Dict[str, float] | None = None
    if isinstance(best_pipeline.named_steps["regressor"], LinearRegression):
        pre = best_pipeline.named_steps["preprocessor"]
        feature_names_out = pre.get_feature_names_out().tolist()
        coefs = best_pipeline.named_steps["regressor"].coef_
        intercept = float(best_pipeline.named_steps["regressor"].intercept_)
        linear_coefficients = {
            "intercept": round(intercept, 4),
            **{name: round(float(val), 4) for name, val in zip(feature_names_out, coefs)},
        }

    # Save artifacts
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # Save full Pipeline (preprocessing + regressor) to prevent train/serve skew
    joblib.dump(best_pipeline, BEST_MODEL_PATH)
    comparison_df.to_csv(COMPARISON_CSV_PATH, index=False)

    # Save test set actuals & all models' predictions for interactive inspection
    test_pred_df = X_test.copy()
    test_pred_df.insert(0, "order_id", df.loc[X_test.index, ID_COL].values)
    test_pred_df["actual_delivery_time_min"] = y_test.values
    for name, preds in test_preds_map.items():
        safe_col = name.lower().replace(" ", "_").replace("-", "_")
        test_pred_df[f"pred_{safe_col}"] = np.round(preds, 2)
    test_pred_df["best_model_prediction"] = np.round(best_preds, 2)
    test_pred_df["residual"] = np.round(y_test.values - best_preds, 2)
    test_pred_df.to_csv(TEST_PREDICTIONS_CSV_PATH, index=False)

    # Build rich metadata JSON consumed by Streamlit dashboard and tests
    category_values = {
        col: sorted(df[col].dropna().astype(str).unique().tolist())
        for col in CATEGORICAL_FEATURES
    }
    numeric_ranges = {
        col: {
            "min": float(df[col].min()),
            "max": float(df[col].max()),
            "median": float(df[col].median()),
            "mean": round(float(df[col].mean()), 2),
        }
        for col in NUMERIC_FEATURES
    }

    metadata = {
        "best_model_name": best_model_name,
        "selection_criterion": "Lowest Test RMSE (tie-broken by highest Test R²)",
        "best_model_metrics": {
            "MAE": float(best_row["MAE"]),
            "RMSE": float(best_row["RMSE"]),
            "R2": float(best_row["R2"]),
            "Train_R2": float(best_row["Train_R2"]),
            "CV_MAE": float(best_row["CV_MAE"]),
            "CV_RMSE": float(best_row["CV_RMSE"]),
            "CV_R2": float(best_row["CV_R2"]),
        },
        "dataset_info": {
            "filename": "06_food_delivery_time.csv",
            "n_rows": int(len(df)),
            "n_columns": int(df.shape[1]),
            "n_train": int(len(X_train)),
            "n_test": int(len(X_test)),
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
            "cv_folds": CV_FOLDS,
            "missing_values": total_missing,
            "exact_duplicates": exact_dups,
        },
        "feature_columns": FEATURE_COLUMNS,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "target_column": TARGET_COL,
        "excluded_columns": [ID_COL],
        "category_values": category_values,
        "numeric_ranges": numeric_ranges,
        "preprocessing_summary": {
            "numeric": "SimpleImputer(strategy='median') + StandardScaler()",
            "categorical": "SimpleImputer(strategy='most_frequent') + OneHotEncoder(handle_unknown='ignore')",
            "saved_inside_pipeline": True,
            "artifact_path": "models/best_model.pkl",
        },
        "feature_importance": importance_df.to_dict(orient="records"),
        "linear_coefficients": linear_coefficients,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    with METADATA_PATH.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    generate_model_plots(
        comparison_df=comparison_df,
        y_test=y_test,
        best_preds=best_preds,
        best_model_name=best_model_name,
        importance_df=importance_df,
        output_dir=MODEL_PLOTS_DIR,
    )

    print("\n=== Model Comparison (Held-Out Test Set) ===")
    print(comparison_df[["Rank", "Model", "MAE", "RMSE", "R2", "Train_R2", "CV_RMSE"]].to_string(index=False))
    print(f"\nBest Model Selected : {best_model_name}")
    print(f"Saved Pipeline to   : {BEST_MODEL_PATH}")
    print(f"Saved Metadata to   : {METADATA_PATH}")
    print(f"Saved Comparison to : {COMPARISON_CSV_PATH}")
    print(f"Saved Plots to      : {MODEL_PLOTS_DIR}")

    return metadata


if __name__ == "__main__":
    try:
        train_and_evaluate()
    except Exception as exc:
        print(f"Training failed: {exc}", file=sys.stderr)
        sys.exit(1)
