"""
Build script to export real trained ML artifacts into the static `dist/` folder
for Netlify hosting (where Python Streamlit servers cannot run directly).

Everything exported into `dist/model_bundle.json` and `dist/assets/` is read
directly from the real trained artifacts:
- models/best_model.pkl (exact StandardScaler + OneHotEncoder + OLS weights)
- models/model_metadata.json
- reports/eda_summary.json
- reports/model_comparison.csv
- reports/eda_plots/*.png
- reports/model_plots/*.png
- dataset/06_food_delivery_time.csv (preview rows + describe stats)

The script also verifies mathematically that the exported JSON weights match
`best_model.predict()` across all 1,000 held-out test records to < 1e-9 min.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DIST = ROOT / "dist"
ASSETS = DIST / "assets"

DATA_PATH = ROOT / "dataset" / "06_food_delivery_time.csv"
MODEL_PATH = ROOT / "models" / "best_model.pkl"
METADATA_PATH = ROOT / "models" / "model_metadata.json"
EDA_SUMMARY_PATH = ROOT / "reports" / "eda_summary.json"
COMPARISON_PATH = ROOT / "reports" / "model_comparison.csv"
TEST_PRED_PATH = ROOT / "reports" / "test_predictions.csv"


def export_linear_weights(pipeline) -> dict:
    pre = pipeline.named_steps["preprocessor"]
    reg = pipeline.named_steps["regressor"]
    num_features = list(pre.transformers_[0][2])
    cat_features = list(pre.transformers_[1][2])

    scaler = pre.named_transformers_["num"].named_steps["scaler"]
    encoder = pre.named_transformers_["cat"].named_steps["encoder"]
    feature_names_out = list(pre.get_feature_names_out())
    coefs = reg.coef_.tolist()

    return {
        "model_type": type(reg).__name__,
        "numeric_features": num_features,
        "scaler_mean": [float(v) for v in scaler.mean_],
        "scaler_scale": [float(v) for v in scaler.scale_],
        "categorical_features": cat_features,
        "categories": {
            col: [str(v) for v in cats]
            for col, cats in zip(cat_features, encoder.categories_)
        },
        "intercept": float(reg.intercept_),
        "coefficients": {name: float(val) for name, val in zip(feature_names_out, coefs)},
    }


def verify_export_matches_sklearn(pipeline, weights: dict, metadata: dict) -> float:
    test_df = pd.read_csv(TEST_PRED_PATH)
    X_sample = test_df[metadata["feature_columns"]]
    sklearn_preds = pipeline.predict(X_sample)

    js_equiv_preds = []
    for _, row in X_sample.iterrows():
        y = weights["intercept"]
        for i, col in enumerate(weights["numeric_features"]):
            z = (float(row[col]) - weights["scaler_mean"][i]) / weights["scaler_scale"][i]
            y += weights["coefficients"][f"num__{col}"] * z
        for col in weights["categorical_features"]:
            val = str(row[col])
            key = f"cat__{col}_{val}"
            if key in weights["coefficients"]:
                y += weights["coefficients"][key]
        js_equiv_preds.append(y)

    max_diff = float(np.max(np.abs(sklearn_preds - np.array(js_equiv_preds))))
    assert max_diff < 1e-9, f"Exported weights differ from sklearn by {max_diff}"
    return max_diff


def main() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_PATH)
    pipeline = joblib.load(MODEL_PATH)
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    eda_summary = json.loads(EDA_SUMMARY_PATH.read_text(encoding="utf-8"))
    comparison = pd.read_csv(COMPARISON_PATH).to_dict(orient="records")

    weights = export_linear_weights(pipeline)
    max_diff = verify_export_matches_sklearn(pipeline, weights, metadata)

    # Copy all real EDA & model diagnostic plots into dist/assets/
    eda_plots = []
    for p in sorted((ROOT / "reports" / "eda_plots").glob("*.png")):
        shutil.copy2(p, ASSETS / p.name)
        eda_plots.append(p.name)

    model_plots = []
    for p in sorted((ROOT / "reports" / "model_plots").glob("*.png")):
        shutil.copy2(p, ASSETS / p.name)
        model_plots.append(p.name)

    # Build statistical summary for numerical columns
    desc = df.drop(columns=["order_id"]).describe().T[
        ["count", "mean", "std", "min", "25%", "50%", "75%", "max"]
    ].round(2)
    stats_rows = [
        {"column": col, **{k: float(v) for k, v in row.items()}}
        for col, row in desc.iterrows()
    ]

    # Missing value summary
    missing_rows = [
        {
            "column": col,
            "dtype": str(df[col].dtype),
            "missing": int(df[col].isna().sum()),
            "missing_pct": round(100.0 * float(df[col].isna().sum()) / len(df), 2),
            "unique": int(df[col].nunique()),
        }
        for col in df.columns
    ]

    # Sample 300 real rows for interactive client-side filtering & preview
    preview_rows = df.head(300).to_dict(orient="records")

    bundle = {
        "app_name": "Foodzilla",
        "project_title": "Food Delivery Time Prediction System",
        "creators": [
            "VISHAL A",
            "RAM KUMAR V",
            "SARAN KUMAR R",
            "VIGNESHWARAN",
        ],
        "metadata": metadata,
        "eda_summary": eda_summary,
        "model_comparison": comparison,
        "model_weights": weights,
        "stats_rows": stats_rows,
        "missing_rows": missing_rows,
        "preview_rows": preview_rows,
        "eda_plots": eda_plots,
        "model_plots": model_plots,
        "verification_max_diff": max_diff,
    }

    out_json = DIST / "model_bundle.json"
    out_json.write_text(json.dumps(bundle, indent=2), encoding="utf-8")

    print(f"Exported {out_json} ({out_json.stat().st_size / 1024:.1f} KB)")
    print(f"Copied {len(eda_plots)} EDA plots and {len(model_plots)} model plots to {ASSETS}")
    print(f"Verified JS/sklearn prediction equivalence on 1,000 test rows: max |diff| = {max_diff:.3e}")


if __name__ == "__main__":
    main()
