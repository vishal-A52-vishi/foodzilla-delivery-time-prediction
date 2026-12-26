"""
Automated verification & testing suite for Smart Food Delivery Time Prediction.

Tests:
- Original and copied dataset integrity (no deletion/modification).
- Generated EDA, training, and model artifacts exist.
- Model comparison contains all four required regressors with valid metrics.
- Saved Joblib Pipeline excludes `order_id`, handles unknown categories safely,
  and produces realistic predictions on unseen inputs.
- Streamlit AppTest verifies all 5 dashboard pages and the
  "Predict Delivery Time" workflow execute without exceptions.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent
ORIG_DATA = ROOT / "06_food_delivery_time.csv"
COPY_DATA = ROOT / "dataset" / "06_food_delivery_time.csv"
MODEL_PATH = ROOT / "models" / "best_model.pkl"
METADATA_PATH = ROOT / "models" / "model_metadata.json"
COMPARISON_PATH = ROOT / "reports" / "model_comparison.csv"
TEST_PRED_PATH = ROOT / "reports" / "test_predictions.csv"
EDA_SUMMARY_PATH = ROOT / "reports" / "eda_summary.json"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_dataset_integrity() -> None:
    assert ORIG_DATA.exists(), "Original CSV must not be deleted."
    assert COPY_DATA.exists(), "Dataset copy must exist in dataset/."
    assert _sha256(ORIG_DATA) == _sha256(COPY_DATA), "Copied CSV must match original byte-for-byte."

    df = pd.read_csv(COPY_DATA)
    expected_cols = [
        "order_id",
        "preparation_time_min",
        "distance_km",
        "traffic",
        "weather",
        "active_orders_nearby",
        "order_hour",
        "delivery_time_min",
    ]
    assert list(df.columns) == expected_cols
    assert len(df) == 5000
    assert df.isna().sum().sum() == 0
    assert df.duplicated().sum() == 0


def test_artifacts_exist() -> None:
    for path in [MODEL_PATH, METADATA_PATH, COMPARISON_PATH, TEST_PRED_PATH, EDA_SUMMARY_PATH]:
        assert path.exists(), f"Missing artifact: {path}"
        assert path.stat().st_size > 0, f"Empty artifact: {path}"

    eda_plots = list((ROOT / "reports" / "eda_plots").glob("*.png"))
    model_plots = list((ROOT / "reports" / "model_plots").glob("*.png"))
    assert len(eda_plots) >= 8, f"Expected >=8 EDA plots, found {len(eda_plots)}"
    assert len(model_plots) >= 4, f"Expected >=4 model plots, found {len(model_plots)}"


def test_model_comparison_metrics() -> None:
    comp = pd.read_csv(COMPARISON_PATH)
    required_models = {
        "Linear Regression",
        "K-Nearest Neighbors Regressor",
        "Decision Tree Regressor",
        "Random Forest Regressor",
    }
    assert set(comp["Model"]) == required_models
    for col in ["MAE", "RMSE", "R2", "Train_R2", "CV_RMSE"]:
        assert comp[col].notna().all()
        assert np.isfinite(comp[col]).all()

    # Best model must have lowest RMSE
    best_row = comp.iloc[0]
    assert best_row["RMSE"] == comp["RMSE"].min()
    assert best_row["R2"] > 0.70, f"Unexpectedly low R2: {best_row['R2']}"


def test_pipeline_inference_and_robustness() -> None:
    pipeline = joblib.load(MODEL_PATH)
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))

    assert "preprocessor" in pipeline.named_steps
    assert "regressor" in pipeline.named_steps
    assert "order_id" not in metadata["feature_columns"]
    assert "order_id" in metadata["excluded_columns"]

    # Unseen baseline vs harder scenario sanity check
    easy_order = pd.DataFrame([{
        "preparation_time_min": 8.0,
        "distance_km": 2.0,
        "active_orders_nearby": 1,
        "order_hour": 14,
        "traffic": "low",
        "weather": "clear",
    }])
    hard_order = pd.DataFrame([{
        "preparation_time_min": 35.0,
        "distance_km": 16.0,
        "active_orders_nearby": 10,
        "order_hour": 20,
        "traffic": "high",
        "weather": "rain",
    }])

    p_easy = float(pipeline.predict(easy_order)[0])
    p_hard = float(pipeline.predict(hard_order)[0])
    assert np.isfinite(p_easy) and p_easy > 0
    assert np.isfinite(p_hard) and p_hard > p_easy

    # Ensure pipeline matches saved test_predictions.csv exactly
    test_preds = pd.read_csv(TEST_PRED_PATH)
    sample_X = test_preds[metadata["feature_columns"]].head(10)
    recomputed = pipeline.predict(sample_X)
    np.testing.assert_allclose(recomputed, test_preds["best_model_prediction"].head(10).values, atol=0.02)

    # Unknown category & out-of-range hour (0-23) must not crash
    edge_order = pd.DataFrame([{
        "preparation_time_min": 15.0,
        "distance_km": 5.0,
        "active_orders_nearby": 3,
        "order_hour": 2,
        "traffic": "unknown_level",
        "weather": "foggy",
    }])
    p_edge = float(pipeline.predict(edge_order)[0])
    assert np.isfinite(p_edge) and p_edge > 0


def test_streamlit_all_pages_and_prediction() -> None:
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30)
    at.run()
    assert not at.exception, f"Home page error: {at.exception}"

    pages = [
        "🏠 Home Dashboard",
        "📊 Data Analysis",
        "⚖️ Model Comparison",
        "⏱️ Delivery Time Prediction",
        "ℹ️ Model Information",
    ]
    creators = ["VISHAL A", "RAM KUMAR V", "SARAN KUMAR R", "VIGNESHWARAN"]
    for page_name in pages:
        at.sidebar.radio[0].set_value(page_name).run()
        assert not at.exception, f"Page '{page_name}' raised exception: {at.exception}"
        page_md = " ".join(m.value for m in at.markdown)
        # Footer must appear on every page
        assert "Developed by" in page_md
        for creator in creators:
            assert creator in page_md, f"Creator '{creator}' missing on page '{page_name}'"
        if page_name == "🏠 Home Dashboard":
            assert "Food Delivery Time Prediction System" in page_md
            assert "Meet the Project Creators" in page_md
        if page_name == "ℹ️ Model Information":
            assert "Project Team" in page_md

    # Switch back to prediction page and click "Predict Delivery Time"
    at.sidebar.radio[0].set_value("⏱️ Delivery Time Prediction").run()
    assert not at.exception
    predict_buttons = [b for b in at.button if "Predict Delivery Time" in b.label]
    assert len(predict_buttons) == 1, f"Expected Predict button, found: {[b.label for b in at.button]}"
    predict_buttons[0].click().run()
    assert not at.exception, f"Prediction click raised exception: {at.exception}"

    # Check rendered markdown contains estimated delivery time in minutes
    rendered_md = " ".join(m.value for m in at.markdown)
    assert "Estimated Delivery Time" in rendered_md
    assert "min" in rendered_md
