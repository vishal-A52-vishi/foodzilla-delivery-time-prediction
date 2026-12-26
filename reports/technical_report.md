# Technical Project Report: Smart Food Delivery Time Prediction Using Machine Learning

**Project Team:** VISHAL A | RAM KUMAR V | SARAN KUMAR R | VIGNESHWARAN

## 1. Executive Summary

This report documents the design, exploratory data analysis (EDA), machine learning modeling, evaluation, deployment, and verification of the **Smart Food Delivery Time Prediction System**. Built on the supplied synthetic dataset (`06_food_delivery_time.csv`, **5,000 records × 8 columns**), the system trains and compares four supervised regression algorithms inside leakage-free scikit-learn pipelines and deploys the best-performing model in a modern, dark-navy Streamlit web application.

**Key Result:** **Linear Regression** achieved the best generalization performance on the held-out test set (1,000 unseen orders):
- **Test MAE:** `3.0704` minutes
- **Test RMSE:** `3.8642` minutes
- **Test R²:** `0.9545` (explains 95.45% of delivery time variance)
- **5-Fold Cross-Validation RMSE:** `4.0013` minutes

> **Academic Transparency Note:** The supplied CSV is a synthetic dataset. All evaluation metrics reflect performance on this dataset and demonstrate sound ML engineering methodology rather than real-world restaurant or courier SLA performance.

---

## 2. Dataset Overview & Data Quality

| Property | Value |
|---|---|
| File | `dataset/06_food_delivery_time.csv` (original root copy preserved untouched) |
| Records | 5,000 |
| Columns | 8 (`order_id`, 6 input features, 1 target) |
| Target Variable | `delivery_time_min` (continuous, minutes) |
| Excluded Column | `order_id` (unique identifier; 5,000 unique values) |
| Missing Values | 0 across all columns |
| Exact Duplicate Rows | 0 |

### Feature Summary

| Feature | Type | Observed Range / Categories | Notes |
|---|---|---|---|
| `preparation_time_min` | Numeric (float) | 5.0 – 91.5 min (mean 19.02, median 16.8) | Strong positive correlation (`r = 0.5258`) |
| `distance_km` | Numeric (float) | 0.5 – 20.0 km (mean 10.28, median 10.23) | Strongest linear driver (`r = 0.6738`) |
| `active_orders_nearby` | Numeric (int) | 1 – 11 orders (mean 5.96, median 6) | Moderate positive correlation (`r = 0.1960`) |
| `order_hour` | Numeric (int) | 8 – 23 (mean 15.49, median 16) | Negligible linear correlation (`r = -0.0032`) |
| `traffic` | Categorical | `low` (1,825), `medium` (2,244), `high` (931) | Mean delivery: 49.92 / 57.42 / 69.00 min |
| `weather` | Categorical | `clear` (3,521), `rain` (977), `windy` (502) | Mean delivery: 55.17 / 63.86 / 54.82 min |
| `delivery_time_min` | Target (float) | 8.3 – 133.1 min (mean 56.84, median 56.50, std 18.09) | Q25 = 44.0 min, Q75 = 68.6 min |

Note: The dataset contains `weather` categories `clear`, `rain`, and `windy` (not `stormy` or `foggy`), and `order_hour` spans `8` to `23`. The prediction UI dynamically populates supported categories from metadata and displays an extrapolation warning when a user selects an hour outside `8–23`.

---

## 3. Methodology & Leakage Prevention

1. **Feature / Target Separation:** `order_id` is dropped prior to modeling; only the 6 operational features are used to predict `delivery_time_min`.
2. **Train / Test Split:** `80%` training (**4,000 rows**) / `20%` held-out testing (**1,000 rows**) using `random_state=42`.
3. **Preprocessing Pipeline (`ColumnTransformer`):**
   - **Numeric features:** `SimpleImputer(strategy="median")` → `StandardScaler()`
   - **Categorical features:** `SimpleImputer(strategy="most_frequent")` → `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`
4. **Leakage Prevention:** Every model wraps a fresh `ColumnTransformer` inside a scikit-learn `Pipeline`. All imputers, scalers, and encoders are fit **strictly** inside training folds during 5-fold cross-validation and only on `X_train` before final test evaluation.
5. **Artifact Persistence:** The winning **full Pipeline** (preprocessing + regressor) is saved to `models/best_model.pkl` via `joblib.dump`, guaranteeing identical preprocessing during training and Streamlit inference.

---

## 4. Model Comparison Results

All scores below are actual values computed by [train.py](file:///c:/Users/91994/OneDrive/Desktop/food_delivery_prediction/train.py) and stored in [reports/model_comparison.csv](file:///c:/Users/91994/OneDrive/Desktop/food_delivery_prediction/reports/model_comparison.csv).

| Rank | Model | Test MAE (min) | Test RMSE (min) | Test R² | Train R² | CV MAE (min) | CV RMSE (min) | CV R² | Fit Time (s) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | **Linear Regression** | **3.0704** | **3.8642** | **0.9545** | 0.9512 | 3.1933 | **4.0013** | 0.9508 | **0.0234** |
| 2 | Random Forest Regressor | 3.6615 | 4.6452 | 0.9342 | 0.9824 | 3.8498 | 4.9177 | 0.9256 | 0.8516 |
| 3 | K-Nearest Neighbors Regressor | 4.0850 | 5.2309 | 0.9166 | 1.0000 | 4.2147 | 5.4034 | 0.9104 | 0.0309 |
| 4 | Decision Tree Regressor | 4.7682 | 6.0811 | 0.8872 | 0.9466 | 4.9791 | 6.3796 | 0.8750 | 0.0407 |

### Why Linear Regression Performed Best

1. **Additive Underlying Structure:** Delivery time in this dataset grows linearly with `distance_km`, `preparation_time_min`, and `active_orders_nearby`, with consistent additive shifts for `traffic` and `weather`. Linear Regression recovers those exact global slopes directly.
2. **Superior Generalization (Zero Overfitting):** Its Train R² (`0.9512`) and Test R² (`0.9545`) align closely, and its 5-fold CV RMSE (`4.0013`) matches its Test RMSE (`3.8642`).
3. **Tree & Distance Limitations Here:**
   - **Random Forest** achieves `Train R² = 0.9824` vs `Test R² = 0.9342`, showing mild overfitting and piecewise-constant step approximation error along smooth linear trends.
   - **KNN (`weights='distance'`)** memorizes training samples (`Train R² = 1.0000`) and struggles near edges/sparse combinations in 10-dimensional scaled + one-hot space.
   - **Decision Tree** shows the highest variance and coarsest step predictions (`Test RMSE = 6.0811 min`).
4. **Operational Efficiency:** Fits in `0.0234 s` with instant, fully interpretable coefficients.

---

## 5. Feature Importance & Standardized Coefficients (Best Model)

| Feature | Permutation Importance (R² Drop) | Std Dev |
|---|---:|---:|
| `distance_km` | 0.9650 | 0.0336 |
| `preparation_time_min` | 0.6218 | 0.0210 |
| `traffic` | 0.2544 | 0.0064 |
| `active_orders_nearby` | 0.0785 | 0.0030 |
| `weather` | 0.0771 | 0.0041 |
| `order_hour` | 0.0000 | 0.0000 |

Standardized Linear Regression coefficients (baseline intercept: `59.78 min`):
- `distance_km`: `+12.19 min` per standard deviation
- `preparation_time_min`: `+9.79 min` per standard deviation
- `active_orders_nearby`: `+3.55 min` per standard deviation
- `order_hour`: `+0.005 min` per standard deviation (negligible impact)
- `traffic`: `high` (`+9.48`), `medium` (`-0.77`), `low` (`-8.71`) — ~`18.2 min` spread between low and high traffic
- `weather`: `rain` (`+6.10`), `clear` (`-2.98`), `windy` (`-3.12`) — ~`9.1 min` rain penalty

---

## 6. Generated Visual Artifacts

- **EDA Plots (`reports/eda_plots/`):**
  - `delivery_time_distribution.png`
  - `traffic_distribution.png`
  - `weather_distribution.png`
  - `distance_vs_delivery_time.png`
  - `prep_time_vs_delivery_time.png`
  - `order_hour_vs_delivery_time.png`
  - `active_orders_vs_delivery_time.png`
  - `categorical_boxplots.png`
  - `correlation_heatmap.png`
- **Model Diagnostic Plots (`reports/model_plots/`):**
  - `model_comparison_metrics.png`
  - `actual_vs_predicted.png`
  - `residuals_distribution.png`
  - `feature_importance.png`

---

## 7. Streamlit Web Application

The dark-navy multi-page dashboard (`app.py`) delivers five functional pages:
1. **Home Dashboard** — Project overview, real KPI cards, champion model snapshot, dataset schema, ML workflow, and synthetic data transparency notice.
2. **Data Analysis** — Interactive dataset filter & preview, missing value report, summary statistics, and all visual EDA charts organized into tabs.
3. **Model Comparison** — Evaluation table with best-score highlighting, comparative metric bar charts, Actual vs Predicted scatter, residual error plots, permutation feature importance, and linear coefficients.
4. **Delivery Time Prediction** — Interactive order form using actual dataset categories, `"Predict Delivery Time"` button running live inference via `models/best_model.pkl`, ± RMSE range, benchmark chart, extrapolation notice for hours outside `8–23`, and session prediction history.
5. **Model Information** — Beginner-friendly explanations of regression, all four algorithms, MAE/RMSE/R² formulas populated with actual results, why Linear Regression won, and data leakage prevention.

---

## 8. Limitations & Future Work

- **Synthetic Data:** Predictions reflect synthetic patterns; real-world deployment would require historical GPS traces, real restaurant prep queues, courier availability, and holiday/peak-hour effects.
- **Time Feature Signal:** `order_hour` has virtually zero effect in this dataset (`r = -0.0032`). On real delivery logs, rush-hour nonlinearities (e.g., 12:00–14:00, 19:00–21:00) often benefit from cyclical encoding (`sin`/`cos`) and gradient boosting models (XGBoost / LightGBM).
- **Prediction Intervals:** Adding quantile regression or conformal prediction intervals would provide calibrated uncertainty bounds instead of symmetric `± RMSE`.
