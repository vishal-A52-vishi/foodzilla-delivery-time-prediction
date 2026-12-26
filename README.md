# Foodzilla — Smart Food Delivery Time Prediction Using Machine Learning

A complete, end-to-end Machine Learning internship project that predicts estimated food order delivery time (`delivery_time_min`) using **Linear Regression**, **K-Nearest Neighbors Regressor**, **Decision Tree Regressor**, and **Random Forest Regressor**, deployed through a modern dark-navy **Streamlit** dashboard.

> **Transparency Note:** This project uses the supplied **synthetic** dataset (`06_food_delivery_time.csv`, 5,000 rows × 8 columns). All evaluation metrics and charts are generated from actual model training and testing on this dataset and do not represent live real-world delivery performance.

---

## Project Team

- **VISHAL A**
- **RAM KUMAR V**
- **SARAN KUMAR R**
- **VIGNESHWARAN**

Developed by VISHAL A | RAM KUMAR V | SARAN KUMAR R | VIGNESHWARAN

---

## Key Highlights

- **Real ML backend** trained on the original supplied CSV (no fake scores, no dummy predictions).
- **Leakage-free pipelines**: `ColumnTransformer` (`SimpleImputer` + `StandardScaler` for numeric features; `SimpleImputer` + `OneHotEncoder(handle_unknown="ignore")` for categorical features) fit inside each model's `Pipeline` on training data only.
- **Actual evaluation & 5-fold cross-validation** across 4 regression models using **MAE**, **RMSE**, and **R²**.
- **Automatic model selection**: Saves the winning full `Pipeline` (`models/best_model.pkl`) via Joblib so training and prediction use identical preprocessing.
- **5-page Streamlit dashboard** with a premium dark-navy & electric-blue theme.
- **Automated test suite** (`test_project.py`) verifying dataset integrity, saved artifacts, inference robustness, and every Streamlit page + button click.

---

## Actual Model Results (Held-Out Test Set: 1,000 Unseen Orders)

| Rank | Model | MAE (min) | RMSE (min) | R² | Train R² | 5-Fold CV RMSE |
|---:|---|---:|---:|---:|---:|---:|
| **1** | **Linear Regression** | **3.0704** | **3.8642** | **0.9545** | 0.9512 | **4.0013** |
| 2 | Random Forest Regressor | 3.6615 | 4.6452 | 0.9342 | 0.9824 | 4.9177 |
| 3 | K-Nearest Neighbors Regressor | 4.0850 | 5.2309 | 0.9166 | 1.0000 | 5.4034 |
| 4 | Decision Tree Regressor | 4.7682 | 6.0811 | 0.8872 | 0.9466 | 6.3796 |

**Why did Linear Regression win?** Because delivery time in this dataset scales largely linearly with distance, preparation time, nearby active orders, and additive traffic/weather penalties. Linear Regression recovers those exact global slopes without overfitting (`Train R² = 0.9512`, `Test R² = 0.9545`).

---

## Project Structure

```text
food_delivery_prediction/
├── .streamlit/
│   └── config.toml                    # Dark-navy Streamlit theme config
├── dataset/
│   └── 06_food_delivery_time.csv      # Copy of the original supplied dataset
├── models/
│   ├── best_model.pkl                 # Saved Joblib Pipeline (preprocessor + best model)
│   └── model_metadata.json            # Feature schema, categories, metrics, importance
├── notebooks/
│   └── eda_and_model_training.ipynb   # Reproducible EDA & model training notebook
├── reports/
│   ├── eda_plots/                     # 9 high-DPI exploratory charts (PNG)
│   ├── model_plots/                   # 4 model evaluation & diagnostic charts (PNG)
│   ├── eda_summary.json               # Structured EDA findings
│   ├── model_comparison.csv           # Actual metrics for all 4 regressors
│   ├── test_predictions.csv           # Actual vs predicted values on test split
│   └── technical_report.md            # Detailed technical internship report
├── 06_food_delivery_time.csv          # Original supplied CSV (kept untouched)
├── eda.py                             # Standalone EDA & plot generation script
├── train.py                           # Standalone ML training & evaluation script
├── app.py                             # 5-page Streamlit web application
├── test_project.py                    # Automated pytest verification suite
├── requirements.txt                   # Python dependencies
└── README.md
```

---

## Installation & Execution

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run Exploratory Data Analysis (optional — artifacts already generated)
```bash
python eda.py
```

### 3. Train, evaluate, and save the best ML model (optional — artifacts already generated)
```bash
python train.py
```

### 4. Launch the Streamlit web dashboard
```bash
streamlit run app.py
```
The dashboard opens in your browser at `http://localhost:8501`.

### 5. Run the automated verification suite
```bash
pytest -v
```

---

## Deployment (Important: Why Netlify Returns 404)

This project is a **Python / Streamlit web application** (entry point: `app.py`), **not** a static HTML or React/Vite site. There is no `index.html`, so **Netlify returns `Page not found (404)`** and cannot execute the Python Streamlit server or `scikit-learn` / `joblib` model.

Deploy it on a Python-capable hosting platform instead:

### Option A: Streamlit Community Cloud (Recommended — Free)
1. Push this repository to a **public** GitHub repository (`main` branch).
2. Open https://share.streamlit.io and sign in with GitHub.
3. Click **Create app** → select your repository, branch `main`, and main file path `app.py`.
4. Click **Deploy** (uses `requirements.txt` and `.streamlit/config.toml` automatically).

### Option B: Render (Free Python Web Service)
This repository includes a ready-to-use `render.yaml` Blueprint and `Procfile`.
1. Push this repository to GitHub.
2. Open https://dashboard.render.com → **New** → **Blueprint** → select your repository.
3. Render automatically builds `requirements.txt` and starts Streamlit on `$PORT` with health check `/_stcore/health`.

---

## Supported Input Features

| Feature | Type | Dataset Values / Range |
|---|---|---|
| `preparation_time_min` | Numeric | 5.0 – 91.5 min |
| `distance_km` | Numeric | 0.5 – 20.0 km |
| `traffic` | Categorical | `low`, `medium`, `high` |
| `weather` | Categorical | `clear`, `rain`, `windy` |
| `active_orders_nearby` | Integer | 1 – 11 |
| `order_hour` | Integer | 8 – 23 (UI allows 0–23 with an extrapolation notice outside 8–23) |

`order_id` is **excluded** from model training because it is an arbitrary identifier with no predictive meaning.

---

## Internship Review Guide (Beginner-Friendly Explanation)

- **`eda.py`**: Checks data quality (missing values, duplicates, types), calculates correlations, and creates 9 charts saved in `reports/eda_plots/`.
- **`train.py`**: Splits the data 80/20 first to prevent data leakage, wraps preprocessing (`StandardScaler` + `OneHotEncoder`) inside a scikit-learn `Pipeline`, runs 5-fold cross-validation for all 4 regressors, ranks them by Test RMSE, saves the winning full pipeline to `models/best_model.pkl`, and exports `reports/model_comparison.csv`.
- **`app.py`**: Loads the real saved dataset, metrics, and `best_model.pkl`. Provides 5 pages:
  1. **Home Dashboard**: Overview, KPIs, schema, ML workflow.
  2. **Data Analysis**: Interactive filters, missing values, summary stats, and EDA charts.
  3. **Model Comparison**: Metrics table, bar charts, Actual vs Predicted, residuals, feature importance.
  4. **Delivery Time Prediction**: Form with `"Predict Delivery Time"` button returning real inference + ± RMSE interval + benchmark comparison.
  5. **Model Information**: Plain-English explanation of algorithms, metrics, leakage prevention, and why Linear Regression won.
- **`test_project.py`**: Automated tests verifying dataset integrity, saved files, real predictions, unknown-category resilience, and every Streamlit page.

### Common Review Questions You Can Answer Confidently
1. **Why exclude `order_id`?** It's just a row ID (`1..5000`); keeping it risks memorizing meaningless numbers.
2. **How did you prevent data leakage?** By splitting train/test *before* preprocessing and fitting `StandardScaler`/`OneHotEncoder` inside a `Pipeline` on training folds only.
3. **Why did Linear Regression beat Random Forest?** Because the underlying delivery-time relationship in this dataset is mostly linear/additive, so a linear model fits the exact trend with lower variance than step-function trees.
4. **Why show both MAE and RMSE?** MAE tells the typical error in minutes (`3.07 min`); RMSE penalizes larger errors more strongly (`3.86 min`).
5. **What weather categories does the model support?** `clear`, `rain`, and `windy` — strictly matching the supplied dataset (no invented categories).
