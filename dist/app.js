/**
 * Foodzilla — Food Delivery Time Prediction System (Static Netlify Build)
 *
 * Inference executes the EXACT exported StandardScaler + OneHotEncoder +
 * Ordinary Least Squares weights from `models/best_model.pkl`
 * (verified against scikit-learn across 1,000 test records, max |diff| < 1e-9).
 */

let BUNDLE = null;
let CURRENT_PAGE = "home";
let CURRENT_EDA_TAB = "overview";
let PREDICTION_HISTORY = [];
let LAST_PREDICTION = null;

function fmtCat(v) {
  return String(v).replace(/_/g, " ").trim().replace(/\b\w/g, (c) => c.toUpperCase());
}

function initials(name) {
  const parts = name.trim().split(/\s+/).filter(Boolean);
  return parts.length === 1 ? parts[0][0] : `${parts[0][0]}${parts[parts.length - 1][0]}`;
}

function renderCreatorsSection(heading) {
  const cards = BUNDLE.creators
    .map(
      (name) => `
      <div class="creator-card">
        <div class="creator-avatar">${initials(name)}</div>
        <div class="creator-name">${name}</div>
      </div>`
    )
    .join("");
  return `
    <section class="creators-section">
      <h3 class="section-heading">👥 ${heading}</h3>
      <div class="creators-grid">${cards}</div>
    </section>`;
}

/** Exact scikit-learn Pipeline prediction in JavaScript */
function predictDeliveryMinutes(input) {
  const w = BUNDLE.model_weights;
  let y = w.intercept;
  w.numeric_features.forEach((col, i) => {
    const z = (Number(input[col]) - w.scaler_mean[i]) / w.scaler_scale[i];
    y += w.coefficients[`num__${col}`] * z;
  });
  w.categorical_features.forEach((col) => {
    const key = `cat__${col}_${String(input[col])}`;
    if (Object.prototype.hasOwnProperty.call(w.coefficients, key)) {
      y += w.coefficients[key];
    }
  });
  return y;
}

function renderHome() {
  const m = BUNDLE.metadata;
  const bm = m.best_model_metrics;
  const ds = m.dataset_info;
  const ts = BUNDLE.eda_summary.target_stats;
  const trafficList = m.category_values.traffic.map(fmtCat).join(", ");
  const weatherList = m.category_values.weather.map(fmtCat).join(", ");

  const schemaRows = [
    ["order_id", "Integer", "Excluded (ID)"],
    ["preparation_time_min", "Numeric", "Input Feature"],
    ["distance_km", "Numeric", "Input Feature"],
    ["traffic", "Categorical", "Input Feature"],
    ["weather", "Categorical", "Input Feature"],
    ["active_orders_nearby", "Integer", "Input Feature"],
    ["order_hour", "Integer", "Input Feature"],
    ["delivery_time_min", "Numeric", "Target Variable"],
  ]
    .map(([c, t, r]) => `<tr><td><code>${c}</code></td><td>${t}</td><td>${r}</td></tr>`)
    .join("");

  const steps = [
    ["Step 01", "Data Loading", "Inspect schema, types, missing values & duplicates."],
    ["Step 02", "EDA", "Explore distributions, outliers & correlations."],
    ["Step 03", "Preprocessing", "Impute, scale numeric & one-hot encode in Pipeline."],
    ["Step 04", "Model Training", "Fit 4 regressors with 80/20 split & 5-fold CV."],
    ["Step 05", "Evaluation", "Compare MAE, RMSE & R²; pick best on test RMSE."],
    ["Step 06", "Deployment", "Export exact trained weights for live inference."],
  ]
    .map(
      ([n, name, desc]) => `
      <div class="workflow-step">
        <div class="step-num">${n}</div>
        <div class="step-name">${name}</div>
        <div class="step-desc">${desc}</div>
      </div>`
    )
    .join("");

  return `
    <div class="page-view">
      <div class="hero-banner">
        <div class="hero-badge">Foodzilla · Machine Learning · Regression Analytics</div>
        <h1 class="hero-title">Food Delivery Time Prediction System</h1>
        <p class="hero-subtitle">
          An end-to-end Machine Learning system powered by Foodzilla that estimates food order
          delivery time using preparation time, delivery distance, traffic, weather conditions,
          nearby active orders, and order hour — trained and evaluated on the supplied
          5,000-record dataset with leakage-free preprocessing pipelines.
        </p>
      </div>

      <div class="grid-4">
        <div class="kpi-card">
          <div class="kpi-label">Total Records</div>
          <div class="kpi-value">${ds.n_rows.toLocaleString()}</div>
          <div class="kpi-sub">${ds.n_train.toLocaleString()} train · ${ds.n_test.toLocaleString()} test</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Input Features</div>
          <div class="kpi-value">${m.feature_columns.length}</div>
          <div class="kpi-sub">4 numeric · 2 categorical (order_id excluded)</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Best Model R²</div>
          <div class="kpi-value">${bm.R2.toFixed(4)}</div>
          <div class="kpi-sub">${m.best_model_name}</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Best Test RMSE</div>
          <div class="kpi-value">${bm.RMSE.toFixed(2)} min</div>
          <div class="kpi-sub">MAE: ${bm.MAE.toFixed(2)} min</div>
        </div>
      </div>

      <div class="grid-2-asym">
        <div>
          <div class="section-card">
            <div class="section-title">🎯 Project Objective</div>
            <p style="color:#cbd5e1; margin-bottom:0.8rem; font-size:0.93rem;">
              Accurate delivery-time estimation helps food platforms manage customer expectations,
              schedule riders efficiently, and reduce late-delivery cancellations. This project
              trains and compares four regression algorithms — <strong>Linear Regression</strong>,
              <strong>K-Nearest Neighbors</strong>, <strong>Decision Tree</strong>, and
              <strong>Random Forest</strong> — to find the most accurate predictor for
              <code>delivery_time_min</code>.
            </p>
            <div>
              <span class="pill">Leakage-Free Pipeline</span>
              <span class="pill">5-Fold Cross-Validation</span>
              <span class="pill">4 Regression Models</span>
              <span class="pill pill-emerald">Joblib Exported Weights</span>
              <span class="pill">Live Inference</span>
            </div>
          </div>

          <div class="section-card">
            <div class="section-title">📌 Dataset Quick Facts</div>
            <div class="table-wrap">
              <table>
                <tbody>
                  <tr><td>Source File</td><td><code>${ds.filename}</code></td></tr>
                  <tr><td>Missing / Duplicates</td><td><strong>${ds.missing_values} / ${ds.exact_duplicates}</strong></td></tr>
                  <tr><td>Traffic Categories</td><td><strong>${trafficList}</strong></td></tr>
                  <tr><td>Weather Categories</td><td><strong>${weatherList}</strong></td></tr>
                  <tr><td>Order Hour Range</td><td><strong>${BUNDLE.eda_summary.feature_ranges.order_hour.min} – ${BUNDLE.eda_summary.feature_ranges.order_hour.max} hrs</strong></td></tr>
                  <tr><td>Target Mean / Range</td><td><strong>${ts.mean} min (${ts.min}–${ts.max})</strong></td></tr>
                </tbody>
              </table>
            </div>
          </div>
        </div>

        <div>
          <div class="section-card">
            <div class="section-title">🏆 Current Champion Model</div>
            <div style="font-size:1.35rem; font-weight:800; color:#10b981; margin-bottom:0.35rem;">${m.best_model_name}</div>
            <p style="color:#94a3b8; font-size:0.86rem; margin-bottom:0.85rem;">
              Selected strictly by lowest held-out Test RMSE (${bm.RMSE.toFixed(4)} min) and highest
              Test R² (${bm.R2.toFixed(4)}) across all ${BUNDLE.model_comparison.length} evaluated algorithms.
            </p>
            <div style="display:flex; gap:1.3rem; flex-wrap:wrap;">
              <div><small style="color:#94a3b8; font-size:0.72rem;">TEST MAE</small><div style="font-size:1.15rem; font-weight:800;">${bm.MAE.toFixed(3)} min</div></div>
              <div><small style="color:#94a3b8; font-size:0.72rem;">TEST RMSE</small><div style="font-size:1.15rem; font-weight:800;">${bm.RMSE.toFixed(3)} min</div></div>
              <div><small style="color:#94a3b8; font-size:0.72rem;">5-FOLD CV RMSE</small><div style="font-size:1.15rem; font-weight:800;">${bm.CV_RMSE.toFixed(3)} min</div></div>
            </div>
          </div>

          <div class="section-card">
            <div class="section-title">📋 Dataset Columns & Roles</div>
            <div class="table-wrap">
              <table>
                <thead><tr><th>Column</th><th>Type</th><th>Role</th></tr></thead>
                <tbody>${schemaRows}</tbody>
              </table>
            </div>
          </div>
        </div>
      </div>

      <h3 class="section-heading">🔄 Machine Learning Workflow</h3>
      <div class="grid-6">${steps}</div>

      <div class="note-box">
        <strong>Dataset Scope Note:</strong> This project uses the supplied synthetic dataset
        (<code>06_food_delivery_time.csv</code>) for academic and internship demonstration.
        Metrics reflect performance on this dataset and should not be interpreted as live
        real-world restaurant or courier delivery performance.
      </div>

      ${renderCreatorsSection("Meet the Project Creators")}
    </div>`;
}

function renderEDA() {
  const es = BUNDLE.eda_summary;
  const missRows = BUNDLE.missing_rows
    .map(
      (r) =>
        `<tr><td><code>${r.column}</code></td><td>${r.dtype}</td><td>${r.missing}</td><td>${r.missing_pct}%</td><td>${r.unique.toLocaleString()}</td></tr>`
    )
    .join("");
  const statRows = BUNDLE.stats_rows
    .map(
      (r) =>
        `<tr><td><code>${r.column}</code></td><td>${r.count.toFixed(0)}</td><td>${r.mean.toFixed(2)}</td><td>${r.std.toFixed(2)}</td><td>${r.min.toFixed(2)}</td><td>${r["25%"].toFixed(2)}</td><td>${r["50%"].toFixed(2)}</td><td>${r["75%"].toFixed(2)}</td><td>${r.max.toFixed(2)}</td></tr>`
    )
    .join("");

  let tabContent = "";
  if (CURRENT_EDA_TAB === "overview") {
    tabContent = `
      <div class="section-card">
        <div class="section-title">Filter & Preview Dataset (Sample of first 300 real rows)</div>
        <div class="filters-row">
          <div>
            <label class="form-label" for="edaTraffic">Traffic Condition</label>
            <select id="edaTraffic">
              <option value="all">All Traffic Levels</option>
              ${BUNDLE.metadata.category_values.traffic.map((t) => `<option value="${t}">${fmtCat(t)}</option>`).join("")}
            </select>
          </div>
          <div>
            <label class="form-label" for="edaWeather">Weather Condition</label>
            <select id="edaWeather">
              <option value="all">All Weather Types</option>
              ${BUNDLE.metadata.category_values.weather.map((w) => `<option value="${w}">${fmtCat(w)}</option>`).join("")}
            </select>
          </div>
          <div>
            <label class="form-label" for="edaLimit">Rows to Show</label>
            <select id="edaLimit">
              <option value="10">10 rows</option>
              <option value="15" selected>15 rows</option>
              <option value="30">30 rows</option>
              <option value="50">50 rows</option>
            </select>
          </div>
        </div>
        <div id="edaPreviewTable"></div>
      </div>

      <div class="grid-2-asym">
        <div class="section-card">
          <div class="section-title">Statistical Summary (Numerical Columns)</div>
          <div class="table-wrap">
            <table>
              <thead><tr><th>Column</th><th>Count</th><th>Mean</th><th>Std</th><th>Min</th><th>25%</th><th>50%</th><th>75%</th><th>Max</th></tr></thead>
              <tbody>${statRows}</tbody>
            </table>
          </div>
        </div>
        <div class="section-card">
          <div class="section-title">Missing Value Analysis</div>
          <div class="table-wrap">
            <table>
              <thead><tr><th>Column</th><th>Dtype</th><th>Missing</th><th>%</th><th>Unique</th></tr></thead>
              <tbody>${missRows}</tbody>
            </table>
          </div>
        </div>
      </div>`;
  } else if (CURRENT_EDA_TAB === "dist") {
    tabContent = `
      <div class="plot-card"><img src="./assets/delivery_time_distribution.png" alt="Delivery Time Distribution" /><div class="plot-caption">Distribution of Food Delivery Time (minutes)</div></div>
      <div class="grid-2">
        <div class="plot-card"><img src="./assets/traffic_distribution.png" alt="Traffic Distribution" /><div class="plot-caption">Order Distribution by Traffic Condition</div></div>
        <div class="plot-card"><img src="./assets/weather_distribution.png" alt="Weather Distribution" /><div class="plot-caption">Order Distribution by Weather Condition</div></div>
      </div>`;
  } else if (CURRENT_EDA_TAB === "rel") {
    tabContent = `
      <div class="grid-2">
        <div class="plot-card"><img src="./assets/distance_vs_delivery_time.png" alt="Distance vs Delivery Time" /><div class="plot-caption">Delivery Distance vs. Delivery Time (coloured by Traffic)</div></div>
        <div class="plot-card"><img src="./assets/prep_time_vs_delivery_time.png" alt="Prep Time vs Delivery Time" /><div class="plot-caption">Preparation Time vs. Delivery Time</div></div>
      </div>
      <div class="plot-card"><img src="./assets/categorical_boxplots.png" alt="Traffic & Weather Boxplots" /><div class="plot-caption">Delivery Time by Traffic and Weather Conditions</div></div>`;
  } else {
    tabContent = `
      <div class="grid-2-asym">
        <div class="plot-card"><img src="./assets/correlation_heatmap.png" alt="Correlation Heatmap" /><div class="plot-caption">Correlation Heatmap (Numerical Features & Target)</div></div>
        <div>
          <div class="plot-card"><img src="./assets/order_hour_vs_delivery_time.png" alt="Order Hour Trend" /><div class="plot-caption">Average Delivery Time by Order Hour</div></div>
          <div class="plot-card"><img src="./assets/active_orders_vs_delivery_time.png" alt="Active Orders Nearby" /><div class="plot-caption">Average Delivery Time by Active Orders Nearby</div></div>
        </div>
      </div>`;
  }

  return `
    <div class="page-view">
      <div class="hero-banner" style="padding:1.45rem 1.8rem;">
        <div class="hero-badge">Exploratory Data Analysis</div>
        <h1 class="hero-title" style="font-size:1.7rem;">Dataset Exploration & Visual Insights</h1>
        <p class="hero-subtitle">Data quality diagnostics, statistical summaries, and publication-quality charts generated directly from <code>06_food_delivery_time.csv</code>.</p>
      </div>

      <div class="grid-4">
        <div class="kpi-card"><div class="kpi-label">Rows × Columns</div><div class="kpi-value">${es.n_rows.toLocaleString()} × ${es.n_columns}</div><div class="kpi-sub">Full raw dataset</div></div>
        <div class="kpi-card"><div class="kpi-label">Missing Values</div><div class="kpi-value">${es.total_missing_values}</div><div class="kpi-sub">Across all 8 columns</div></div>
        <div class="kpi-card"><div class="kpi-label">Duplicate Rows</div><div class="kpi-value">${es.duplicate_rows}</div><div class="kpi-sub">Exact record duplicates</div></div>
        <div class="kpi-card"><div class="kpi-label">Unique Order IDs</div><div class="kpi-value">${es.unique_order_ids.toLocaleString()}</div><div class="kpi-sub">100% unique identifiers</div></div>
      </div>

      <div class="tabs-bar">
        <button class="tab-btn ${CURRENT_EDA_TAB === "overview" ? "active" : ""}" data-tab="overview" type="button">📋 Preview & Quality</button>
        <button class="tab-btn ${CURRENT_EDA_TAB === "dist" ? "active" : ""}" data-tab="dist" type="button">📊 Distributions</button>
        <button class="tab-btn ${CURRENT_EDA_TAB === "rel" ? "active" : ""}" data-tab="rel" type="button">📈 Relationships</button>
        <button class="tab-btn ${CURRENT_EDA_TAB === "corr" ? "active" : ""}" data-tab="corr" type="button">🔥 Correlation & Patterns</button>
      </div>

      ${tabContent}
    </div>`;
}

function updateEDAPreviewTable() {
  const container = document.getElementById("edaPreviewTable");
  if (!container) return;
  const tf = document.getElementById("edaTraffic").value;
  const wf = document.getElementById("edaWeather").value;
  const lim = Number(document.getElementById("edaLimit").value);

  const filtered = BUNDLE.preview_rows.filter(
    (r) => (tf === "all" || r.traffic === tf) && (wf === "all" || r.weather === wf)
  );
  const shown = filtered.slice(0, lim);
  const rowsHtml = shown
    .map(
      (r) =>
        `<tr><td>${r.order_id}</td><td>${r.preparation_time_min}</td><td>${r.distance_km}</td><td>${fmtCat(r.traffic)}</td><td>${fmtCat(r.weather)}</td><td>${r.active_orders_nearby}</td><td>${r.order_hour}</td><td><strong>${r.delivery_time_min}</strong></td></tr>`
    )
    .join("");

  container.innerHTML = `
    <p style="font-size:0.79rem; color:#94a3b8; margin-bottom:0.45rem;">Showing ${shown.length} of ${filtered.length} matching sample rows.</p>
    <div class="table-wrap">
      <table>
        <thead><tr><th>order_id</th><th>prep_min</th><th>distance_km</th><th>traffic</th><th>weather</th><th>active_orders</th><th>order_hour</th><th>delivery_time_min</th></tr></thead>
        <tbody>${rowsHtml || '<tr><td colspan="8" style="text-align:center; color:#94a3b8;">No matching rows in preview sample.</td></tr>'}</tbody>
      </table>
    </div>`;
}

function renderModels() {
  const m = BUNDLE.metadata;
  const bm = m.best_model_metrics;
  const bestName = m.best_model_name;
  const comp = BUNDLE.model_comparison;

  const cards = comp
    .map((r) => {
      const isBest = r.Model === bestName;
      return `
      <div class="kpi-card ${isBest ? "best" : ""}">
        <div class="kpi-label" style="color:${isBest ? "#10b981" : "#38bdf8"};">${isBest ? "🥇 #1 Best" : "Rank #" + r.Rank}</div>
        <div style="font-size:0.96rem; font-weight:700; color:#f8fafc; margin-bottom:0.45rem; min-height:2.4rem;">${r.Model}</div>
        <div style="font-size:0.84rem; color:#cbd5e1; line-height:1.6;">
          MAE: <strong>${Number(r.MAE).toFixed(3)} min</strong><br/>
          RMSE: <strong>${Number(r.RMSE).toFixed(3)} min</strong><br/>
          R²: <strong>${Number(r.R2).toFixed(4)}</strong>
        </div>
      </div>`;
    })
    .join("");

  const minMAE = Math.min(...comp.map((r) => Number(r.MAE)));
  const minRMSE = Math.min(...comp.map((r) => Number(r.RMSE)));
  const maxR2 = Math.max(...comp.map((r) => Number(r.R2)));
  const minCVRMSE = Math.min(...comp.map((r) => Number(r.CV_RMSE)));

  const tableRows = comp
    .map(
      (r) => `
      <tr>
        <td>${r.Rank}</td>
        <td><strong>${r.Model}</strong></td>
        <td class="${Number(r.MAE) === minMAE ? "best-cell" : ""}">${Number(r.MAE).toFixed(4)}</td>
        <td class="${Number(r.RMSE) === minRMSE ? "best-cell" : ""}">${Number(r.RMSE).toFixed(4)}</td>
        <td class="${Number(r.R2) === maxR2 ? "best-cell" : ""}">${Number(r.R2).toFixed(4)}</td>
        <td>${Number(r.Train_R2).toFixed(4)}</td>
        <td>${Number(r.CV_MAE).toFixed(4)}</td>
        <td class="${Number(r.CV_RMSE) === minCVRMSE ? "best-cell" : ""}">${Number(r.CV_RMSE).toFixed(4)}</td>
        <td>${Number(r.CV_R2).toFixed(4)}</td>
        <td>${Number(r.Fit_Time_Sec).toFixed(4)}</td>
      </tr>`
    )
    .join("");

  const coefRows = Object.entries(m.linear_coefficients || {})
    .filter(([k]) => k !== "intercept")
    .sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]))
    .map(([k, v]) => `<tr><td><code>${k.replace("num__", "").replace("cat__", "")}</code></td><td>${v > 0 ? "+" : ""}${Number(v).toFixed(4)}</td></tr>`)
    .join("");

  return `
    <div class="page-view">
      <div class="hero-banner" style="padding:1.45rem 1.8rem;">
        <div class="hero-badge">Model Evaluation & Selection</div>
        <h1 class="hero-title" style="font-size:1.7rem;">Regression Model Comparison</h1>
        <p class="hero-subtitle">Actual evaluation metrics computed on the held-out 20% test split (1,000 unseen orders) plus 5-fold cross-validation on the training split.</p>
      </div>

      <div class="best-banner">
        <div style="font-size:0.78rem; font-weight:700; color:#10b981; letter-spacing:0.08em; text-transform:uppercase;">🏆 Best-Performing Model (Lowest Test RMSE)</div>
        <div style="font-size:1.45rem; font-weight:800; color:#f8fafc; margin:0.2rem 0;">${bestName}</div>
        <div style="color:#cbd5e1; font-size:0.9rem;">
          Test MAE: <strong>${bm.MAE.toFixed(4)} min</strong> &nbsp;|&nbsp;
          Test RMSE: <strong>${bm.RMSE.toFixed(4)} min</strong> &nbsp;|&nbsp;
          Test R²: <strong>${bm.R2.toFixed(4)}</strong> &nbsp;|&nbsp;
          5-Fold CV RMSE: <strong>${bm.CV_RMSE.toFixed(4)} min</strong>
        </div>
      </div>

      <div class="grid-4">${cards}</div>

      <div class="section-card">
        <div class="section-title">Detailed Model Evaluation Table</div>
        <div class="table-wrap">
          <table>
            <thead><tr><th>Rank</th><th>Model</th><th>MAE</th><th>RMSE</th><th>Test R²</th><th>Train R²</th><th>CV MAE</th><th>CV RMSE</th><th>CV R²</th><th>Fit (s)</th></tr></thead>
            <tbody>${tableRows}</tbody>
          </table>
        </div>
      </div>

      <div class="plot-card"><img src="./assets/model_comparison_metrics.png" alt="Model Comparison Charts" /><div class="plot-caption">Comparison of MAE, RMSE, and R² Across All Four Trained Regressors</div></div>

      <div class="grid-2">
        <div class="plot-card"><img src="./assets/actual_vs_predicted.png" alt="Actual vs Predicted" /><div class="plot-caption">Actual vs. Predicted Delivery Time — ${bestName}</div></div>
        <div class="plot-card"><img src="./assets/residuals_distribution.png" alt="Residuals Distribution" /><div class="plot-caption">Residual Error Diagnostics on Held-Out Test Set</div></div>
      </div>

      <div class="grid-2-asym">
        <div class="plot-card"><img src="./assets/feature_importance.png" alt="Feature Importance" /><div class="plot-caption">Permutation Feature Importance — ${bestName}</div></div>
        <div class="section-card">
          <div class="section-title">Standardized Linear Coefficients</div>
          <p style="font-size:0.82rem; color:#94a3b8; margin-bottom:0.55rem;">Intercept (baseline average): <strong>${Number(m.linear_coefficients.intercept).toFixed(2)} min</strong></p>
          <div class="table-wrap">
            <table>
              <thead><tr><th>Feature</th><th>Coefficient</th></tr></thead>
              <tbody>${coefRows}</tbody>
            </table>
          </div>
        </div>
      </div>
    </div>`;
}

function renderPredictionResultHTML() {
  if (!LAST_PREDICTION) {
    return `
      <div class="section-card" style="text-align:center; padding:3rem 1.8rem;">
        <div style="font-size:2.4rem; margin-bottom:0.5rem;">🛵</div>
        <div class="section-title">Ready to Estimate</div>
        <p style="color:#94a3b8; font-size:0.92rem; max-width:380px; margin:0 auto;">
          Adjust the order parameters on the left and click
          <strong>"Predict Delivery Time"</strong> to run live inference with
          <strong>${BUNDLE.metadata.best_model_name}</strong>.
        </p>
      </div>`;
  }

  const lp = LAST_PREDICTION;
  const bm = BUNDLE.metadata.best_model_metrics;
  const ts = BUNDLE.eda_summary.target_stats;
  const obsMin = BUNDLE.eda_summary.feature_ranges.order_hour.min;
  const obsMax = BUNDLE.eda_summary.feature_ranges.order_hour.max;
  const low = Math.max(1.0, lp.minutes - bm.RMSE);
  const high = lp.minutes + bm.RMSE;

  let badge = '<span class="pill">Typical Delivery (Middle 50%)</span>';
  if (lp.minutes <= ts.q25) badge = '<span class="pill pill-emerald">Fast Delivery (Bottom 25%)</span>';
  else if (lp.minutes > ts.q75) badge = '<span class="pill pill-rose">Extended Delivery (Top 25%)</span>';

  const benchItems = [
    ["Fastest<br>(Min)", ts.min, "#334155"],
    ["Dataset<br>Median", ts.median, "#475569"],
    ["Your<br>Order", lp.minutes, "#38bdf8"],
    ["Dataset<br>Mean", ts.mean, "#6366f1"],
    ["75th<br>Pct", ts.q75, "#475569"],
  ];
  const maxVal = Math.max(...benchItems.map((x) => x[1]), 1);
  const benchBars = benchItems
    .map(
      ([lbl, val, color]) => `
      <div class="bench-col">
        <div class="bench-val">${val.toFixed(1)}</div>
        <div class="bench-bar" style="height:${Math.round((val / maxVal) * 82)}%; background:${color};"></div>
        <div class="bench-lbl">${lbl}</div>
      </div>`
    )
    .join("");

  const inputsHtml = Object.entries(lp.inputs)
    .map(([k, v]) => `<div class="input-summary-item"><small>${k}</small><strong>${v}</strong></div>`)
    .join("");

  return `
    <div class="prediction-hero">
      <div class="pred-label">Estimated Delivery Time</div>
      <div class="pred-number">${lp.minutes.toFixed(1)} <span class="pred-unit">min</span></div>
      <div class="pred-range">
        Expected range (± test RMSE): <strong>${low.toFixed(1)} – ${high.toFixed(1)} min</strong>
        &nbsp;·&nbsp; Avg error (MAE): ±${bm.MAE.toFixed(1)} min
      </div>
      <div style="margin-top:0.75rem;">${badge}</div>
    </div>

    ${
      lp.outOfRange
        ? `<div class="note-box" style="margin-bottom:0.9rem;">
            <strong>Extrapolation Notice:</strong> Order hour <strong>${lp.inputs["Order Hour"]}</strong> is outside the training dataset's observed range (${String(obsMin).padStart(2, "0")}:00–${String(obsMax).padStart(2, "0")}:00).
          </div>`
        : ""
    }

    <div class="section-card">
      <div class="section-title">🧾 Prediction Summary & Model Used</div>
      <p style="font-size:0.84rem; color:#94a3b8;">
        Model: <strong style="color:#10b981;">${BUNDLE.metadata.best_model_name}</strong>
        (exact weights exported from <code>models/best_model.pkl</code>; verified max diff <code>${BUNDLE.verification_max_diff.toExponential(1)}</code>)
      </p>
      <div class="input-summary-grid">${inputsHtml}</div>
    </div>

    <div class="section-card">
      <div class="section-title">Your Prediction vs. Dataset Benchmarks (minutes)</div>
      <div class="bench-chart">${benchBars}</div>
    </div>`;
}

function renderPredict() {
  const nr = BUNDLE.metadata.numeric_ranges;
  const trafficOpts = BUNDLE.metadata.category_values.traffic
    .map((t) => `<option value="${t}" ${t === "medium" ? "selected" : ""}>${fmtCat(t)}</option>`)
    .join("");
  const weatherOpts = BUNDLE.metadata.category_values.weather
    .map((w) => `<option value="${w}" ${w === "clear" ? "selected" : ""}>${fmtCat(w)}</option>`)
    .join("");

  const historyHtml =
    PREDICTION_HISTORY.length > 0
      ? `
      <div class="section-card">
        <div class="section-title">Recent Predictions (This Session)</div>
        <div class="table-wrap">
          <table>
            <thead><tr><th>Time</th><th>Prep (min)</th><th>Dist (km)</th><th>Traffic</th><th>Weather</th><th>Active</th><th>Hour</th><th>Predicted (min)</th></tr></thead>
            <tbody>
              ${PREDICTION_HISTORY.map(
                (h) =>
                  `<tr><td>${h.time}</td><td>${h.prep}</td><td>${h.dist}</td><td>${h.traffic}</td><td>${h.weather}</td><td>${h.active}</td><td>${h.hour}</td><td><strong>${h.pred}</strong></td></tr>`
              ).join("")}
            </tbody>
          </table>
        </div>
      </div>`
      : "";

  return `
    <div class="page-view">
      <div class="hero-banner" style="padding:1.45rem 1.8rem;">
        <div class="hero-badge">Live ML Inference</div>
        <h1 class="hero-title" style="font-size:1.7rem;">Delivery Time Prediction</h1>
        <p class="hero-subtitle">Enter order details below to generate a real-time delivery estimate using the exact trained <strong>${BUNDLE.metadata.best_model_name}</strong> preprocessing + regression pipeline.</p>
      </div>

      <div class="grid-2">
        <div class="section-card">
          <div class="section-title">Order Parameters</div>
          <form id="predictionForm">
            <div class="form-group">
              <label class="form-label" for="prepInput">Preparation Time (minutes)</label>
              <input id="prepInput" type="number" min="1" max="120" step="0.5" value="${nr.preparation_time_min.median.toFixed(1)}" required />
              <div class="form-hint">Observed dataset range: ${nr.preparation_time_min.min}–${nr.preparation_time_min.max} min</div>
            </div>

            <div class="form-group">
              <label class="form-label" for="distInput">Delivery Distance (kilometres)</label>
              <input id="distInput" type="number" min="0.1" max="35" step="0.5" value="${nr.distance_km.median.toFixed(2)}" required />
              <div class="form-hint">Observed dataset range: ${nr.distance_km.min}–${nr.distance_km.max} km</div>
            </div>

            <div class="grid-2" style="margin-bottom:0.2rem;">
              <div class="form-group">
                <label class="form-label" for="trafficInput">Traffic Condition</label>
                <select id="trafficInput">${trafficOpts}</select>
              </div>
              <div class="form-group">
                <label class="form-label" for="weatherInput">Weather Condition</label>
                <select id="weatherInput">${weatherOpts}</select>
              </div>
            </div>

            <div class="grid-2" style="margin-bottom:0.2rem;">
              <div class="form-group">
                <label class="form-label" for="activeInput">Nearby Active Orders <span id="activeVal">${Math.round(nr.active_orders_nearby.median)}</span></label>
                <input id="activeInput" type="range" min="1" max="20" step="1" value="${Math.round(nr.active_orders_nearby.median)}" />
                <div class="form-hint">Observed dataset range: ${nr.active_orders_nearby.min}–${nr.active_orders_nearby.max}</div>
              </div>
              <div class="form-group">
                <label class="form-label" for="hourInput">Order Hour (0–23) <span id="hourVal">19:00</span></label>
                <input id="hourInput" type="range" min="0" max="23" step="1" value="19" />
                <div class="form-hint">Dataset orders span ${nr.order_hour.min}:00 to ${nr.order_hour.max}:00.</div>
              </div>
            </div>

            <button class="btn-primary" type="submit">Predict Delivery Time</button>
          </form>
        </div>

        <div id="predictionOutput">${renderPredictionResultHTML()}</div>
      </div>

      ${historyHtml}
    </div>`;
}

function renderInfo() {
  const m = BUNDLE.metadata;
  const bm = m.best_model_metrics;
  const runnerUp = BUNDLE.model_comparison[1];
  const rmseGap = Number(runnerUp.RMSE) - bm.RMSE;
  const r2Gap = bm.R2 - Number(runnerUp.R2);

  const algos = [
    ["Linear Regression", "Fits a straight-line (weighted additive) relationship between standardized features and delivery time using Ordinary Least Squares.", "Fast, interpretable, low variance; excels when relationships are largely linear/additive.", "Cannot capture strong nonlinear interactions without manual feature engineering."],
    ["K-Nearest Neighbors Regressor", "Stores training orders and predicts a new order as the distance-weighted average of its 11 closest historical neighbors.", "Simple, non-parametric, adapts naturally to local patterns.", "Sensitive to feature scaling (handled by StandardScaler) and suffers from sparsity in higher dimensions."],
    ["Decision Tree Regressor", "Recursively splits orders with if/else threshold rules to minimize variance inside each leaf (max depth 10).", "Captures nonlinear rules and interactions without requiring feature scaling.", "Single trees can overfit noise and produce step-function predictions."],
    ["Random Forest Regressor", "Trains 200 diverse decision trees on bootstrapped samples and random feature subsets, averaging their outputs.", "Reduces single-tree variance and models complex nonlinearities robustly.", "Slower to train, less interpretable, and trails Linear Regression on genuinely linear data."],
  ];

  const algoCards = algos
    .map(
      ([name, how, pro, con]) => `
      <div class="section-card">
        <div class="section-title">${name}${name === m.best_model_name ? ' &nbsp;<span class="pill pill-emerald">BEST MODEL</span>' : ""}</div>
        <p style="color:#cbd5e1; font-size:0.89rem; margin-bottom:0.55rem;">${how}</p>
        <p style="color:#6ee7b7; font-size:0.83rem; margin-bottom:0.25rem;"><strong>Strength:</strong> ${pro}</p>
        <p style="color:#fda4af; font-size:0.83rem;"><strong>Limitation:</strong> ${con}</p>
      </div>`
    )
    .join("");

  return `
    <div class="page-view">
      <div class="hero-banner" style="padding:1.45rem 1.8rem;">
        <div class="hero-badge">Technical Reference</div>
        <h1 class="hero-title" style="font-size:1.7rem;">Model Information & Evaluation Guide</h1>
        <p class="hero-subtitle">Clear explanations of regression, all four algorithms, evaluation metrics, leakage prevention, and why the winning model performed best.</p>
      </div>

      <div class="grid-2">
        <div class="section-card">
          <div class="section-title">📐 Why Regression Is Used</div>
          <p style="color:#cbd5e1; font-size:0.92rem;">
            The target variable <code>delivery_time_min</code> is a <strong>continuous numerical value</strong>
            (e.g. 31.6, 52.5, or 79.9 minutes) rather than a discrete category. Supervised regression
            learns a mapping from order features to a continuous estimate, measuring error directly in minutes.
          </p>
        </div>
        <div class="section-card">
          <div class="section-title">🛡️ How Data Leakage Is Prevented</div>
          <p style="color:#cbd5e1; font-size:0.92rem;">
            The dataset is split <strong>80% / 20% before any preprocessing</strong>. Every model wraps a
            fresh <code>ColumnTransformer</code> (median imputation + <code>StandardScaler</code>;
            most-frequent imputation + <code>OneHotEncoder</code>) inside a scikit-learn <code>Pipeline</code>.
            Transformers are fitted <em>only</em> on training folds, and <code>order_id</code> is excluded.
          </p>
        </div>
      </div>

      <h3 class="section-heading">🤖 Algorithms Compared</h3>
      <div class="grid-2">${algoCards}</div>

      <h3 class="section-heading">📏 Evaluation Metrics Explained</h3>
      <div class="grid-3">
        <div class="section-card">
          <div class="section-title">MAE — Mean Absolute Error</div>
          <div class="formula-box">MAE = (1 / n) · Σ |yᵢ − ŷᵢ|</div>
          <p style="color:#cbd5e1; font-size:0.87rem;">Average error magnitude in minutes. Our best model is off by <strong>${bm.MAE.toFixed(2)} minutes</strong> on average. Lower is better.</p>
        </div>
        <div class="section-card">
          <div class="section-title">RMSE — Root Mean Squared Error</div>
          <div class="formula-box">RMSE = √( (1 / n) · Σ (yᵢ − ŷᵢ)² )</div>
          <p style="color:#cbd5e1; font-size:0.87rem;">Penalizes large mistakes more heavily than MAE. Our best model achieves <strong>${bm.RMSE.toFixed(2)} minutes</strong>. Primary ranking metric.</p>
        </div>
        <div class="section-card">
          <div class="section-title">R² — Coefficient of Determination</div>
          <div class="formula-box">R² = 1 − Σ(yᵢ − ŷᵢ)² / Σ(yᵢ − ȳ)²</div>
          <p style="color:#cbd5e1; font-size:0.87rem;">Share of variance explained. Our best model explains <strong>${(bm.R2 * 100).toFixed(2)}%</strong> of variance on unseen test orders. Higher is better.</p>
        </div>
      </div>

      <h3 class="section-heading">🏆 Why the Winning Model Performed Best</h3>
      <div class="best-banner">
        <p style="color:#e2e8f0; font-size:0.94rem; line-height:1.68;">
          <strong>${m.best_model_name}</strong> achieved the lowest test RMSE (<strong>${bm.RMSE.toFixed(4)} min</strong>),
          lowest test MAE (<strong>${bm.MAE.toFixed(4)} min</strong>), and highest test R² (<strong>${bm.R2.toFixed(4)}</strong>) —
          outperforming the runner-up, <strong>${runnerUp.Model}</strong>, by <strong>${rmseGap.toFixed(4)} min</strong> in RMSE
          and <strong>+${r2Gap.toFixed(4)}</strong> in R². Its 5-fold CV RMSE (<strong>${bm.CV_RMSE.toFixed(4)} min</strong>)
          closely matches test RMSE, and Train R² (<strong>${bm.Train_R2.toFixed(4)}</strong>) closely matches Test R²
          (<strong>${bm.R2.toFixed(4)}</strong>), confirming strong generalization without overfitting.
        </p>
      </div>

      <div class="note-box">
        <strong>Important Academic Transparency Note:</strong> All metrics, charts, and predictions come
        from actual training on the supplied synthetic dataset (<code>06_food_delivery_time.csv</code>).
        The static web deployment runs the exact exported <code>Linear Regression</code> pipeline weights
        from <code>models/best_model.pkl</code> (verified max difference vs scikit-learn: <code>${BUNDLE.verification_max_diff.toExponential(1)} min</code>).
      </div>

      ${renderCreatorsSection("Project Team")}
    </div>`;
}

function attachPageListeners() {
  if (CURRENT_PAGE === "eda") {
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        CURRENT_EDA_TAB = btn.dataset.tab;
        renderCurrentPage();
      });
    });
    if (CURRENT_EDA_TAB === "overview") {
      updateEDAPreviewTable();
      ["edaTraffic", "edaWeather", "edaLimit"].forEach((id) => {
        const el = document.getElementById(id);
        if (el) el.addEventListener("change", updateEDAPreviewTable);
      });
    }
  }

  if (CURRENT_PAGE === "predict") {
    const activeInput = document.getElementById("activeInput");
    const activeVal = document.getElementById("activeVal");
    const hourInput = document.getElementById("hourInput");
    const hourVal = document.getElementById("hourVal");
    const form = document.getElementById("predictionForm");

    activeInput.addEventListener("input", () => { activeVal.textContent = activeInput.value; });
    hourInput.addEventListener("input", () => { hourVal.textContent = `${String(hourInput.value).padStart(2, "0")}:00`; });

    form.addEventListener("submit", (e) => {
      e.preventDefault();
      const prep = parseFloat(document.getElementById("prepInput").value);
      const dist = parseFloat(document.getElementById("distInput").value);
      const traffic = document.getElementById("trafficInput").value;
      const weather = document.getElementById("weatherInput").value;
      const active = parseInt(activeInput.value, 10);
      const hour = parseInt(hourInput.value, 10);

      const raw = predictDeliveryMinutes({
        preparation_time_min: prep,
        distance_km: dist,
        active_orders_nearby: active,
        order_hour: hour,
        traffic,
        weather,
      });
      const minutes = Math.max(1.0, raw);
      const obsMin = BUNDLE.eda_summary.feature_ranges.order_hour.min;
      const obsMax = BUNDLE.eda_summary.feature_ranges.order_hour.max;
      const now = new Date().toLocaleTimeString([], { hour12: false });

      LAST_PREDICTION = {
        minutes,
        outOfRange: hour < obsMin || hour > obsMax,
        inputs: {
          "Preparation Time": `${prep.toFixed(1)} min`,
          Distance: `${dist.toFixed(2)} km`,
          Traffic: fmtCat(traffic),
          Weather: fmtCat(weather),
          "Active Orders Nearby": active,
          "Order Hour": `${String(hour).padStart(2, "0")}:00`,
        },
      };

      PREDICTION_HISTORY.unshift({
        time: now,
        prep: prep.toFixed(1),
        dist: dist.toFixed(2),
        traffic: fmtCat(traffic),
        weather: fmtCat(weather),
        active,
        hour,
        pred: minutes.toFixed(1),
      });
      PREDICTION_HISTORY = PREDICTION_HISTORY.slice(0, 10);

      renderCurrentPage();
    });
  }
}

function renderCurrentPage() {
  const root = document.getElementById("appRoot");
  if (CURRENT_PAGE === "home") root.innerHTML = renderHome();
  else if (CURRENT_PAGE === "eda") root.innerHTML = renderEDA();
  else if (CURRENT_PAGE === "models") root.innerHTML = renderModels();
  else if (CURRENT_PAGE === "predict") root.innerHTML = renderPredict();
  else if (CURRENT_PAGE === "info") root.innerHTML = renderInfo();

  document.querySelectorAll(".nav-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.page === CURRENT_PAGE);
  });

  attachPageListeners();
  window.scrollTo({ top: 0, behavior: "smooth" });
}

function updateSidebarBox() {
  const m = BUNDLE.metadata;
  const bm = m.best_model_metrics;
  document.getElementById("sidebarModelBox").innerHTML = `
    <div class="sidebar-model-label">Active Model</div>
    <div class="sidebar-model-name">${m.best_model_name}</div>
    <div class="sidebar-model-row">Test R²: <strong>${bm.R2.toFixed(4)}</strong></div>
    <div class="sidebar-model-row">Test RMSE: <strong>${bm.RMSE.toFixed(2)} min</strong></div>
    <div class="sidebar-model-row">Test MAE: <strong>${bm.MAE.toFixed(2)} min</strong></div>`;
  document.getElementById("sidebarCaption").textContent =
    `Dataset: ${m.dataset_info.n_rows.toLocaleString()} orders · 5-fold CV`;
}

async function init() {
  try {
    const res = await fetch("./model_bundle.json");
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    BUNDLE = await res.json();
    updateSidebarBox();

    document.querySelectorAll(".nav-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        CURRENT_PAGE = btn.dataset.page;
        document.getElementById("sidebar").classList.remove("open");
        renderCurrentPage();
      });
    });

    document.getElementById("menuToggle").addEventListener("click", () => {
      document.getElementById("sidebar").classList.toggle("open");
    });

    renderCurrentPage();
  } catch (err) {
    document.getElementById("appRoot").innerHTML = `
      <div class="note-box">
        <strong>Failed to load model bundle:</strong> ${err.message}. Run <code>python build_netlify.py</code> to regenerate <code>dist/model_bundle.json</code>.
      </div>`;
  }
}

init();
