"""
Foodzilla — Smart Food Delivery Time Prediction Streamlit Web Application.

A multi-page dark-navy analytics and ML prediction dashboard built with
Streamlit, powered strictly by the trained scikit-learn Pipeline saved in
`models/best_model.pkl` and the real evaluation artifacts in `reports/` and
`models/model_metadata.json`.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

# ---------------------------------------------------------------------------
# Project Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "dataset" / "06_food_delivery_time.csv"
FALLBACK_DATA_PATH = PROJECT_ROOT / "06_food_delivery_time.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "best_model.pkl"
METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"
COMPARISON_PATH = PROJECT_ROOT / "reports" / "model_comparison.csv"
TEST_PREDICTIONS_PATH = PROJECT_ROOT / "reports" / "test_predictions.csv"

# ---------------------------------------------------------------------------
# Theme Palette (Dark Navy & Electric Blue)
# ---------------------------------------------------------------------------
BG_DARK = "#060B18"
BG_CARD = "#0F1A36"
BG_SIDEBAR = "#0B132B"
BORDER_COLOR = "#1E2D52"
TEXT_PRIMARY = "#E2E8F0"
TEXT_MUTED = "#94A3B8"
ACCENT_CYAN = "#38BDF8"
ACCENT_BLUE = "#3B82F6"
ACCENT_INDIGO = "#6366F1"
ACCENT_EMERALD = "#10B981"
ACCENT_AMBER = "#F59E0B"
ACCENT_ROSE = "#F43F5E"

TARGET_COL = "delivery_time_min"

# ---------------------------------------------------------------------------
# Page Config & Custom CSS
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Foodzilla — Smart Food Delivery Time Predictor",
    page_icon="🛵",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_custom_css() -> None:
    """Apply premium dark-navy theme, typography, card styles, and subtle animations."""
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"] {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        }}

        .stApp {{
            background: radial-gradient(circle at 12% 10%, #10204A 0%, {BG_DARK} 42%, #050914 100%);
            color: {TEXT_PRIMARY};
        }}

        section[data-testid="stSidebar"] {{
            background: linear-gradient(180deg, #0B132B 0%, #070E21 100%);
            border-right: 1px solid {BORDER_COLOR};
        }}

        /* Hide default Streamlit footer & trim top spacing */
        footer {{ visibility: hidden; }}
        .block-container {{
            padding-top: 1.6rem;
            padding-bottom: 2.5rem;
            max-width: 1280px;
        }}

        /* Subtle entrance animation */
        @keyframes fadeInUp {{
            from {{ opacity: 0; transform: translateY(10px); }}
            to   {{ opacity: 1; transform: translateY(0); }}
        }}

        .hero-banner {{
            background: linear-gradient(135deg, rgba(29,78,216,0.28) 0%, rgba(14,165,233,0.16) 50%, rgba(15,26,54,0.92) 100%);
            border: 1px solid rgba(56,189,248,0.32);
            border-radius: 18px;
            padding: 2rem 2.2rem;
            margin-bottom: 1.5rem;
            box-shadow: 0 18px 40px rgba(0, 0, 0, 0.35);
            animation: fadeInUp 0.45s ease-out;
        }}

        .hero-badge {{
            display: inline-block;
            background: rgba(56,189,248,0.15);
            border: 1px solid rgba(56,189,248,0.4);
            color: {ACCENT_CYAN};
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            padding: 0.28rem 0.78rem;
            border-radius: 999px;
            margin-bottom: 0.75rem;
        }}

        .hero-title {{
            font-size: 2.15rem;
            font-weight: 800;
            color: #F8FAFC;
            margin: 0 0 0.45rem 0;
            line-height: 1.2;
        }}

        .hero-subtitle {{
            font-size: 1.02rem;
            color: #CBD5E1;
            margin: 0;
            line-height: 1.55;
            max-width: 820px;
        }}

        .kpi-card {{
            background: linear-gradient(160deg, #132248 0%, #0D1732 100%);
            border: 1px solid {BORDER_COLOR};
            border-radius: 14px;
            padding: 1.2rem 1.3rem;
            transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
            animation: fadeInUp 0.45s ease-out;
            height: 100%;
        }}

        .kpi-card:hover {{
            transform: translateY(-3px);
            border-color: rgba(56,189,248,0.55);
            box-shadow: 0 12px 26px rgba(14,165,233,0.14);
        }}

        .kpi-label {{
            font-size: 0.76rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: {TEXT_MUTED};
            margin-bottom: 0.35rem;
        }}

        .kpi-value {{
            font-size: 1.75rem;
            font-weight: 800;
            color: #F8FAFC;
            line-height: 1.15;
            margin-bottom: 0.22rem;
        }}

        .kpi-sub {{
            font-size: 0.8rem;
            color: {ACCENT_CYAN};
            font-weight: 500;
        }}

        .section-card {{
            background: rgba(15, 26, 54, 0.86);
            border: 1px solid {BORDER_COLOR};
            border-radius: 14px;
            padding: 1.35rem 1.5rem;
            margin-bottom: 1.1rem;
            animation: fadeInUp 0.45s ease-out;
        }}

        .section-title {{
            font-size: 1.12rem;
            font-weight: 700;
            color: #F1F5F9;
            margin: 0 0 0.55rem 0;
        }}

        .workflow-step {{
            background: linear-gradient(180deg, #132248 0%, #0D1732 100%);
            border: 1px solid {BORDER_COLOR};
            border-top: 3px solid {ACCENT_CYAN};
            border-radius: 12px;
            padding: 1rem 0.95rem;
            text-align: center;
            height: 100%;
            transition: transform 0.2s ease;
        }}

        .workflow-step:hover {{
            transform: translateY(-2px);
        }}

        .step-num {{
            font-size: 0.72rem;
            font-weight: 700;
            color: {ACCENT_CYAN};
            letter-spacing: 0.08em;
            text-transform: uppercase;
            margin-bottom: 0.25rem;
        }}

        .step-name {{
            font-size: 0.94rem;
            font-weight: 700;
            color: #F8FAFC;
            margin-bottom: 0.28rem;
        }}

        .step-desc {{
            font-size: 0.78rem;
            color: {TEXT_MUTED};
            line-height: 1.4;
        }}

        .best-banner {{
            background: linear-gradient(135deg, rgba(16,185,129,0.18) 0%, rgba(14,165,233,0.16) 100%);
            border: 1px solid rgba(16,185,129,0.5);
            border-radius: 14px;
            padding: 1.15rem 1.4rem;
            margin-bottom: 1.25rem;
        }}

        .prediction-hero {{
            background: linear-gradient(135deg, rgba(14,165,233,0.22) 0%, rgba(99,102,241,0.2) 55%, rgba(15,26,54,0.96) 100%);
            border: 1px solid rgba(56,189,248,0.55);
            border-radius: 18px;
            padding: 1.8rem 2rem;
            text-align: center;
            box-shadow: 0 18px 36px rgba(14, 165, 233, 0.16);
            animation: fadeInUp 0.35s ease-out;
            margin-bottom: 1.1rem;
        }}

        .pred-label {{
            font-size: 0.82rem;
            font-weight: 700;
            letter-spacing: 0.1em;
            text-transform: uppercase;
            color: {ACCENT_CYAN};
            margin-bottom: 0.35rem;
        }}

        .pred-number {{
            font-size: 3.3rem;
            font-weight: 800;
            color: #FFFFFF;
            line-height: 1.05;
        }}

        .pred-unit {{
            font-size: 1.25rem;
            font-weight: 600;
            color: #BAE6FD;
        }}

        .pred-range {{
            font-size: 0.92rem;
            color: #CBD5E1;
            margin-top: 0.45rem;
        }}

        .note-box {{
            background: rgba(245,158,11,0.1);
            border-left: 3px solid {ACCENT_AMBER};
            border-radius: 8px;
            padding: 0.78rem 1rem;
            color: #FDE68A;
            font-size: 0.85rem;
            margin-top: 0.8rem;
        }}

        .pill {{
            display: inline-block;
            background: rgba(56,189,248,0.14);
            border: 1px solid rgba(56,189,248,0.35);
            color: #BAE6FD;
            padding: 0.24rem 0.72rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            margin: 0.18rem 0.22rem 0.18rem 0;
        }}

        .pill-emerald {{
            background: rgba(16,185,129,0.16);
            border-color: rgba(16,185,129,0.45);
            color: #6EE7B7;
        }}

        .pill-amber {{
            background: rgba(245,158,11,0.16);
            border-color: rgba(245,158,11,0.45);
            color: #FCD34D;
        }}

        .pill-rose {{
            background: rgba(244,63,94,0.16);
            border-color: rgba(244,63,94,0.45);
            color: #FDA4AF;
        }}

        /* Responsive Project Creators Grid & Cards */
        .creators-section {{
            margin-top: 1.5rem;
            margin-bottom: 0.6rem;
            animation: fadeInUp 0.45s ease-out;
        }}

        .creators-grid {{
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 1rem;
            margin-top: 0.75rem;
        }}

        @media (max-width: 960px) {{
            .creators-grid {{
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }}
        }}

        @media (max-width: 560px) {{
            .creators-grid {{
                grid-template-columns: 1fr;
            }}
        }}

        .creator-card {{
            background: linear-gradient(160deg, #132248 0%, #0D1732 100%);
            border: 1px solid {BORDER_COLOR};
            border-top: 3px solid {ACCENT_BLUE};
            border-radius: 14px;
            padding: 1.35rem 1.1rem;
            text-align: center;
            transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            min-height: 126px;
        }}

        .creator-card:hover {{
            transform: translateY(-3px);
            border-color: rgba(56,189,248,0.55);
            box-shadow: 0 12px 26px rgba(14,165,233,0.16);
        }}

        .creator-avatar {{
            width: 48px;
            height: 48px;
            border-radius: 50%;
            background: linear-gradient(135deg, rgba(56,189,248,0.22) 0%, rgba(59,130,246,0.28) 100%);
            border: 1px solid rgba(56,189,248,0.45);
            color: #E0F2FE;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 0.96rem;
            font-weight: 800;
            letter-spacing: 0.04em;
            margin-bottom: 0.72rem;
        }}

        .creator-name {{
            font-size: 0.98rem;
            font-weight: 700;
            color: #F8FAFC;
            letter-spacing: 0.04em;
            line-height: 1.35;
        }}

        /* Global Page Footer */
        .app-footer {{
            margin-top: 2.4rem;
            padding: 1.15rem 1.2rem;
            border-top: 1px solid {BORDER_COLOR};
            text-align: center;
            color: {TEXT_MUTED};
            font-size: 0.88rem;
            font-weight: 500;
            letter-spacing: 0.02em;
            background: linear-gradient(180deg, rgba(15,26,54,0.35) 0%, rgba(7,13,31,0.7) 100%);
            border-radius: 12px;
        }}

        .app-footer strong {{
            color: #E2E8F0;
            font-weight: 600;
        }}

        /* Style primary button */
        div.stButton > button[kind="primary"],
        div.stFormSubmitButton > button {{
            background: linear-gradient(90deg, #0284C7 0%, #2563EB 100%);
            border: 1px solid rgba(56,189,248,0.5);
            color: #FFFFFF;
            font-weight: 700;
            border-radius: 10px;
            padding: 0.65rem 1.4rem;
            width: 100%;
            transition: all 0.2s ease;
        }}
        div.stButton > button[kind="primary"]:hover,
        div.stFormSubmitButton > button:hover {{
            background: linear-gradient(90deg, #0EA5E9 0%, #3B82F6 100%);
            box-shadow: 0 8px 22px rgba(14,165,233,0.35);
            transform: translateY(-1px);
        }}

        /* Sidebar radio styling */
        div[data-testid="stSidebar"] .stRadio label {{
            padding: 0.42rem 0.6rem;
            border-radius: 8px;
            transition: background 0.15s ease;
        }}
        div[data-testid="stSidebar"] .stRadio label:hover {{
            background: rgba(56,189,248,0.1);
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def configure_dark_mpl() -> None:
    """Configure Matplotlib/Seaborn aesthetics to match the dark navy UI."""
    sns.set_theme(style="darkgrid", context="notebook")
    plt.rcParams.update({
        "figure.facecolor": BG_CARD,
        "axes.facecolor": "#0B132B",
        "axes.edgecolor": BORDER_COLOR,
        "axes.labelcolor": TEXT_PRIMARY,
        "axes.titlecolor": "#F8FAFC",
        "axes.titleweight": "bold",
        "xtick.color": TEXT_MUTED,
        "ytick.color": TEXT_MUTED,
        "text.color": TEXT_PRIMARY,
        "grid.color": "#1E2D52",
        "grid.alpha": 0.65,
        "legend.facecolor": "#0B132B",
        "legend.edgecolor": BORDER_COLOR,
        "legend.labelcolor": TEXT_PRIMARY,
    })


# ---------------------------------------------------------------------------
# Cached Data & Artifact Loaders
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_dataset() -> pd.DataFrame:
    """Load the original supplied dataset."""
    path = DATA_PATH if DATA_PATH.exists() else FALLBACK_DATA_PATH
    if not path.exists():
        raise FileNotFoundError(
            "Could not find '06_food_delivery_time.csv'. "
            "Place it in 'dataset/06_food_delivery_time.csv' and refresh."
        )
    return pd.read_csv(path)


@st.cache_resource(show_spinner=False)
def load_model_bundle() -> Tuple[Any, Dict[str, Any]]:
    """Load the saved Joblib Pipeline and its companion metadata JSON."""
    if not MODEL_PATH.exists() or not METADATA_PATH.exists():
        raise FileNotFoundError(
            "Trained model artifacts not found. Run `python train.py` first."
        )
    pipeline = joblib.load(MODEL_PATH)
    with METADATA_PATH.open("r", encoding="utf-8") as f:
        metadata = json.load(f)
    return pipeline, metadata


@st.cache_data(show_spinner=False)
def load_comparison() -> pd.DataFrame:
    """Load actual model evaluation scores produced by train.py."""
    if not COMPARISON_PATH.exists():
        raise FileNotFoundError(
            "Model comparison file not found. Run `python train.py` first."
        )
    return pd.read_csv(COMPARISON_PATH)


@st.cache_data(show_spinner=False)
def load_test_predictions() -> pd.DataFrame:
    """Load held-out test set actual vs predicted values."""
    if not TEST_PREDICTIONS_PATH.exists():
        raise FileNotFoundError(
            "Test predictions file not found. Run `python train.py` first."
        )
    return pd.read_csv(TEST_PREDICTIONS_PATH)


def render_kpi_card(label: str, value: str, subtitle: str = "") -> str:
    """Return HTML markup for a styled KPI card."""
    sub_html = f'<div class="kpi-sub">{subtitle}</div>' if subtitle else ""
    return (
        f'<div class="kpi-card">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'{sub_html}'
        f'</div>'
    )


PROJECT_CREATORS = [
    "VISHAL A",
    "RAM KUMAR V",
    "SARAN KUMAR R",
    "VIGNESHWARAN",
]

FOOTER_TEXT = "Developed by VISHAL A | RAM KUMAR V | SARAN KUMAR R | VIGNESHWARAN"


def _creator_initials(name: str) -> str:
    """Derive 1-2 character avatar initials directly from a creator's exact name."""
    parts = [p for p in name.strip().split() if p]
    if len(parts) == 1:
        return parts[0][0]
    return f"{parts[0][0]}{parts[-1][0]}"


def render_creators_section(heading: str) -> None:
    """Render all four project creators equally in a responsive card grid."""
    cards_html = "".join(
        f'<div class="creator-card">'
        f'<div class="creator-avatar">{_creator_initials(name)}</div>'
        f'<div class="creator-name">{name}</div>'
        f'</div>'
        for name in PROJECT_CREATORS
    )
    st.markdown(
        f'<div class="creators-section">'
        f'<h4 style="color:#F8FAFC; font-weight:700; margin-bottom:0.2rem;">👥 {heading}</h4>'
        f'<div class="creators-grid">{cards_html}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_footer() -> None:
    """Render the consistent attribution footer on every page."""
    st.markdown(
        f'<div class="app-footer">'
        f'Developed by <strong>VISHAL A</strong> | <strong>RAM KUMAR V</strong> | '
        f'<strong>SARAN KUMAR R</strong> | <strong>VIGNESHWARAN</strong>'
        f'</div>',
        unsafe_allow_html=True,
    )


def format_category_label(raw_value: str) -> str:
    """Display-friendly label for lowercase dataset categorical values."""
    return str(raw_value).replace("_", " ").strip().title()


# ---------------------------------------------------------------------------
# Page 1: Home Dashboard
# ---------------------------------------------------------------------------
def page_home(df: pd.DataFrame, metadata: Dict[str, Any], comparison_df: pd.DataFrame) -> None:
    best_name = metadata["best_model_name"]
    best_metrics = metadata["best_model_metrics"]
    ds_info = metadata["dataset_info"]

    st.markdown(
        """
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
        """,
        unsafe_allow_html=True,
    )

    # Top KPI Row
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            render_kpi_card(
                "Total Records",
                f"{ds_info['n_rows']:,}",
                f"{ds_info['n_train']:,} train · {ds_info['n_test']:,} test",
            ),
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            render_kpi_card(
                "Input Features",
                f"{len(metadata['feature_columns'])}",
                "4 numeric · 2 categorical (order_id excluded)",
            ),
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            render_kpi_card(
                "Best Model R²",
                f"{best_metrics['R2']:.4f}",
                best_name.replace(" Regressor", ""),
            ),
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            render_kpi_card(
                "Best Test RMSE",
                f"{best_metrics['RMSE']:.2f} min",
                f"MAE: {best_metrics['MAE']:.2f} min",
            ),
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 1.1rem;'></div>", unsafe_allow_html=True)

    # Objective + Dataset Overview
    left, right = st.columns([1.15, 1])
    with left:
        st.markdown(
            """
            <div class="section-card">
                <div class="section-title">🎯 Project Objective</div>
                <p style="color:#CBD5E1; line-height:1.65; margin-bottom:0.8rem;">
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
                    <span class="pill pill-emerald">Joblib Persistence</span>
                    <span class="pill">Interactive Inference</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            f"""
            <div class="section-card">
                <div class="section-title">📌 Dataset Quick Facts</div>
                <table style="width:100%; border-collapse:collapse; font-size:0.9rem; color:#CBD5E1;">
                    <tr style="border-bottom:1px solid {BORDER_COLOR};">
                        <td style="padding:0.45rem 0; color:{TEXT_MUTED};">Source File</td>
                        <td style="padding:0.45rem 0; text-align:right; font-weight:600;"><code>{ds_info['filename']}</code></td>
                    </tr>
                    <tr style="border-bottom:1px solid {BORDER_COLOR};">
                        <td style="padding:0.45rem 0; color:{TEXT_MUTED};">Missing Values / Duplicates</td>
                        <td style="padding:0.45rem 0; text-align:right; font-weight:600;">{ds_info['missing_values']} / {ds_info['exact_duplicates']}</td>
                    </tr>
                    <tr style="border-bottom:1px solid {BORDER_COLOR};">
                        <td style="padding:0.45rem 0; color:{TEXT_MUTED};">Traffic Categories</td>
                        <td style="padding:0.45rem 0; text-align:right; font-weight:600;">{', '.join(format_category_label(v) for v in metadata['category_values']['traffic'])}</td>
                    </tr>
                    <tr style="border-bottom:1px solid {BORDER_COLOR};">
                        <td style="padding:0.45rem 0; color:{TEXT_MUTED};">Weather Categories</td>
                        <td style="padding:0.45rem 0; text-align:right; font-weight:600;">{', '.join(format_category_label(v) for v in metadata['category_values']['weather'])}</td>
                    </tr>
                    <tr style="border-bottom:1px solid {BORDER_COLOR};">
                        <td style="padding:0.45rem 0; color:{TEXT_MUTED};">Order Hour Range</td>
                        <td style="padding:0.45rem 0; text-align:right; font-weight:600;">{int(df['order_hour'].min())} – {int(df['order_hour'].max())} hrs</td>
                    </tr>
                    <tr>
                        <td style="padding:0.45rem 0; color:{TEXT_MUTED};">Target Mean / Range</td>
                        <td style="padding:0.45rem 0; text-align:right; font-weight:600;">{df[TARGET_COL].mean():.2f} min ({df[TARGET_COL].min():.1f}–{df[TARGET_COL].max():.1f})</td>
                    </tr>
                </table>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with right:
        st.markdown(
            f"""
            <div class="section-card">
                <div class="section-title">🏆 Current Champion Model</div>
                <div style="font-size:1.35rem; font-weight:800; color:{ACCENT_EMERALD}; margin-bottom:0.3rem;">
                    {best_name}
                </div>
                <p style="color:{TEXT_MUTED}; font-size:0.86rem; margin-bottom:0.85rem;">
                    Selected strictly by lowest held-out Test RMSE ({best_metrics['RMSE']:.4f} min)
                    and highest Test R² ({best_metrics['R2']:.4f}) across all {len(comparison_df)} evaluated algorithms.
                </p>
                <div style="display:flex; gap:1rem; flex-wrap:wrap;">
                    <div><span style="color:{TEXT_MUTED}; font-size:0.76rem;">TEST MAE</span><br>
                         <strong style="font-size:1.15rem;">{best_metrics['MAE']:.3f} min</strong></div>
                    <div><span style="color:{TEXT_MUTED}; font-size:0.76rem;">TEST RMSE</span><br>
                         <strong style="font-size:1.15rem;">{best_metrics['RMSE']:.3f} min</strong></div>
                    <div><span style="color:{TEXT_MUTED}; font-size:0.76rem;">CV RMSE (5-FOLD)</span><br>
                         <strong style="font-size:1.15rem;">{best_metrics['CV_RMSE']:.3f} min</strong></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("##### Dataset Columns & Roles")
        schema_rows = [
            {"Column": "order_id", "Type": "Integer", "Role": "Excluded (ID)"},
            {"Column": "preparation_time_min", "Type": "Numeric", "Role": "Input Feature"},
            {"Column": "distance_km", "Type": "Numeric", "Role": "Input Feature"},
            {"Column": "traffic", "Type": "Categorical", "Role": "Input Feature"},
            {"Column": "weather", "Type": "Categorical", "Role": "Input Feature"},
            {"Column": "active_orders_nearby", "Type": "Integer", "Role": "Input Feature"},
            {"Column": "order_hour", "Type": "Integer", "Role": "Input Feature"},
            {"Column": "delivery_time_min", "Type": "Numeric", "Role": "Target Variable"},
        ]
        st.dataframe(pd.DataFrame(schema_rows), width="stretch", hide_index=True)

    # ML Workflow Row
    st.markdown("#### 🔄 Machine Learning Workflow")
    steps = [
        ("Step 01", "Data Loading", "Inspect schema, types, missing values & duplicates."),
        ("Step 02", "EDA", "Explore distributions, outliers & feature correlations."),
        ("Step 03", "Preprocessing", "Impute, scale numeric & one-hot encode inside Pipeline."),
        ("Step 04", "Model Training", "Fit 4 regressors with 80/20 split & 5-fold CV."),
        ("Step 05", "Evaluation", "Compare MAE, RMSE & R²; pick best on test RMSE."),
        ("Step 06", "Deployment", "Save best Pipeline via Joblib for live predictions."),
    ]
    cols = st.columns(len(steps))
    for col, (num, name, desc) in zip(cols, steps):
        with col:
            st.markdown(
                f"""
                <div class="workflow-step">
                    <div class="step-num">{num}</div>
                    <div class="step-name">{name}</div>
                    <div class="step-desc">{desc}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown(
        """
        <div class="note-box">
            <strong>Dataset Scope Note:</strong> This project uses the supplied synthetic dataset
            (<code>06_food_delivery_time.csv</code>) for academic and internship demonstration.
            Metrics reflect performance on this dataset and should not be interpreted as live
            real-world restaurant or courier delivery performance.
        </div>
        """,
        unsafe_allow_html=True,
    )

    render_creators_section("Meet the Project Creators")


# ---------------------------------------------------------------------------
# Page 2: Data Analysis
# ---------------------------------------------------------------------------
def page_data_analysis(df: pd.DataFrame) -> None:
    configure_dark_mpl()

    st.markdown(
        """
        <div class="hero-banner" style="padding:1.4rem 1.8rem;">
            <div class="hero-badge">Exploratory Data Analysis</div>
            <h1 class="hero-title" style="font-size:1.75rem;">Dataset Exploration & Visual Insights</h1>
            <p class="hero-subtitle">Inspect data quality, summary statistics, feature distributions, relationships, and correlations directly from the supplied CSV.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Data quality summary cards
    total_missing = int(df.isna().sum().sum())
    exact_dups = int(df.duplicated().sum())
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(render_kpi_card("Rows × Columns", f"{df.shape[0]:,} × {df.shape[1]}", "Full raw dataset"), unsafe_allow_html=True)
    with c2:
        st.markdown(render_kpi_card("Missing Values", f"{total_missing}", "Across all 8 columns"), unsafe_allow_html=True)
    with c3:
        st.markdown(render_kpi_card("Duplicate Rows", f"{exact_dups}", "Exact record duplicates"), unsafe_allow_html=True)
    with c4:
        st.markdown(render_kpi_card("Unique Order IDs", f"{df['order_id'].nunique():,}", "100% unique identifiers"), unsafe_allow_html=True)

    st.markdown("<div style='height:0.8rem;'></div>", unsafe_allow_html=True)

    tab_overview, tab_dist, tab_rel, tab_corr = st.tabs([
        "📋 Preview & Quality",
        "📊 Distributions",
        "📈 Relationships",
        "🔥 Correlation & Patterns",
    ])

    with tab_overview:
        st.markdown("##### Filter & Preview Dataset")
        f1, f2, f3 = st.columns([1, 1, 1])
        with f1:
            traffic_filter = st.multiselect(
                "Filter by Traffic",
                options=sorted(df["traffic"].unique().tolist()),
                default=sorted(df["traffic"].unique().tolist()),
                format_func=format_category_label,
            )
        with f2:
            weather_filter = st.multiselect(
                "Filter by Weather",
                options=sorted(df["weather"].unique().tolist()),
                default=sorted(df["weather"].unique().tolist()),
                format_func=format_category_label,
            )
        with f3:
            n_preview = st.slider("Rows to Preview", min_value=5, max_value=100, value=15, step=5)

        filtered = df[df["traffic"].isin(traffic_filter) & df["weather"].isin(weather_filter)]
        st.caption(f"Showing {min(n_preview, len(filtered)):,} of {len(filtered):,} matching records.")
        st.dataframe(filtered.head(n_preview), width="stretch", hide_index=True)

        col_miss, col_stat = st.columns([1, 1.8])
        with col_miss:
            st.markdown("##### Missing Value Analysis")
            miss_df = pd.DataFrame({
                "Column": df.columns,
                "Dtype": [str(dt) for dt in df.dtypes],
                "Missing": df.isna().sum().values,
                "Missing %": np.round(100 * df.isna().sum().values / len(df), 2),
                "Unique": [int(df[c].nunique()) for c in df.columns],
            })
            st.dataframe(miss_df, width="stretch", hide_index=True)
        with col_stat:
            st.markdown("##### Statistical Summary (Numerical Columns)")
            desc = df.drop(columns=["order_id"]).describe().T[["count", "mean", "std", "min", "25%", "50%", "75%", "max"]]
            st.dataframe(desc.round(2), width="stretch")

    with tab_dist:
        # Delivery Time Distribution
        st.markdown("##### Delivery Time Distribution")
        fig, ax = plt.subplots(figsize=(10, 4.2))
        sns.histplot(df[TARGET_COL], bins=36, kde=True, color=ACCENT_CYAN, edgecolor="#0B132B", ax=ax, alpha=0.75)
        ax.axvline(df[TARGET_COL].mean(), color=ACCENT_ROSE, linestyle="--", linewidth=2, label=f"Mean: {df[TARGET_COL].mean():.2f} min")
        ax.axvline(df[TARGET_COL].median(), color=ACCENT_AMBER, linestyle=":", linewidth=2, label=f"Median: {df[TARGET_COL].median():.2f} min")
        ax.set_xlabel("Delivery Time (minutes)")
        ax.set_ylabel("Number of Orders")
        ax.set_title("Distribution of Food Delivery Time")
        ax.legend()
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        col_t, col_w = st.columns(2)
        with col_t:
            st.markdown("##### Traffic Condition Distribution")
            t_order = [t for t in ["low", "medium", "high"] if t in df["traffic"].unique()]
            t_counts = df["traffic"].value_counts().reindex(t_order)
            fig, ax = plt.subplots(figsize=(6.2, 4.1))
            bars = ax.bar(
                [format_category_label(t) for t in t_counts.index],
                t_counts.values,
                color=[ACCENT_EMERALD, ACCENT_AMBER, ACCENT_ROSE][: len(t_counts)],
                edgecolor="#0B132B",
                width=0.56,
            )
            for bar, val in zip(bars, t_counts.values):
                ax.text(bar.get_x() + bar.get_width() / 2, val + 35, f"{val:,}\n({100*val/len(df):.1f}%)", ha="center", va="bottom", fontsize=9, fontweight="bold")
            ax.set_ylim(0, t_counts.max() * 1.24)
            ax.set_xlabel("Traffic Condition")
            ax.set_ylabel("Orders")
            ax.set_title("Orders by Traffic Level")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        with col_w:
            st.markdown("##### Weather Condition Distribution")
            w_counts = df["weather"].value_counts()
            fig, ax = plt.subplots(figsize=(6.2, 4.1))
            bars = ax.bar(
                [format_category_label(w) for w in w_counts.index],
                w_counts.values,
                color=[ACCENT_CYAN, ACCENT_BLUE, ACCENT_INDIGO][: len(w_counts)],
                edgecolor="#0B132B",
                width=0.56,
            )
            for bar, val in zip(bars, w_counts.values):
                ax.text(bar.get_x() + bar.get_width() / 2, val + 50, f"{val:,}\n({100*val/len(df):.1f}%)", ha="center", va="bottom", fontsize=9, fontweight="bold")
            ax.set_ylim(0, w_counts.max() * 1.24)
            ax.set_xlabel("Weather Condition")
            ax.set_ylabel("Orders")
            ax.set_title("Orders by Weather Condition")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

    with tab_rel:
        sample_df = df.sample(n=min(1500, len(df)), random_state=42)
        c_left, c_right = st.columns(2)

        with c_left:
            st.markdown("##### Distance vs. Delivery Time")
            fig, ax = plt.subplots(figsize=(6.8, 4.8))
            t_order = [t for t in ["low", "medium", "high"] if t in df["traffic"].unique()]
            sns.scatterplot(
                data=sample_df,
                x="distance_km",
                y=TARGET_COL,
                hue="traffic",
                hue_order=t_order,
                palette={"low": ACCENT_EMERALD, "medium": ACCENT_AMBER, "high": ACCENT_ROSE},
                alpha=0.62,
                s=28,
                ax=ax,
            )
            sns.regplot(data=df, x="distance_km", y=TARGET_COL, scatter=False, color="#FFFFFF", line_kws={"linewidth": 2}, ax=ax)
            ax.set_xlabel("Delivery Distance (km)")
            ax.set_ylabel("Delivery Time (minutes)")
            ax.set_title("Distance vs. Delivery Time (1,500-row sample)")
            ax.legend(title="Traffic")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        with c_right:
            st.markdown("##### Preparation Time vs. Delivery Time")
            fig, ax = plt.subplots(figsize=(6.8, 4.8))
            sns.scatterplot(
                data=sample_df,
                x="preparation_time_min",
                y=TARGET_COL,
                color=ACCENT_CYAN,
                alpha=0.52,
                s=26,
                ax=ax,
            )
            sns.regplot(data=df, x="preparation_time_min", y=TARGET_COL, scatter=False, color=ACCENT_ROSE, line_kws={"linewidth": 2}, ax=ax)
            ax.set_xlabel("Preparation Time (minutes)")
            ax.set_ylabel("Delivery Time (minutes)")
            ax.set_title("Preparation Time vs. Delivery Time")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        st.markdown("##### Delivery Time by Traffic & Weather")
        fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4))
        t_order = [t for t in ["low", "medium", "high"] if t in df["traffic"].unique()]
        sns.boxplot(
            data=df,
            x="traffic",
            y=TARGET_COL,
            hue="traffic",
            order=t_order,
            hue_order=t_order,
            palette=[ACCENT_EMERALD, ACCENT_AMBER, ACCENT_ROSE][: len(t_order)],
            legend=False,
            ax=axes[0],
        )
        axes[0].set_title("Delivery Time by Traffic")
        axes[0].set_xlabel("Traffic Condition")
        axes[0].set_ylabel("Delivery Time (minutes)")
        axes[0].set_xticks(range(len(t_order)))
        axes[0].set_xticklabels([format_category_label(t) for t in t_order])

        w_order = df["weather"].value_counts().index.tolist()
        sns.boxplot(
            data=df,
            x="weather",
            y=TARGET_COL,
            hue="weather",
            order=w_order,
            hue_order=w_order,
            palette=[ACCENT_CYAN, ACCENT_BLUE, ACCENT_INDIGO][: len(w_order)],
            legend=False,
            ax=axes[1],
        )
        axes[1].set_title("Delivery Time by Weather")
        axes[1].set_xlabel("Weather Condition")
        axes[1].set_ylabel("Delivery Time (minutes)")
        axes[1].set_xticks(range(len(w_order)))
        axes[1].set_xticklabels([format_category_label(w) for w in w_order])
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with tab_corr:
        c_hm, c_hr = st.columns([1.1, 1])
        with c_hm:
            st.markdown("##### Correlation Heatmap (Numerical Features)")
            corr_cols = ["preparation_time_min", "distance_km", "active_orders_nearby", "order_hour", TARGET_COL]
            corr = df[corr_cols].corr(numeric_only=True)
            fig, ax = plt.subplots(figsize=(6.8, 5.2))
            sns.heatmap(
                corr,
                annot=True,
                fmt=".3f",
                cmap="YlGnBu",
                vmin=-1,
                vmax=1,
                linewidths=0.8,
                linecolor=BG_CARD,
                square=True,
                ax=ax,
                cbar_kws={"shrink": 0.85},
            )
            ax.set_title("Feature Correlation Matrix")
            plt.xticks(rotation=25, ha="right")
            plt.yticks(rotation=0)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        with c_hr:
            st.markdown("##### Average Delivery Time by Order Hour")
            hourly = df.groupby("order_hour")[TARGET_COL].mean().reset_index()
            fig, ax = plt.subplots(figsize=(6.8, 2.55))
            ax.plot(hourly["order_hour"], hourly[TARGET_COL], marker="o", color=ACCENT_CYAN, linewidth=2.2, markersize=6)
            ax.fill_between(hourly["order_hour"], hourly[TARGET_COL] - 1.5, hourly[TARGET_COL] + 1.5, color=ACCENT_CYAN, alpha=0.14)
            ax.set_xticks(hourly["order_hour"])
            ax.set_xlabel("Order Hour")
            ax.set_ylabel("Avg Time (min)")
            ax.set_title("Hourly Average Delivery Time")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

            st.markdown("##### Average Delivery Time by Nearby Active Orders")
            active_grp = df.groupby("active_orders_nearby")[TARGET_COL].mean().reset_index()
            fig, ax = plt.subplots(figsize=(6.8, 2.55))
            sns.barplot(data=active_grp, x="active_orders_nearby", y=TARGET_COL, color=ACCENT_BLUE, edgecolor="#0B132B", ax=ax)
            ax.set_xlabel("Active Orders Nearby")
            ax.set_ylabel("Avg Time (min)")
            ax.set_title("Delivery Time vs. Nearby Order Load")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)


# ---------------------------------------------------------------------------
# Page 3: Model Training & Comparison
# ---------------------------------------------------------------------------
def page_model_comparison(
    comparison_df: pd.DataFrame,
    metadata: Dict[str, Any],
    test_pred_df: pd.DataFrame,
) -> None:
    configure_dark_mpl()
    best_name = metadata["best_model_name"]
    best_metrics = metadata["best_model_metrics"]

    st.markdown(
        """
        <div class="hero-banner" style="padding:1.4rem 1.8rem;">
            <div class="hero-badge">Model Evaluation & Selection</div>
            <h1 class="hero-title" style="font-size:1.75rem;">Regression Model Comparison</h1>
            <p class="hero-subtitle">Actual evaluation metrics computed on the held-out 20% test split (1,000 unseen orders) plus 5-fold cross-validation on the training split.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div class="best-banner">
            <div style="font-size:0.78rem; font-weight:700; color:{ACCENT_EMERALD}; letter-spacing:0.08em; text-transform:uppercase;">
                🏆 Best-Performing Model (Selected by Lowest Test RMSE)
            </div>
            <div style="font-size:1.45rem; font-weight:800; color:#F8FAFC; margin:0.2rem 0 0.25rem 0;">
                {best_name}
            </div>
            <div style="color:#CBD5E1; font-size:0.9rem;">
                Test MAE: <strong>{best_metrics['MAE']:.4f} min</strong> &nbsp;|&nbsp;
                Test RMSE: <strong>{best_metrics['RMSE']:.4f} min</strong> &nbsp;|&nbsp;
                Test R²: <strong>{best_metrics['R2']:.4f}</strong> &nbsp;|&nbsp;
                5-Fold CV RMSE: <strong>{best_metrics['CV_RMSE']:.4f} min</strong>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 4 model summary cards
    cols = st.columns(4)
    for col, (_, row) in zip(cols, comparison_df.iterrows()):
        is_best = row["Model"] == best_name
        badge = "🥇 #1 Best" if is_best else f"Rank #{int(row['Rank'])}"
        border = f"border-color: rgba(16,185,129,0.65);" if is_best else ""
        sub_color = ACCENT_EMERALD if is_best else ACCENT_CYAN
        with col:
            st.markdown(
                f"""
                <div class="kpi-card" style="{border}">
                    <div class="kpi-label" style="color:{sub_color};">{badge}</div>
                    <div style="font-size:0.98rem; font-weight:700; color:#F8FAFC; margin-bottom:0.45rem; min-height:2.4rem;">
                        {row['Model']}
                    </div>
                    <div style="font-size:0.84rem; color:#CBD5E1; line-height:1.6;">
                        MAE: <strong>{row['MAE']:.3f} min</strong><br>
                        RMSE: <strong>{row['RMSE']:.3f} min</strong><br>
                        R²: <strong>{row['R2']:.4f}</strong>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height:1.1rem;'></div>", unsafe_allow_html=True)

    # Comparison Table
    st.markdown("##### Detailed Model Evaluation Table")
    display_cols = ["Rank", "Model", "MAE", "RMSE", "R2", "Train_R2", "CV_MAE", "CV_RMSE", "CV_R2", "Fit_Time_Sec"]
    styled_df = comparison_df[display_cols].rename(columns={
        "R2": "Test R²",
        "Train_R2": "Train R²",
        "CV_MAE": "CV MAE",
        "CV_RMSE": "CV RMSE",
        "CV_R2": "CV R²",
        "Fit_Time_Sec": "Fit Time (s)",
    })
    st.dataframe(
        styled_df.style.format({
            "MAE": "{:.4f}",
            "RMSE": "{:.4f}",
            "Test R²": "{:.4f}",
            "Train R²": "{:.4f}",
            "CV MAE": "{:.4f}",
            "CV RMSE": "{:.4f}",
            "CV R²": "{:.4f}",
            "Fit Time (s)": "{:.4f}",
        }).highlight_min(subset=["MAE", "RMSE", "CV RMSE"], color="#064E3B")
          .highlight_max(subset=["Test R²", "CV R²"], color="#064E3B"),
        width="stretch",
        hide_index=True,
    )

    # Bar charts comparing MAE, RMSE, R^2
    st.markdown("##### Performance Metrics Comparison")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    short_names = [m.replace(" Regressor", "") for m in comparison_df["Model"]]
    colors = [ACCENT_EMERALD if m == best_name else "#475569" for m in comparison_df["Model"]]

    for ax, (col, title, fmt) in zip(axes, [
        ("MAE", "MAE (min) — Lower is Better", "{:.3f}"),
        ("RMSE", "RMSE (min) — Lower is Better", "{:.3f}"),
        ("R2", "R² Score — Higher is Better", "{:.4f}"),
    ]):
        vals = comparison_df[col].values
        bars = ax.bar(short_names, vals, color=colors, edgecolor="#0B132B", width=0.58)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, val, fmt.format(val), ha="center", va="bottom", fontsize=9, fontweight="bold", color="#F8FAFC")
        ax.set_title(title, fontsize=11)
        ax.tick_params(axis="x", rotation=18)
        ax.set_ylim(0, max(vals) * 1.24 if col != "R2" else min(1.09, max(vals) * 1.15))

    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    # Diagnostic Charts (Actual vs Predicted & Residuals)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"##### Actual vs. Predicted ({best_name})")
        y_true = test_pred_df["actual_delivery_time_min"].values
        y_pred = test_pred_df["best_model_prediction"].values
        fig, ax = plt.subplots(figsize=(6.8, 5.0))
        ax.scatter(y_true, y_pred, alpha=0.45, s=24, color=ACCENT_CYAN, edgecolor="none")
        lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
        ax.plot(lims, lims, linestyle="--", color=ACCENT_ROSE, linewidth=2, label="Ideal Fit (y = x)")
        ax.set_xlabel("Actual Delivery Time (minutes)")
        ax.set_ylabel("Predicted Delivery Time (minutes)")
        ax.set_title("Test Set Predictions vs. Actuals")
        ax.legend()
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with c2:
        st.markdown("##### Residual Error Distribution")
        residuals = test_pred_df["residual"].values
        fig, ax = plt.subplots(figsize=(6.8, 5.0))
        sns.histplot(residuals, bins=32, kde=True, color=ACCENT_INDIGO, edgecolor="#0B132B", alpha=0.75, ax=ax)
        ax.axvline(0, color=ACCENT_ROSE, linestyle="--", linewidth=2, label="Zero Error")
        ax.axvline(residuals.mean(), color=ACCENT_AMBER, linestyle=":", linewidth=2, label=f"Mean: {residuals.mean():.2f} min")
        ax.set_xlabel("Residual = Actual − Predicted (minutes)")
        ax.set_ylabel("Frequency")
        ax.set_title("Error Distribution on Held-Out Test Set")
        ax.legend()
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    # Feature importance + optional linear coefficients
    imp_df = pd.DataFrame(metadata["feature_importance"]).sort_values("importance", ascending=True)
    ci1, ci2 = st.columns([1.2, 1])
    with ci1:
        st.markdown("##### Permutation Feature Importance")
        fig, ax = plt.subplots(figsize=(7.2, 4.1))
        ax.barh(imp_df["feature"], imp_df["importance"], color=ACCENT_BLUE, edgecolor="#0B132B")
        ax.set_xlabel("Mean R² Drop When Feature is Shuffled")
        ax.set_title(f"What Drives Predictions ({best_name})")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with ci2:
        if metadata.get("linear_coefficients"):
            st.markdown("##### Standardized Model Coefficients")
            coefs = metadata["linear_coefficients"]
            st.caption(f"Intercept (baseline average): **{coefs['intercept']:.2f} min**")
            coef_rows = [
                {"Feature": k.replace("num__", "").replace("cat__", ""), "Coefficient": v}
                for k, v in coefs.items()
                if k != "intercept"
            ]
            coef_df = pd.DataFrame(coef_rows).sort_values("Coefficient", key=abs, ascending=False)
            st.dataframe(coef_df, width="stretch", hide_index=True)
        else:
            st.markdown("##### Top Drivers Summary")
            st.dataframe(
                pd.DataFrame(metadata["feature_importance"]).rename(
                    columns={"feature": "Feature", "importance": "R² Drop", "std": "Std Dev"}
                ),
                width="stretch",
                hide_index=True,
            )


# ---------------------------------------------------------------------------
# Page 4: Delivery Time Prediction
# ---------------------------------------------------------------------------
def page_prediction(
    df: pd.DataFrame,
    pipeline: Any,
    metadata: Dict[str, Any],
) -> None:
    configure_dark_mpl()
    best_name = metadata["best_model_name"]
    best_rmse = float(metadata["best_model_metrics"]["RMSE"])
    best_mae = float(metadata["best_model_metrics"]["MAE"])

    traffic_options = metadata["category_values"]["traffic"]
    weather_options = metadata["category_values"]["weather"]
    num_ranges = metadata["numeric_ranges"]

    obs_hour_min = int(num_ranges["order_hour"]["min"])
    obs_hour_max = int(num_ranges["order_hour"]["max"])

    st.markdown(
        """
        <div class="hero-banner" style="padding:1.4rem 1.8rem;">
            <div class="hero-badge">Live ML Inference</div>
            <h1 class="hero-title" style="font-size:1.75rem;">Delivery Time Prediction</h1>
            <p class="hero-subtitle">Enter order details below to generate a real-time delivery estimate using the saved scikit-learn Pipeline.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if "prediction_history" not in st.session_state:
        st.session_state.prediction_history = []

    col_form, col_result = st.columns([1.05, 1.15], gap="large")

    with col_form:
        st.markdown("#### Order Parameters")
        with st.form("prediction_form", clear_on_submit=False):
            prep_time = st.number_input(
                "Preparation Time (minutes)",
                min_value=1.0,
                max_value=120.0,
                value=float(round(num_ranges["preparation_time_min"]["median"], 1)),
                step=0.5,
                help=f"Observed dataset range: {num_ranges['preparation_time_min']['min']:.1f}–{num_ranges['preparation_time_min']['max']:.1f} min",
            )
            distance_km = st.number_input(
                "Delivery Distance (kilometres)",
                min_value=0.1,
                max_value=35.0,
                value=float(round(num_ranges["distance_km"]["median"], 2)),
                step=0.5,
                help=f"Observed dataset range: {num_ranges['distance_km']['min']:.1f}–{num_ranges['distance_km']['max']:.1f} km",
            )
            c_cat1, c_cat2 = st.columns(2)
            with c_cat1:
                traffic_choice = st.selectbox(
                    "Traffic Condition",
                    options=traffic_options,
                    index=traffic_options.index("medium") if "medium" in traffic_options else 0,
                    format_func=format_category_label,
                    help="Options loaded directly from the training dataset categories.",
                )
            with c_cat2:
                weather_choice = st.selectbox(
                    "Weather Condition",
                    options=weather_options,
                    index=weather_options.index("clear") if "clear" in weather_options else 0,
                    format_func=format_category_label,
                    help="Dataset supports: " + ", ".join(format_category_label(w) for w in weather_options),
                )

            c_num1, c_num2 = st.columns(2)
            with c_num1:
                active_orders = st.slider(
                    "Nearby Active Orders",
                    min_value=1,
                    max_value=20,
                    value=int(round(num_ranges["active_orders_nearby"]["median"])),
                    help=f"Observed dataset range: {int(num_ranges['active_orders_nearby']['min'])}–{int(num_ranges['active_orders_nearby']['max'])}",
                )
            with c_num2:
                order_hour = st.slider(
                    "Order Hour (0–23)",
                    min_value=0,
                    max_value=23,
                    value=19,
                    help=f"Dataset orders span {obs_hour_min}:00 to {obs_hour_max}:00.",
                )

            submitted = st.form_submit_button("Predict Delivery Time")

        st.caption(
            f"Note: Weather categories reflect the actual dataset ({', '.join(format_category_label(w) for w in weather_options)}). "
            f"Order hours outside {obs_hour_min}–{obs_hour_max} extrapolate beyond training data."
        )

    with col_result:
        st.markdown("#### Prediction Output")
        if submitted:
            # Build single-row DataFrame with exact column names & order used in training
            input_df = pd.DataFrame([{
                "preparation_time_min": float(prep_time),
                "distance_km": float(distance_km),
                "active_orders_nearby": int(active_orders),
                "order_hour": int(order_hour),
                "traffic": traffic_choice,
                "weather": weather_choice,
            }])

            try:
                raw_pred = float(pipeline.predict(input_df)[0])
                pred_minutes = max(1.0, raw_pred)  # Delivery time cannot be non-positive

                st.session_state.last_prediction = {
                    "minutes": pred_minutes,
                    "raw_minutes": raw_pred,
                    "inputs": {
                        "Preparation Time": f"{prep_time:.1f} min",
                        "Distance": f"{distance_km:.2f} km",
                        "Traffic": format_category_label(traffic_choice),
                        "Weather": format_category_label(weather_choice),
                        "Active Orders Nearby": int(active_orders),
                        "Order Hour": f"{order_hour:02d}:00",
                    },
                    "out_of_hour_range": not (obs_hour_min <= order_hour <= obs_hour_max),
                    "timestamp": datetime.now().strftime("%H:%M:%S"),
                }

                st.session_state.prediction_history.insert(0, {
                    "Time": datetime.now().strftime("%H:%M:%S"),
                    "Prep (min)": prep_time,
                    "Dist (km)": distance_km,
                    "Traffic": format_category_label(traffic_choice),
                    "Weather": format_category_label(weather_choice),
                    "Active": active_orders,
                    "Hour": order_hour,
                    "Predicted (min)": round(pred_minutes, 1),
                })
                st.session_state.prediction_history = st.session_state.prediction_history[:10]
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")

        if "last_prediction" in st.session_state:
            lp = st.session_state.last_prediction
            pred_min = lp["minutes"]
            low_est = max(1.0, pred_min - best_rmse)
            high_est = pred_min + best_rmse

            q25, q75 = float(df[TARGET_COL].quantile(0.25)), float(df[TARGET_COL].quantile(0.75))
            if pred_min <= q25:
                pace_badge = '<span class="pill pill-emerald">Fast Delivery (Bottom 25%)</span>'
            elif pred_min <= q75:
                pace_badge = '<span class="pill">Typical Delivery (Middle 50%)</span>'
            else:
                pace_badge = '<span class="pill pill-rose">Extended Delivery (Top 25%)</span>'

            st.markdown(
                f"""
                <div class="prediction-hero">
                    <div class="pred-label">Estimated Delivery Time</div>
                    <div class="pred-number">{pred_min:.1f} <span class="pred-unit">min</span></div>
                    <div class="pred-range">
                        Expected range (± test RMSE): <strong>{low_est:.1f} – {high_est:.1f} min</strong>
                        &nbsp;·&nbsp; Avg error (MAE): ±{best_mae:.1f} min
                    </div>
                    <div style="margin-top:0.75rem;">{pace_badge}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if lp["out_of_hour_range"]:
                st.markdown(
                    f"""
                    <div class="note-box">
                        <strong>Extrapolation Notice:</strong> Order hour <strong>{lp['inputs']['Order Hour']}</strong>
                        is outside the training dataset's observed range ({obs_hour_min:02d}:00–{obs_hour_max:02d}:00).
                        Treat this prediction with extra caution.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.markdown(
                f"""
                <div class="section-card" style="margin-top:0.9rem;">
                    <div class="section-title">🧾 Prediction Summary & Model Used</div>
                    <p style="font-size:0.86rem; color:{TEXT_MUTED}; margin-bottom:0.6rem;">
                        Model: <strong style="color:{ACCENT_EMERALD};">{best_name}</strong>
                        (loaded from <code>models/best_model.pkl</code> with integrated preprocessing pipeline)
                    </p>
                    <div style="display:grid; grid-template-columns:repeat(3, 1fr); gap:0.65rem; font-size:0.88rem;">
                """
                + "".join(
                    f'<div style="background:#0B132B; border:1px solid {BORDER_COLOR}; border-radius:8px; padding:0.55rem 0.7rem;">'
                    f'<div style="color:{TEXT_MUTED}; font-size:0.74rem;">{k}</div>'
                    f'<div style="font-weight:700; color:#F8FAFC;">{v}</div></div>'
                    for k, v in lp["inputs"].items()
                )
                + "</div></div>",
                unsafe_allow_html=True,
            )

            # Benchmark chart comparing prediction vs dataset distribution
            fig, ax = plt.subplots(figsize=(7.0, 2.75))
            labels = ["Fastest\n(Min)", "Dataset\nMedian", "Your\nOrder", "Dataset\nMean", "75th\nPct"]
            values = [
                float(df[TARGET_COL].min()),
                float(df[TARGET_COL].median()),
                pred_min,
                float(df[TARGET_COL].mean()),
                q75,
            ]
            colors = ["#334155", "#475569", ACCENT_CYAN, "#6366F1", "#475569"]
            bars = ax.bar(labels, values, color=colors, edgecolor="#0B132B", width=0.55)
            for bar, val in zip(bars, values):
                ax.text(bar.get_x() + bar.get_width() / 2, val + 1.2, f"{val:.1f}", ha="center", va="bottom", fontsize=9, fontweight="bold", color="#F8FAFC")
            ax.set_ylim(0, max(values) * 1.24)
            ax.set_ylabel("Minutes")
            ax.set_title("Your Prediction vs. Dataset Benchmarks")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.markdown(
                f"""
                <div class="section-card" style="text-align:center; padding:2.6rem 1.8rem;">
                    <div style="font-size:2.4rem; margin-bottom:0.5rem;">🛵</div>
                    <div class="section-title">Ready to Estimate</div>
                    <p style="color:{TEXT_MUTED}; font-size:0.92rem; max-width:380px; margin:0 auto;">
                        Adjust the order parameters on the left and click
                        <strong>"Predict Delivery Time"</strong> to run live inference with
                        <strong>{best_name}</strong>.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    if st.session_state.prediction_history:
        st.markdown("##### Recent Predictions (This Session)")
        st.dataframe(pd.DataFrame(st.session_state.prediction_history), width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# Page 5: Model Information
# ---------------------------------------------------------------------------
def page_model_info(comparison_df: pd.DataFrame, metadata: Dict[str, Any]) -> None:
    best_name = metadata["best_model_name"]
    best_metrics = metadata["best_model_metrics"]
    runner_up = comparison_df.iloc[1] if len(comparison_df) > 1 else None

    st.markdown(
        """
        <div class="hero-banner" style="padding:1.4rem 1.8rem;">
            <div class="hero-badge">Technical Reference</div>
            <h1 class="hero-title" style="font-size:1.75rem;">Model Information & Evaluation Guide</h1>
            <p class="hero-subtitle">Clear explanations of regression, all four algorithms, evaluation metrics, leakage prevention, and why the winning model performed best.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns([1, 1])
    with c1:
        st.markdown(
            """
            <div class="section-card">
                <div class="section-title">📐 Why Regression Is Used</div>
                <p style="color:#CBD5E1; line-height:1.65; font-size:0.93rem;">
                    The target variable <code>delivery_time_min</code> is a <strong>continuous numerical value</strong>
                    (for example, 31.6, 52.5, or 79.9 minutes) rather than a discrete category.
                    <strong>Supervised regression</strong> learns a mapping from order features to a
                    continuous time estimate, letting us measure prediction error directly in minutes.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="section-card">
                <div class="section-title">🛡️ How Data Leakage Is Prevented</div>
                <p style="color:#CBD5E1; line-height:1.65; font-size:0.93rem;">
                    The dataset is split <strong>80% / 20% before any preprocessing</strong>.
                    Every model wraps a fresh <code>ColumnTransformer</code> (median imputation +
                    <code>StandardScaler</code> for numbers; most-frequent imputation +
                    <code>OneHotEncoder</code> for categories) inside a scikit-learn <code>Pipeline</code>.
                    Transformers are fitted <em>only</em> on training folds, and <code>order_id</code> is excluded.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("#### 🤖 Algorithms Compared")
    algos = [
        (
            "Linear Regression",
            "Fits a straight-line (weighted additive) relationship between the standardized input features and delivery time using Ordinary Least Squares.",
            "Fast, interpretable, low variance; excels when relationships are mostly linear/additive.",
            "Cannot capture strong nonlinear interactions without manual feature engineering.",
        ),
        (
            "K-Nearest Neighbors Regressor",
            "Stores the training orders and predicts a new order's delivery time as the distance-weighted average of its 11 closest historical neighbors.",
            "Simple, non-parametric, adapts naturally to local patterns.",
            "Sensitive to feature scaling (solved via StandardScaler) and suffers from sparsity in higher dimensions.",
        ),
        (
            "Decision Tree Regressor",
            "Splits orders recursively using if/else rules on feature thresholds to minimize prediction variance inside each leaf node (max depth 10).",
            "Captures nonlinear rules and interactions without requiring feature scaling.",
            "A single tree can overfit noisy observations and produces piecewise-constant step predictions.",
        ),
        (
            "Random Forest Regressor",
            "Trains an ensemble of 200 diverse decision trees on bootstrapped samples and random feature subsets, averaging their predictions.",
            "Significantly reduces single-tree variance and models complex nonlinear interactions robustly.",
            "Slower to train, less interpretable than linear models, and can slightly trail Linear Regression when data is genuinely linear.",
        ),
    ]
    a_cols = st.columns(2)
    for idx, (name, how, pro, con) in enumerate(algos):
        tag = f" &nbsp;<span class='pill pill-emerald'>BEST MODEL</span>" if name == best_name else ""
        with a_cols[idx % 2]:
            st.markdown(
                f"""
                <div class="section-card">
                    <div class="section-title">{name}{tag}</div>
                    <p style="color:#CBD5E1; font-size:0.89rem; line-height:1.58;">{how}</p>
                    <p style="font-size:0.84rem; color:#6EE7B7; margin-bottom:0.25rem;"><strong>Strength:</strong> {pro}</p>
                    <p style="font-size:0.84rem; color:#FDA4AF; margin-bottom:0;"><strong>Limitation:</strong> {con}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("#### 📏 Evaluation Metrics Explained")
    m1, m2, m3 = st.columns(3)
    with m1:
        st.markdown('<div class="section-card"><div class="section-title">MAE — Mean Absolute Error</div>', unsafe_allow_html=True)
        st.latex(r"\text{MAE} = \frac{1}{n}\sum_{i=1}^{n}|y_i - \hat{y}_i|")
        st.markdown(
            f"<p style='color:#CBD5E1; font-size:0.88rem;'>Average error magnitude in minutes. "
            f"Our best model is off by <strong>{best_metrics['MAE']:.2f} minutes</strong> on average. Lower is better.</p></div>",
            unsafe_allow_html=True,
        )
    with m2:
        st.markdown('<div class="section-card"><div class="section-title">RMSE — Root Mean Squared Error</div>', unsafe_allow_html=True)
        st.latex(r"\text{RMSE} = \sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2}")
        st.markdown(
            f"<p style='color:#CBD5E1; font-size:0.88rem;'>Penalizes large mistakes more heavily than MAE. "
            f"Our best model achieves <strong>{best_metrics['RMSE']:.2f} minutes</strong>. Used as the primary ranking metric.</p></div>",
            unsafe_allow_html=True,
        )
    with m3:
        st.markdown('<div class="section-card"><div class="section-title">R² — Coefficient of Determination</div>', unsafe_allow_html=True)
        st.latex(r"R^2 = 1 - \frac{\sum (y_i - \hat{y}_i)^2}{\sum (y_i - \bar{y})^2}")
        st.markdown(
            f"<p style='color:#CBD5E1; font-size:0.88rem;'>Proportion of delivery-time variance explained by the model. "
            f"Our best model explains <strong>{best_metrics['R2']*100:.2f}%</strong> of variance on unseen test orders. Higher is better (max 1.0).</p></div>",
            unsafe_allow_html=True,
        )

    # Dynamic explanation of why the winner won
    st.markdown("#### 🏆 Why the Winning Model Performed Best")
    if runner_up is not None:
        rmse_gap = float(runner_up["RMSE"]) - best_metrics["RMSE"]
        r2_gap = best_metrics["R2"] - float(runner_up["R2"])
        st.markdown(
            f"""
            <div class="best-banner">
                <p style="color:#E2E8F0; line-height:1.68; margin:0; font-size:0.95rem;">
                    <strong>{best_name}</strong> achieved the lowest test RMSE
                    (<strong>{best_metrics['RMSE']:.4f} min</strong>), lowest test MAE
                    (<strong>{best_metrics['MAE']:.4f} min</strong>), and highest test R²
                    (<strong>{best_metrics['R2']:.4f}</strong>) — outperforming the runner-up,
                    <strong>{runner_up['Model']}</strong>, by <strong>{rmse_gap:.4f} min</strong> in RMSE
                    and <strong>+{r2_gap:.4f}</strong> in R².
                    Its 5-fold cross-validation RMSE (<strong>{best_metrics['CV_RMSE']:.4f} min</strong>)
                    closely matches its held-out test RMSE, and its Train R²
                    (<strong>{best_metrics['Train_R2']:.4f}</strong>) closely matches its Test R²
                    (<strong>{best_metrics['R2']:.4f}</strong>), showing strong generalization with minimal overfitting.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        """
        <div class="note-box">
            <strong>Important Academic Transparency Note:</strong> All metrics, charts, and predictions
            in this application come from actual training on the supplied synthetic dataset
            (<code>06_food_delivery_time.csv</code>). Because the data is synthetic, the results
            demonstrate sound ML engineering methodology rather than guaranteed real-world courier accuracy.
        </div>
        """,
        unsafe_allow_html=True,
    )

    render_creators_section("Project Team")


# ---------------------------------------------------------------------------
# Main App Router
# ---------------------------------------------------------------------------
def main() -> None:
    inject_custom_css()

    # Load required artifacts with graceful error feedback
    try:
        df = load_dataset()
        pipeline, metadata = load_model_bundle()
        comparison_df = load_comparison()
        test_pred_df = load_test_predictions()
    except Exception as exc:
        st.error(f"Application startup error: {exc}")
        st.info("Run `python train.py` from the project root directory to generate the model and evaluation artifacts.")
        st.stop()

    # Sidebar Navigation
    with st.sidebar:
        st.markdown(
            """
            <div style="padding:0.4rem 0 1rem 0; border-bottom:1px solid #1E2D52; margin-bottom:1rem;">
                <div style="font-size:1.55rem; margin-bottom:0.2rem;">🛵</div>
                <div style="font-size:1.25rem; font-weight:800; color:#F8FAFC; line-height:1.2; letter-spacing:0.01em;">
                    Foodzilla
                </div>
                <div style="font-size:0.74rem; color:#38BDF8; font-weight:600; margin-top:0.24rem;">
                    Delivery Time Predictor
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        page = st.radio(
            "Navigation",
            options=[
                "🏠 Home Dashboard",
                "📊 Data Analysis",
                "⚖️ Model Comparison",
                "⏱️ Delivery Time Prediction",
                "ℹ️ Model Information",
            ],
            label_visibility="collapsed",
        )

        st.markdown("---")
        best_m = metadata["best_model_metrics"]
        st.markdown(
            f"""
            <div style="background:#0F1A36; border:1px solid #1E2D52; border-radius:10px; padding:0.85rem; font-size:0.8rem;">
                <div style="color:#94A3B8; font-weight:600; text-transform:uppercase; font-size:0.68rem; letter-spacing:0.06em;">Active Model</div>
                <div style="color:#10B981; font-weight:700; margin:0.2rem 0 0.45rem 0;">{metadata['best_model_name']}</div>
                <div style="color:#CBD5E1;">Test R²: <strong>{best_m['R2']:.4f}</strong></div>
                <div style="color:#CBD5E1;">Test RMSE: <strong>{best_m['RMSE']:.2f} min</strong></div>
                <div style="color:#CBD5E1;">Test MAE: <strong>{best_m['MAE']:.2f} min</strong></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption(f"Dataset: {metadata['dataset_info']['n_rows']:,} orders · 5-fold CV")

    # Render selected page
    if page == "🏠 Home Dashboard":
        page_home(df, metadata, comparison_df)
    elif page == "📊 Data Analysis":
        page_data_analysis(df)
    elif page == "⚖️ Model Comparison":
        page_model_comparison(comparison_df, metadata, test_pred_df)
    elif page == "⏱️ Delivery Time Prediction":
        page_prediction(df, pipeline, metadata)
    elif page == "ℹ️ Model Information":
        page_model_info(comparison_df, metadata)

    # Consistent footer displayed on every page
    render_footer()


if __name__ == "__main__":
    main()
