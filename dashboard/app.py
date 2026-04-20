"""
Streamlit Dashboard — AI Business Strategy Engine
===================================================
Multi-tab executive dashboard providing:
  Tab 1: Revenue Forecast — Prophet forecast chart with confidence bands
  Tab 2: Financials — Cash flow waterfall, burn rate, runway, margin trends
  Tab 3: Decisions  — Risk score meter, hiring badge, pricing signal
  Tab 4: Scenarios  — Side-by-side baseline vs. scenario comparison
  Tab 5: Executive Report — Full AI-generated narrative

Run with: streamlit run dashboard/app.py
"""

import streamlit as st

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Strategy Engine",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

import sys
from pathlib import Path

# Ensure project root is on path so modules resolve correctly
sys.path.insert(0, str(Path(__file__).parent.parent))

# Prophet is installed to a short path (C:\pylibs) to work around
# Windows MAX_PATH limitation with the bundled cmdstan directory tree.
if r"C:\pylibs" not in sys.path:
    sys.path.insert(0, r"C:\pylibs")

import io
import pandas as pd
from ingestion.loader import load_data, validate_data

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    .main { background: #080c18; }
    .stApp { background: linear-gradient(160deg, #080c18 0%, #0c1224 60%, #080c18 100%); }

    /* ── Sidebar: fix all text blending into background ─────────── */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0d1526 0%, #101828 100%);
        border-right: 1px solid rgba(99, 102, 241, 0.3);
    }
    [data-testid="stSidebar"] * { color: #d1d9f0 !important; }
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] strong { color: #f0f4ff !important; font-weight: 700 !important; }
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] em { color: #94a3b8 !important; font-style: italic; }
    [data-testid="stSidebar"] [data-testid="stMarkdown"] p { color: #a8b8d8 !important; }
    [data-testid="stSidebar"] hr { border-color: rgba(99,102,241,0.3) !important; margin: 12px 0 !important; }

    /* ── Global text ────────────────────────────────────────────── */
    p, li { color: #c8d6f0 !important; }
    .stMarkdown p { color: #c8d6f0 !important; line-height: 1.7; }

    /* ── Metric cards ───────────────────────────────────────────── */
    [data-testid="stMetric"] {
        background: linear-gradient(135deg, rgba(20,28,50,0.95) 0%, rgba(15,22,40,0.95) 100%);
        border: 1px solid rgba(99, 102, 241, 0.4);
        border-radius: 14px;
        padding: 18px 16px;
        backdrop-filter: blur(12px);
        box-shadow: 0 4px 20px rgba(0,0,0,0.4), inset 0 1px 0 rgba(255,255,255,0.05);
    }
    [data-testid="stMetricValue"] { color: #ffffff !important; font-weight: 700 !important; font-size: 1.3rem !important; }
    [data-testid="stMetricLabel"] { color: #8fa8cc !important; font-size: 0.75rem !important; font-weight: 600 !important; text-transform: uppercase; letter-spacing: 0.07em; }
    [data-testid="stMetricDelta"] { font-size: 0.82rem !important; font-weight: 600 !important; }

    /* ── Tabs ───────────────────────────────────────────────────── */
    .stTabs [data-baseweb="tab-list"] {
        background: rgba(15, 22, 40, 0.85);
        border-radius: 12px;
        padding: 5px;
        gap: 4px;
        border: 1px solid rgba(99, 102, 241, 0.25);
    }
    .stTabs [data-baseweb="tab"] {
        color: #8fa8cc !important;
        border-radius: 8px;
        padding: 9px 22px;
        font-weight: 600;
        font-size: 0.88rem;
        transition: all 0.15s;
    }
    .stTabs [data-baseweb="tab"]:hover { color: #c8d6f0 !important; background: rgba(99,102,241,0.12) !important; }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #6366f1, #8b5cf6) !important;
        color: #ffffff !important;
        box-shadow: 0 2px 10px rgba(99,102,241,0.4);
    }

    /* ── Headers ────────────────────────────────────────────────── */
    h1, h2, h3, h4 { color: #f0f4ff !important; }
    h1 { font-size: 1.8rem !important; font-weight: 800 !important; letter-spacing: -0.02em; }
    h2 { font-size: 1.3rem !important; font-weight: 700 !important; }
    h3 { font-size: 1.1rem !important; font-weight: 600 !important; color: #c8d6f0 !important; }

    .risk-badge { display:inline-block; padding:6px 16px; border-radius:20px; font-weight:700; font-size:0.9rem; letter-spacing:0.04em; }
    .risk-low      { background:rgba(16,185,129,0.18); color:#34d399; border:1px solid rgba(16,185,129,0.5); }
    .risk-moderate { background:rgba(245,158,11,0.18); color:#fbbf24; border:1px solid rgba(245,158,11,0.5); }
    .risk-high     { background:rgba(239,68,68,0.18);  color:#f87171; border:1px solid rgba(239,68,68,0.5); }
    .risk-critical { background:rgba(239,68,68,0.35);  color:#fca5a5; border:1px solid rgba(239,68,68,0.7); }

    /* ── Decision cards ─────────────────────────────────────────── */
    .decision-card {
        background: linear-gradient(135deg, rgba(18,26,46,0.95) 0%, rgba(14,20,38,0.95) 100%);
        border: 1px solid rgba(99, 102, 241, 0.28);
        border-radius: 14px;
        padding: 20px;
        margin-bottom: 14px;
        box-shadow: 0 2px 12px rgba(0,0,0,0.3);
        transition: border-color 0.2s;
    }
    .decision-card:hover { border-color: rgba(99,102,241,0.55); }

    /* ── Narrative box ────────────────────────────────────────── */
    .narrative-box {
        background: linear-gradient(135deg, rgba(14,20,38,0.9), rgba(10,16,30,0.9));
        border: 1px solid rgba(99, 102, 241, 0.3);
        border-radius: 14px;
        padding: 28px 32px;
        color: #d0daf4 !important;
        line-height: 1.8;
        font-size: 0.95rem;
    }
    .narrative-box h2, .narrative-box h3 { color: #f0f4ff !important; }
    .narrative-box strong { color: #a5b4fc !important; }

    /* ── Buttons ────────────────────────────────────────────────── */
    .stButton > button {
        background: linear-gradient(135deg, #6366f1, #8b5cf6);
        color: #ffffff !important;
        border: none;
        border-radius: 10px;
        font-weight: 700;
        padding: 11px 28px;
        font-size: 0.9rem;
        transition: all 0.2s ease;
        box-shadow: 0 4px 15px rgba(99,102,241,0.35);
    }
    .stButton > button:hover { transform: translateY(-2px); box-shadow: 0 6px 20px rgba(99,102,241,0.5); }

    /* ── Charts / layout ─────────────────────────────────────────── */
    .js-plotly-plot { border-radius: 14px; overflow: hidden; box-shadow: 0 4px 20px rgba(0,0,0,0.3); }
    hr { border-color: rgba(99,102,241,0.2) !important; margin: 20px 0 !important; }

    /* ── Expander ───────────────────────────────────────────────── */
    [data-testid="stExpander"] { border: 1px solid rgba(99,102,241,0.2) !important; border-radius: 10px !important; }
    [data-testid="stExpander"] summary { color: #c8d6f0 !important; font-weight: 600; }

    /* ── Dataframe table ─────────────────────────────────────────── */
    [data-testid="stDataFrame"] thead th { background: rgba(99,102,241,0.2) !important; color: #c8d6f0 !important; font-weight: 600; }
    [data-testid="stDataFrame"] tbody td { color: #d0daf4 !important; }

    /* ── Selectbox ───────────────────────────────────────────────── */
    [data-testid="stSelectbox"] > div > div[data-baseweb="select"] > div {
        background: rgba(15,22,40,0.8) !important;
        border: 1px solid rgba(99,102,241,0.35) !important;
        color: #f0f4ff !important;
        border-radius: 8px !important;
    }

    /* ── Full-width layout ──────────────────────────────────────────── */
    .main .block-container {
        padding-top: 1.5rem !important;
        padding-bottom: 2rem !important;
        padding-left: 2rem !important;
        padding-right: 2rem !important;
        max-width: 100% !important;
    }

    /* ═══════════════════════════════════════════════════════════════
       RESPONSIVE — Tablet  (max 1024px)
    ═══════════════════════════════════════════════════════════════ */
    @media (max-width: 1024px) {
        .main .block-container {
            padding-left: 1rem !important;
            padding-right: 1rem !important;
        }

        /* KPI metric row: 3 per row instead of 6 */
        [data-testid="stHorizontalBlock"] {
            flex-wrap: wrap !important;
        }
        [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
            min-width: calc(33.333% - 1rem) !important;
            flex: 1 1 calc(33.333% - 1rem) !important;
        }

        h1 { font-size: 1.5rem !important; }
        h2 { font-size: 1.15rem !important; }

        /* Tabs: allow horizontal scroll if needed */
        .stTabs [data-baseweb="tab-list"] {
            overflow-x: auto !important;
            flex-wrap: nowrap !important;
        }

        /* Gauge & radar row: stack vertically */
        .element-container:has(.js-plotly-plot) {
            min-width: 100% !important;
        }
    }

    /* ═══════════════════════════════════════════════════════════════
       RESPONSIVE — Mobile  (max 768px)
    ═══════════════════════════════════════════════════════════════ */
    @media (max-width: 768px) {
        .main .block-container {
            padding-left: 0.5rem !important;
            padding-right: 0.5rem !important;
            padding-top: 0.75rem !important;
        }

        /* Stack ALL columns to full width */
        [data-testid="stHorizontalBlock"] {
            flex-wrap: wrap !important;
        }
        [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
            min-width: calc(50% - 0.5rem) !important;
            flex: 1 1 calc(50% - 0.5rem) !important;
        }

        /* KPI cards: 2 per row on mobile */
        [data-testid="stMetric"] {
            padding: 12px !important;
        }
        [data-testid="stMetricValue"] {
            font-size: 1.05rem !important;
        }
        [data-testid="stMetricLabel"] {
            font-size: 0.65rem !important;
        }

        /* Title shrink */
        h1 { font-size: 1.25rem !important; }
        h2 { font-size: 1rem !important; }
        h3 { font-size: 0.9rem !important; }

        /* Tabs: scrollable narrow strip */
        .stTabs [data-baseweb="tab-list"] {
            overflow-x: auto !important;
            flex-wrap: nowrap !important;
            padding: 3px !important;
            -webkit-overflow-scrolling: touch;
        }
        .stTabs [data-baseweb="tab"] {
            padding: 7px 14px !important;
            font-size: 0.78rem !important;
            white-space: nowrap !important;
        }

        /* Decision cards: single column */
        .decision-card {
            margin-bottom: 10px !important;
        }

        /* Narrative box: less side padding */
        .narrative-box {
            padding: 16px 14px !important;
            font-size: 0.88rem !important;
        }

        /* Risk badge */
        .risk-badge {
            font-size: 0.78rem !important;
            padding: 4px 12px !important;
        }

        /* Sidebar: Streamlit collapses it natively on mobile;
           ensure text is still readable when expanded */
        [data-testid="stSidebar"] {
            min-width: 220px !important;
        }

        /* Form sliders / inputs full width */
        [data-testid="stForm"] {
            padding: 12px !important;
        }

        /* Buttons full width on mobile */
        .stButton > button {
            width: 100% !important;
            padding: 10px 16px !important;
        }

        /* Charts: ensure they don't overflow */
        .js-plotly-plot {
            max-width: 100% !important;
            overflow: hidden !important;
        }
    }

    /* ═══════════════════════════════════════════════════════════════
       RESPONSIVE — Small Mobile  (max 480px)
    ═══════════════════════════════════════════════════════════════ */
    @media (max-width: 480px) {
        /* 1 column: each metric takes full row */
        [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
            min-width: 100% !important;
            flex: 1 1 100% !important;
        }

        h1 { font-size: 1.1rem !important; }
        [data-testid="stMetricValue"] { font-size: 1rem !important; }
    }
</style>
""", unsafe_allow_html=True)

PLOTLY_TEMPLATE = dict(
    layout=dict(
        paper_bgcolor="rgba(10,14,26,0)",
        plot_bgcolor="rgba(15,23,42,0.4)",
        font=dict(color="#94a3b8", family="Inter"),
        xaxis=dict(gridcolor="rgba(99,102,241,0.1)", zerolinecolor="rgba(99,102,241,0.2)"),
        yaxis=dict(gridcolor="rgba(99,102,241,0.1)", zerolinecolor="rgba(99,102,241,0.2)"),
        legend=dict(bgcolor="rgba(15,23,42,0.8)", bordercolor="rgba(99,102,241,0.2)", borderwidth=1),
        colorway=["#6366f1", "#8b5cf6", "#10b981", "#f59e0b", "#ef4444", "#06b6d4"],
    )
)


# ── Indian Rupee formatter ─────────────────────────────────────────────────────
def fmt_inr(amount: float, decimals: int = 0) -> str:
    """
    Format a number in the Indian numbering system with ₹ prefix.
    Groups: ones/thousands use 3 digits, then every 2 digits (lakhs, crores).
    Examples: 1500 → ₹1,500  |  150000 → ₹1,50,000  |  15000000 → ₹1,50,00,000
    """
    neg = amount < 0
    s = f"{abs(amount):.{decimals}f}"
    if '.' in s:
        integer_part, decimal_part = s.split('.')
    else:
        integer_part, decimal_part = s, ''
    if len(integer_part) <= 3:
        formatted = integer_part
    else:
        last3 = integer_part[-3:]
        rest = integer_part[:-3]
        groups = []
        while len(rest) > 2:
            groups.insert(0, rest[-2:])
            rest = rest[:-2]
        if rest:
            groups.insert(0, rest)
        formatted = ','.join(groups) + ',' + last3
    result = f"₹{formatted}"
    if decimal_part:
        result += f".{decimal_part}"
    return f"-{result}" if neg else result


# ── Pipeline caching ───────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def run_pipeline_v4(df_json: str, horizon: int = 6):
    df = pd.read_json(io.StringIO(df_json), convert_dates=["month"])
    df["month"] = pd.to_datetime(df["month"])
    forecast = run_forecast(df, horizon_months=horizon)
    financials = compute_all_financials(forecast, df)
    optimization = run_optimization(
        financials=financials,
        avg_forecast_revenue=forecast["avg_forecast_revenue"],
    )
    decisions = generate_decisions(forecast, financials, optimization)
    return forecast, financials, optimization, decisions


@st.cache_data(show_spinner=False)
def run_cached_scenario_v4(df_json: str, overrides_json: str, label: str, horizon: int):
    import json
    df = pd.read_json(io.StringIO(df_json), convert_dates=["month"])
    df["month"] = pd.to_datetime(df["month"])
    overrides = json.loads(overrides_json)
    return run_scenario(df, overrides, horizon_months=horizon, scenario_label=label)


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🧠 AI Strategy Engine")
    st.markdown("*Decision Intelligence for Service Companies*")
    st.divider()

    st.divider()
    st.caption("v1.0 · Built with Prophet + PuLP + FastAPI + Streamlit")

# Read forecast horizon from session state (set by slider in Revenue Forecast tab)
horizon = st.session_state.get("horizon_slider", 6)


# ── Main content ───────────────────────────────────────────────────────────────

# Use the data cache as the source of truth — NOT the widget state.
# The widget state becomes True too early (before cache is saved).
is_uploaded = "df_json_cache" in st.session_state

if not is_uploaded:
    st.markdown("""
<div style="
    display:flex; flex-direction:column; align-items:center; justify-content:center;
    padding-top:2rem; padding-bottom:1rem; text-align:center;
">
    <div style="font-size:4rem; margin-bottom:16px">📈</div>
    <h1 style="font-size:2rem; font-weight:800; color:#f0f4ff; margin-bottom:8px">
        AI Business Strategy Engine
    </h1>
    <p style="color:#8fa8cc; font-size:1.05rem; max-width:520px; line-height:1.7;">
        Upload your business CSV below to run a full 6-layer decision intelligence pipeline.
    </p>
</div>
""", unsafe_allow_html=True)

    with st.container(border=True):
        st.markdown("<h4 style='text-align:center; color:#e2e8f0; margin-bottom:15px; font-weight:600;'>📥 Upload Business Data</h4>", unsafe_allow_html=True)
        uploaded_initial = st.file_uploader(
            "Upload CSV",
            type=["csv"],
            label_visibility="collapsed",
            key="csv_uploader"
        )
        # ─── Parse & cache the file HERE, before st.stop() ───────────────────
        if uploaded_initial:
            try:
                _df = load_data(pd.read_csv(uploaded_initial))
                validate_data(_df)
                st.session_state["df_json_cache"] = _df.to_json(date_format="iso")
                st.rerun()  # Force clean transition to dashboard mode
            except Exception as e:
                st.error(f"❌ {e}")
        # ─────────────────────────────────────────────────────────────────────
        st.markdown("""
<div style="text-align:center; margin-top:20px; padding-top:20px; border-top:1px solid rgba(255,255,255,0.08);">
    <div style="color:#c8d6f0; font-size:0.95rem; font-weight:600; margin-bottom:8px">
        Data Requirements
    </div>
    <div style="color:#6b7a99; font-size:0.85rem; line-height:1.7">
        Required columns &nbsp;•&nbsp; <code style="color:#818cf8; background:rgba(99,102,241,0.1); padding:2px 4px; border-radius:4px">month</code> &nbsp;•&nbsp;
        <code style="color:#818cf8; background:rgba(99,102,241,0.1); padding:2px 4px; border-radius:4px">revenue</code> &nbsp;•&nbsp;
        <code style="color:#818cf8; background:rgba(99,102,241,0.1); padding:2px 4px; border-radius:4px">team_cost</code> &nbsp;•&nbsp;
        <code style="color:#818cf8; background:rgba(99,102,241,0.1); padding:2px 4px; border-radius:4px">marketing_spend</code><br>
        <code style="color:#818cf8; background:rgba(99,102,241,0.1); padding:2px 4px; border-radius:4px">fixed_expenses</code> &nbsp;•&nbsp;
        <code style="color:#818cf8; background:rgba(99,102,241,0.1); padding:2px 4px; border-radius:4px">variable_expenses</code> &nbsp;•&nbsp;
        <code style="color:#818cf8; background:rgba(99,102,241,0.1); padding:2px 4px; border-radius:4px">cac</code><br>
        <code style="color:#818cf8; background:rgba(99,102,241,0.1); padding:2px 4px; border-radius:4px">service_a_margin</code> &nbsp;•&nbsp;
        <code style="color:#818cf8; background:rgba(99,102,241,0.1); padding:2px 4px; border-radius:4px">service_b_margin</code> &nbsp;•&nbsp;
        <code style="color:#818cf8; background:rgba(99,102,241,0.1); padding:2px 4px; border-radius:4px">service_c_margin</code><br><br>
        <span style="color:#8fa8cc">⚠️ Minimum 12 months of data required</span>
    </div>
</div>
""", unsafe_allow_html=True)
    st.stop()
else:
    # Dashboard mode — slim uploader for replacing the file.
    # Uses a DIFFERENT key from the landing page uploader to avoid
    # Streamlit's widget-position-reset that caused the double-upload bug.
    new_upload = st.file_uploader(
        "📂 Replace Data File (CSV)",
        type=["csv"],
        label_visibility="visible",
        key="csv_uploader_replace"
    )
    if new_upload:
        try:
            _df = load_data(pd.read_csv(new_upload))
            validate_data(_df)
            st.session_state["df_json_cache"] = _df.to_json(date_format="iso")
            st.rerun()  # Refresh dashboard with new data
        except Exception as e:
            st.error(f"❌ {e}")
            st.stop()

# ─── Always restore df from session_state cache (never from raw buffer) ───────
df = None
if "df_json_cache" in st.session_state:
    df = pd.read_json(io.StringIO(st.session_state["df_json_cache"]))
    df["month"] = pd.to_datetime(df["month"])

if df is None:
    st.warning("No data loaded. Please upload a CSV file to continue.")
    st.stop()

# --- HEAVY IMPORTS DEFERRED TO IMPROVE INITIAL LOAD TIME ---
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

from ingestion.loader import get_feature_summary
from forecasting.prophet_model import run_forecast
from financial.modeler import compute_all_financials
from optimization.optimizer import run_optimization
from decision.engine import generate_decisions
from explanation.explainer import generate_full_report
from simulation.simulator import run_scenario, compare_scenarios, SCENARIO_TEMPLATES

# Run pipeline
with st.spinner("🔄 Running decision intelligence pipeline..."):
    try:
        forecast, financials, optimization, decisions = run_pipeline_v4(
            df.to_json(date_format='iso'), horizon
        )
        summary = get_feature_summary(df)
    except Exception as e:
        st.error(f"Pipeline error: {e}")
        st.stop()

# ── KPI Header ────────────────────────────────────────────────────────────────
risk = decisions["risk"]
risk_label = risk["risk_label"]
risk_colors = {"LOW": "🟢", "MODERATE": "🟡", "HIGH": "🟠", "CRITICAL": "🔴"}

st.markdown(f"## 🧠 AI Business Strategy Engine &nbsp; {risk_colors.get(risk_label, '🟡')} Risk: **{risk_label}** ({risk['composite_score']}/100)")

col1, col2, col3, col4, col5, col6 = st.columns(6)
col1.metric(
    "💰 Avg Revenue", fmt_inr(summary['avg_monthly_revenue']),
    f"{summary['revenue_growth_trend']:+.1f}%",
    help="Average monthly revenue across all historical months. Delta = total growth from first to last month."
)
mape_display = f"{forecast['mape_pct']:.1f}%" if forecast['mape_pct'] <= 50 else "⚠️ High uncertainty"
col2.metric(
    "📈 Forecast Revenue", fmt_inr(forecast['avg_forecast_revenue']),
    f"MAPE: {mape_display}",
    help=f"Average projected monthly revenue over the next {horizon} months. MAPE = model accuracy on holdout data."
)
col3.metric(
    "💸 Projected CF", fmt_inr(financials['avg_projected_cash_flow']),
    f"{financials['avg_projected_margin_pct']:.1f}% margin",
    help="Average projected monthly cash flow (revenue − all costs) over the forecast horizon."
)
col4.metric(
    "🔥 Burn Rate", fmt_inr(financials['burn_rate']) + "/mo",
    "✅ CF+" if financials['burn_rate'] == 0 else "⚠️ Burning",
    help="Monthly cash burn. ₹0/mo means the business is cash-flow positive and not burning reserves."
)
col5.metric(
    "⏳ Runway",
    f"{financials['runway_months']}mo" if financials["runway_months"] else "∞",
    "Cash positive" if not financials["runway_months"] else (
        "⚠️ Critical" if financials["runway_months"] < 6 else "OK"
    ),
    help="Months of cash reserves remaining at current burn rate. ∞ = no burn (profitable)."
)
col6.metric(
    "🎯 Break-even Prob", f"{financials['avg_breakeven_probability']:.0f}%",
    "High confidence" if financials["avg_breakeven_probability"] > 70 else "Monitor closely",
    help="Probability of achieving break-even in the forecast period, based on projected cash flow distributions."
)

st.divider()

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📈 Revenue Forecast",
    "💰 Financials",
    "🎯 Decisions",
    "🔀 Scenarios",
    "📋 Executive Report",
])

# Inject JS: set native tooltip (title) on each tab button on hover
st.markdown("""
<script>
(function() {
    var tips = [
        "Revenue Forecast — Prophet model predictions, confidence bands & accuracy",
        "Financials — Cash flow history, projected margins, cost structure & break-even",
        "Decisions — AI-generated actions: pricing, hiring, marketing & cost optimisation",
        "Scenarios — Simulate business levers and compare outcomes vs baseline",
        "Executive Report — LLM narrative summary for board-level communication"
    ];
    function applyTips() {
        var tabs = document.querySelectorAll('[data-baseweb="tab"]');
        tabs.forEach(function(tab, i) {
            if (i < tips.length) tab.setAttribute('title', tips[i]);
        });
    }
    setTimeout(applyTips, 600);
    setTimeout(applyTips, 1800);
    setTimeout(applyTips, 4000);
})();
</script>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 1: REVENUE FORECAST
# ═══════════════════════════════════════════════════════════════════════════════
with tab1:
    _col_h, _col_s = st.columns([2, 1])
    with _col_h:
        st.markdown("### Revenue Forecast — Next {} Months".format(horizon))
    with _col_s:
        horizon = st.slider("📅 Forecast Horizon (months)", 3, 12, horizon, key="horizon_slider")

    fc_df = forecast["forecast"].copy()
    hist_df = df[["month", "revenue"]].copy()

    fig = go.Figure()

    # Historical revenue
    fig.add_trace(go.Scatter(
        x=hist_df["month"], y=hist_df["revenue"],
        name="Historical Revenue",
        line=dict(color="#6366f1", width=2.5),
        mode="lines+markers",
        marker=dict(size=5),
    ))

    # Confidence band
    fig.add_trace(go.Scatter(
        x=pd.concat([fc_df["month"], fc_df["month"][::-1]]),
        y=pd.concat([fc_df["forecast_upper"], fc_df["forecast_lower"][::-1]]),
        fill="toself",
        fillcolor="rgba(139, 92, 246, 0.15)",
        line=dict(color="rgba(255,255,255,0)"),
        name="80% Confidence Band",
        hoverinfo="skip",
    ))

    # Forecast line
    fig.add_trace(go.Scatter(
        x=fc_df["month"], y=fc_df["revenue_forecast"],
        name="Forecast",
        line=dict(color="#8b5cf6", width=2.5, dash="dot"),
        mode="lines+markers",
        marker=dict(size=7, symbol="diamond"),
    ))

    fig.update_layout(
        **PLOTLY_TEMPLATE["layout"],
        height=450,
        xaxis_title="Month",
        yaxis_title="Revenue (₹)",
        yaxis_tickformat=",",
        yaxis_tickprefix="₹",
        hovermode="x unified",
        margin=dict(l=0, r=0, t=10, b=0),
        legend_orientation="h",
        legend_yanchor="bottom",
        legend_y=1.02,
        legend_xanchor="left",
        legend_x=0,
    )
    st.plotly_chart(fig, use_container_width=True)

    # Metrics row
    mc1, mc2, mc3, mc4 = st.columns(4)
    mc1.metric("Model", forecast["model_name"])
    mc2.metric("Seasonality", forecast["seasonality_mode"].capitalize())
    mc3.metric("MAPE", f"{forecast['mape_pct']:.2f}%",
               "✅ Excellent" if forecast["mape"] < 0.10 else
               "✅ Good" if forecast["mape"] < 0.15 else "⚠️ Review data")
    mc4.metric("Growth Momentum", f"{forecast['growth_momentum']:+.1f}%")

    st.divider()
    st.markdown("**Forecast Table**")
    st.dataframe(
        fc_df.rename(columns={
            "month": "Month", "revenue_forecast": "Forecast (₹)",
            "forecast_lower": "Lower 80% CI", "forecast_upper": "Upper 80% CI"
        }).style.format({
            "Forecast (₹)": fmt_inr, "Lower 80% CI": fmt_inr, "Upper 80% CI": fmt_inr
        }),
        use_container_width=True, hide_index=True,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2: FINANCIALS
# ═══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown("### Financial Health Dashboard")

    proj_df = financials["projected_df"].copy()

    left, right = st.columns(2)
    with left:
        # Historical cash flow
        df_plot = df.copy()
        df_plot["total_costs"] = (
            df_plot["team_cost"] + df_plot["marketing_spend"] +
            df_plot["fixed_expenses"] + df_plot["variable_expenses"]
        )
        df_plot["cash_flow"] = df_plot["revenue"] - df_plot["total_costs"]
        fig_cf = go.Figure()
        fig_cf.add_trace(go.Bar(
            x=df_plot["month"], y=df_plot["revenue"],
            name="Revenue", marker_color="#6366f1", opacity=0.85,
        ))
        fig_cf.add_trace(go.Bar(
            x=df_plot["month"], y=-df_plot["total_costs"],
            name="Total Costs", marker_color="rgba(239,68,68,0.7)",
        ))
        fig_cf.add_trace(go.Scatter(
            x=df_plot["month"], y=df_plot["cash_flow"],
            name="Net Cash Flow", line=dict(color="#10b981", width=2.5),
            mode="lines+markers",
        ))
        fig_cf.update_layout(
            **PLOTLY_TEMPLATE["layout"],
            barmode="relative", height=340,
            title="Historical Revenue vs. Costs (Waterfall)",
            yaxis_tickformat=",", yaxis_tickprefix="₹", margin=dict(l=0, r=0, t=40, b=0),
        )
        st.plotly_chart(fig_cf, use_container_width=True)

    with right:
        # Projected margin & break-even probability
        fig_proj = make_subplots(specs=[[{"secondary_y": True}]])
        fig_proj.add_trace(go.Bar(
            x=proj_df["month"], y=proj_df["projected_cash_flow"],
            name="Projected Cash Flow",
            marker_color=["#10b981" if v >= 0 else "#ef4444" for v in proj_df["projected_cash_flow"]],
        ), secondary_y=False)
        fig_proj.add_trace(go.Scatter(
            x=proj_df["month"], y=proj_df["breakeven_probability"],
            name="Break-even Prob %", line=dict(color="#f59e0b", width=2.5),
            mode="lines+markers",
        ), secondary_y=True)
        fig_proj.update_layout(
            **PLOTLY_TEMPLATE["layout"],
            height=340,
            title="Projected Cash Flow & Break-even Probability",
            margin=dict(l=0, r=0, t=40, b=0),
        )
        fig_proj.update_yaxes(tickformat=",", tickprefix="₹", secondary_y=False)
        fig_proj.update_yaxes(ticksuffix="%", secondary_y=True)
        st.plotly_chart(fig_proj, use_container_width=True)

    st.divider()
    fc1, fc2 = st.columns(2)
    with fc1:
        st.markdown("**Cost Structure (Latest Month)**")
        cb = financials["cost_breakdown"]
        fig_pie = px.pie(
            names=list(cb.keys()),
            values=list(cb.values()),
            color_discrete_sequence=["#6366f1", "#8b5cf6", "#10b981", "#f59e0b"],
        )
        fig_pie.update_layout(**PLOTLY_TEMPLATE["layout"], height=280, margin=dict(l=0, r=0, t=0, b=0))
        st.plotly_chart(fig_pie, use_container_width=True)

    with fc2:
        st.markdown("**Service Margin Comparison**")
        sm = financials["service_margins"]
        fig_bar = go.Figure(go.Bar(
            x=[k.replace("_", " ").title() for k in sm.keys()],
            y=[v * 100 for v in sm.values()],
            marker_color=["#6366f1", "#8b5cf6", "#10b981"],
            text=[f"{v*100:.1f}%" for v in sm.values()],
            textposition="outside",
        ))
        fig_bar.update_layout(
            **PLOTLY_TEMPLATE["layout"],
            height=280,
            yaxis_ticksuffix="%",
            margin=dict(l=0, r=0, t=0, b=0),
        )
        st.plotly_chart(fig_bar, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 3: DECISIONS
# ═══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown("### Strategic Decision Dashboard")

    risk_css = {"LOW": "risk-low", "MODERATE": "risk-moderate",
                "HIGH": "risk-high", "CRITICAL": "risk-critical"}

    # Risk gauge
    risk_score = risk["composite_score"]
    fig_gauge = go.Figure(go.Indicator(
        mode="gauge+number",
        value=risk_score,
        domain={"x": [0, 1], "y": [0, 1]},
        title={
            "text": f"<b>Business Risk Score</b><br><span style='font-size:0.9em;color:#a5b4fc'>{risk_label}</span>",
            "font": {"size": 18, "color": "#f0f4ff"}
        },
        gauge={
            "axis": {
                "range": [0, 100],
                "tickcolor": "#c8d6f0",
                "tickfont": {"color": "#c8d6f0", "size": 12},
                "nticks": 6,
            },
            "bar": {"color": "#818cf8", "thickness": 0.25},
            "bgcolor": "rgba(0,0,0,0)",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 30],  "color": "rgba(16,185,129,0.35)"},
                {"range": [30, 50], "color": "rgba(245,158,11,0.30)"},
                {"range": [50, 70], "color": "rgba(239,68,68,0.25)"},
                {"range": [70, 100],"color": "rgba(239,68,68,0.45)"},
            ],
            "threshold": {"line": {"color": "#ef4444", "width": 3}, "thickness": 0.75, "value": 70},
        },
        number={"font": {"color": "#ffffff", "size": 48}, "suffix": "/100"},
    ))
    fig_gauge.update_layout(
        paper_bgcolor="rgba(10,14,26,0)",
        height=340,
        font=dict(color="#c8d6f0", family="Inter"),
        margin=dict(l=30, r=30, t=80, b=20),
    )

    g1, g2 = st.columns([1, 1])
    with g1:
        st.plotly_chart(fig_gauge, use_container_width=True)

    with g2:
        st.markdown("**Risk Dimension Breakdown**")
        comps = risk["components"]
        dim_labels = {"runway_risk": "Runway Risk", "margin_risk": "Margin Risk",
                      "forecast_uncertainty": "Forecast Uncertainty",
                      "growth_risk": "Growth Risk", "breakeven_risk": "Break-even Risk"}
        scores = [comps[k]["score"] for k in comps]
        weights = [comps[k]["weight"] for k in comps]
        labels = [dim_labels.get(k, k) for k in comps]

        fig_radar = go.Figure(go.Scatterpolar(
            r=scores, theta=labels, fill="toself",
            line=dict(color="#6366f1", width=2.5),
            fillcolor="rgba(99,102,241,0.18)",
            marker=dict(color="#818cf8", size=6),
        ))
        fig_radar.update_layout(
            polar=dict(
                radialaxis=dict(
                    visible=True, range=[0, 100],
                    color="#c8d6f0",
                    tickfont=dict(color="#c8d6f0", size=11),
                    gridcolor="rgba(99,102,241,0.2)",
                ),
                angularaxis=dict(
                    color="#f0f4ff",
                    tickfont=dict(color="#d0daf4", size=12),
                    gridcolor="rgba(99,102,241,0.15)",
                ),
                bgcolor="rgba(15,22,40,0.5)",
            ),
            paper_bgcolor="rgba(10,14,26,0)",
            height=340, margin=dict(l=50, r=50, t=30, b=30),
            font=dict(color="#d0daf4", family="Inter"),
        )
        st.plotly_chart(fig_radar, use_container_width=True)

    st.divider()

    # Decision cards
    d_cols = st.columns(2)
    decision_items = [
        ("💲 Pricing", decisions["pricing"]["action"], decisions["pricing"]["rationale"]),
        ("👥 Hiring", decisions["hiring"]["suggestion"], decisions["hiring"]["rationale"]),
        ("🏆 Service Expansion",
         f"Focus on {decisions['service_expansion']['expand']}",
         decisions["service_expansion"]["rationale"]),
        ("💡 Marketing", decisions["marketing"]["action"],
         decisions["marketing"]["rationale"]),
        ("⚙️ Cost Optimization",
         decisions['cost_optimization']['action'],
         decisions["cost_optimization"]["rationale"]),
    ]

    for i, (title, action, rationale) in enumerate(decision_items):
        col = d_cols[i % 2]
        with col:
            action_color = {"INCREASE": "#10b981", "HIRE NOW": "#10b981",
                           "DECREASE": "#ef4444", "SCALE BACK / FREEZE": "#ef4444",
                           "MAINTAIN": "#f59e0b", "DELAY": "#f59e0b"}.get(action, "#6366f1")
            st.markdown(f"""
<div class="decision-card">
  <div style="font-size:0.8rem;font-weight:700;text-transform:uppercase;letter-spacing:0.07em;color:#8fa8cc;margin-bottom:6px">{title}</div>
  <div style="font-size:1.1rem;font-weight:800;color:{action_color};margin-bottom:10px;letter-spacing:0.01em">{action}</div>
  <div style="font-size:0.84rem;color:#c8d6f0;line-height:1.6">{rationale}</div>
</div>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 4: SCENARIOS
# ═══════════════════════════════════════════════════════════════════════════════
with tab4:
    st.markdown("### Scenario Simulator")
    st.caption("Modify levers below to simulate business decisions and compare vs. baseline.")

    with st.form("scenario_form"):
        s1, s2, s3 = st.columns(3)
        with s1:
            rev_mult = st.slider("Revenue Multiplier", 0.5, 2.0, 1.0, 0.05,
                                 help="Simulates price or volume change")
        with s2:
            mkt_mult = st.slider("Marketing Spend ×", 0.2, 3.0, 1.0, 0.1)
        with s3:
            team_mult = st.slider("Team Cost ×", 0.5, 2.0, 1.0, 0.05,
                                  help="Proxy for headcount change")
        label = st.text_input("Scenario Name", "Custom Scenario")
        submitted = st.form_submit_button("▶ Run Scenario")

    if submitted:
        overrides = {}
        if rev_mult != 1.0: overrides["revenue_multiplier"] = rev_mult
        if mkt_mult != 1.0: overrides["marketing_spend_multiplier"] = mkt_mult
        if team_mult != 1.0: overrides["team_cost_multiplier"] = team_mult

        import json
        with st.spinner("Running scenario..."):
            scenario_result = run_cached_scenario_v4(
                df.to_json(date_format='iso'), json.dumps(overrides), label, horizon
            )
        baseline_like = {"financials": financials, "decisions": decisions}
        delta = compare_scenarios(baseline_like, scenario_result)

        st.divider()
        st.markdown(f"#### Scenario vs Baseline: **{label}**")

        sc1, sc2, sc3 = st.columns(3)
        cf_delta = delta.get("avg_projected_cash_flow", {})
        sc1.metric(
            "Avg Projected Cash Flow",
            fmt_inr(cf_delta.get('scenario', 0)),
            f"{cf_delta.get('delta_pct', 0):+.1f}% vs baseline",
        )
        mg_delta = delta.get("avg_projected_margin_pct", {})
        sc2.metric(
            "Avg Margin",
            f"{mg_delta.get('scenario', 0):.1f}%",
            f"{mg_delta.get('delta', 0):+.1f}pp",
        )
        sc3.metric(
            "Risk Score",
            f"{delta.get('risk_score_scenario', '—')} ({delta.get('risk_label_scenario', '—')})",
            f"Baseline: {delta.get('risk_score_baseline', '—')} ({delta.get('risk_label_baseline', '—')})",
        )

        if scenario_result.get("status") == "success":
            sc_proj = scenario_result["financials"]["projected_df"]
            bl_proj = financials["projected_df"]
            fig_sc = go.Figure()
            fig_sc.add_trace(go.Scatter(
                x=bl_proj["month"], y=bl_proj["projected_cash_flow"],
                name="Baseline", line=dict(color="#6366f1", width=2), mode="lines+markers",
            ))
            fig_sc.add_trace(go.Scatter(
                x=sc_proj["month"], y=sc_proj["projected_cash_flow"],
                name=label, line=dict(color="#10b981", width=2, dash="dot"), mode="lines+markers",
            ))
            fig_sc.update_layout(
                **PLOTLY_TEMPLATE["layout"],
                height=320, title="Projected Cash Flow: Baseline vs Scenario",
                yaxis_tickformat=",", yaxis_tickprefix="₹", margin=dict(l=0, r=0, t=40, b=0),
            )
            st.plotly_chart(fig_sc, use_container_width=True)

    st.divider()
    st.markdown("#### Pre-built Scenario Library")
    template_cols = st.columns(3)
    for i, (key, tmpl) in enumerate(SCENARIO_TEMPLATES.items()):
        with template_cols[i % 3]:
            st.markdown(f"""
<div class="decision-card">
  <div style="font-weight:600;color:#e2e8f0;margin-bottom:4px">{tmpl['label']}</div>
  <div style="font-size:0.82rem;color:#94a3b8">{tmpl['description']}</div>
</div>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 5: EXECUTIVE REPORT
# ═══════════════════════════════════════════════════════════════════════════════
with tab5:
    st.markdown("### 📋 Executive Strategy Report")
    st.caption("AI-generated narrative synthesizing all pipeline outputs into board-ready language.")

    c1, c2 = st.columns([1, 2])
    with c1:
        st.markdown("**⚙️ LLM Provider**")
        llm_choice = st.selectbox("Narrative Engine", ["OpenAI GPT-4o", "Gemini Pro"], label_visibility="collapsed")
        llm_map = {"OpenAI GPT-4o": "openai", "Gemini Pro": "gemini"}
        llm_provider = llm_map[llm_choice]

    st.markdown("") # Spacing
    if st.button("🔄 Generate Report", key="gen_report"):
        with st.spinner("Generating executive narrative..."):
            report = generate_full_report(
                decisions=decisions,
                financials=financials,
                forecast_result=forecast,
                llm_provider=llm_provider,
            )
        st.markdown(f"""
<div class="narrative-box">
{report['narrative']}
</div>
""", unsafe_allow_html=True)
        st.caption(f"Provider: {report['llm_provider'].capitalize()} | Words: {report['word_count']}")
    else:
        st.info("Click **Generate Report** to produce the executive narrative for the current data and decisions.")

