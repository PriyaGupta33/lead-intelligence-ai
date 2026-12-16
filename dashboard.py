"""Premium Dark SaaS Streamlit Dashboard for Lead Intelligence AI."""

from __future__ import annotations

import json
import os
from typing import Any
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

from config import (
    ALL_FEATURES,
    API_COST_PER_100_REQUESTS_USD,
    EVALUATION_RESULTS_PATH,
    FALSE_NEGATIVE_COST_USD,
    FALSE_POSITIVE_COST_USD,
    HIGH_POTENTIAL_MIN_SCORE,
    MEDIUM_POTENTIAL_MIN_SCORE,
    METADATA_PATH,
    POSITIVE_CLASS,
    RAW_DATA_PATH,
    VALID_COURSES,
    VALID_FEE_STATUSES,
    VALID_INTEREST_LEVELS,
    VALID_LOCATIONS,
    VALID_SOURCES,
    VALID_YES_NO,
)
from lead_scoring import LeadScorer

st.set_page_config(
    page_title="4ARKS · Lead Intelligence AI",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Design Palette Tokens
BG_DARK = "#060B18"
CARD_BG = "#0C1529"
CARD_BORDER = "#1A2947"
GRID_COLOR = "#16233E"
TEXT_PRIMARY = "#F8FAFC"
TEXT_MUTED = "#7D8FB3"
LIME = "#A3E635"
CYAN = "#22D3EE"
AMBER = "#FBBF24"
CORAL = "#FB7185"
SLATE_BAR = "#334155"

# Premium Dark SaaS CSS
st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;700&display=swap');

    html, body, [class*="css"] {{
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    }}

    .stApp {{
        background:
            radial-gradient(circle at 12% 0%, rgba(34, 211, 238, 0.08), transparent 34%),
            radial-gradient(circle at 88% 4%, rgba(163, 230, 53, 0.06), transparent 32%),
            {BG_DARK};
        color: {TEXT_PRIMARY};
    }}

    .block-container {{
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1420px;
    }}

    /* Sidebar Dark Theme */
    [data-testid="stSidebar"] {{
        background: linear-gradient(180deg, #070D1D 0%, #050914 100%);
        border-right: 1px solid {CARD_BORDER};
    }}
    [data-testid="stSidebar"] .block-container {{
        padding-top: 1.5rem;
    }}

    /* Bordered Streamlit Containers as Dark SaaS Cards */
    [data-testid="stVerticalBlockBorderWrapper"] {{
        background: {CARD_BG};
        border: 1px solid {CARD_BORDER} !important;
        border-radius: 14px !important;
        padding: 0.9rem 1.1rem !important;
        transition: border-color 0.2s ease, box-shadow 0.2s ease;
    }}
    [data-testid="stVerticalBlockBorderWrapper"]:hover {{
        border-color: rgba(34, 211, 238, 0.32) !important;
        box-shadow: 0 12px 30px -14px rgba(0, 0, 0, 0.7);
    }}

    /* Form Container */
    [data-testid="stForm"] {{
        background: {CARD_BG};
        border: 1px solid {CARD_BORDER};
        border-radius: 14px;
        padding: 1.25rem 1.35rem;
    }}

    /* Tabs Navigation */
    .stTabs [data-baseweb="tab-list"] {{
        gap: 0.5rem;
        background: #091122;
        border: 1px solid {CARD_BORDER};
        border-radius: 12px;
        padding: 0.35rem;
        margin-bottom: 1.1rem;
    }}
    .stTabs [data-baseweb="tab"] {{
        height: 40px;
        border-radius: 9px;
        padding: 0 1.15rem;
        color: {TEXT_MUTED};
        font-weight: 600;
        font-size: 0.90rem;
        transition: all 0.18s ease;
    }}
    .stTabs [data-baseweb="tab"]:hover {{
        color: {TEXT_PRIMARY};
        background: rgba(34, 211, 238, 0.08);
    }}
    .stTabs [aria-selected="true"] {{
        background: linear-gradient(135deg, rgba(163, 230, 53, 0.16), rgba(34, 211, 238, 0.14)) !important;
        color: {LIME} !important;
        border: 1px solid rgba(163, 230, 53, 0.35) !important;
    }}
    .stTabs [data-baseweb="tab-highlight"] {{
        display: none;
    }}

    /* Primary Buttons */
    .stButton > button[kind="primary"],
    [data-testid="stFormSubmitButton"] > button {{
        background: linear-gradient(135deg, {LIME} 0%, #84CC16 100%) !important;
        color: #050914 !important;
        font-weight: 700 !important;
        border: none !important;
        border-radius: 10px !important;
        padding: 0.6rem 1.2rem !important;
        letter-spacing: 0.01em;
        transition: transform 0.16s ease, box-shadow 0.16s ease !important;
    }}
    .stButton > button[kind="primary"]:hover,
    [data-testid="stFormSubmitButton"] > button:hover {{
        transform: translateY(-1px);
        box-shadow: 0 8px 22px -6px rgba(163, 230, 53, 0.48) !important;
    }}

    /* Typography Helpers */
    .eyebrow {{
        font-size: 0.70rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.12em;
        color: {CYAN};
        margin-bottom: 0.30rem;
    }}
    .eyebrow-lime {{
        color: {LIME};
    }}
    .hero-title {{
        font-size: 1.95rem;
        font-weight: 800;
        letter-spacing: -0.025em;
        color: {TEXT_PRIMARY};
        margin: 0;
        line-height: 1.15;
    }}
    .hero-sub {{
        font-size: 0.94rem;
        color: {TEXT_MUTED};
        margin-top: 0.35rem;
        margin-bottom: 0;
    }}
    .header-wrap {{
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: flex-end;
        gap: 1rem;
        padding-bottom: 1rem;
        margin-bottom: 0.75rem;
        border-bottom: 1px solid {CARD_BORDER};
    }}
    .pill-row {{
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
    }}
    .top-pill {{
        background: {CARD_BG};
        border: 1px solid {CARD_BORDER};
        border-radius: 999px;
        padding: 0.34rem 0.85rem;
        font-size: 0.76rem;
        font-weight: 600;
        color: #CBD5E1;
    }}
    .top-pill strong {{
        color: {LIME};
    }}
    .top-pill-cyan strong {{
        color: {CYAN};
    }}

    /* KPI Cards */
    .kpi-card {{
        background: linear-gradient(180deg, #0E1830 0%, {CARD_BG} 100%);
        border: 1px solid {CARD_BORDER};
        border-radius: 14px;
        padding: 1.15rem 1.25rem;
        transition: transform 0.18s ease, border-color 0.18s ease, box-shadow 0.18s ease;
        height: 100%;
    }}
    .kpi-card:hover {{
        transform: translateY(-2px);
        border-color: rgba(34, 211, 238, 0.42);
        box-shadow: 0 12px 26px -12px rgba(0, 0, 0, 0.75);
    }}
    .kpi-card.accent-lime {{
        border-top: 2px solid {LIME};
    }}
    .kpi-card.accent-cyan {{
        border-top: 2px solid {CYAN};
    }}
    .kpi-label {{
        font-size: 0.70rem;
        font-weight: 700;
        color: {TEXT_MUTED};
        text-transform: uppercase;
        letter-spacing: 0.10em;
        margin-bottom: 0.45rem;
    }}
    .kpi-value {{
        font-family: 'JetBrains Mono', 'Plus Jakarta Sans', monospace;
        font-size: 2.0rem;
        font-weight: 700;
        color: {TEXT_PRIMARY};
        line-height: 1.1;
        letter-spacing: -0.02em;
    }}
    .kpi-value.lime {{ color: {LIME}; }}
    .kpi-value.cyan {{ color: {CYAN}; }}
    .kpi-sub {{
        font-size: 0.80rem;
        color: #94A3B8;
        margin-top: 0.42rem;
    }}

    /* Badges */
    .badge {{
        display: inline-block;
        padding: 0.24rem 0.75rem;
        border-radius: 999px;
        font-size: 0.74rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
    }}
    .badge-high {{
        background: rgba(163, 230, 53, 0.14);
        color: {LIME};
        border: 1px solid rgba(163, 230, 53, 0.42);
    }}
    .badge-medium {{
        background: rgba(34, 211, 238, 0.13);
        color: {CYAN};
        border: 1px solid rgba(34, 211, 238, 0.40);
    }}
    .badge-low {{
        background: rgba(251, 113, 133, 0.14);
        color: {CORAL};
        border: 1px solid rgba(251, 113, 133, 0.40);
    }}

    /* Lead Inspector & Score Hero */
    .score-hero {{
        background: linear-gradient(180deg, #0F1B36 0%, #0A1224 100%);
        border: 1px solid {CARD_BORDER};
        border-radius: 14px;
        padding: 1.25rem;
        text-align: center;
    }}
    .score-number {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 3.3rem;
        font-weight: 800;
        line-height: 1.0;
        margin: 0.35rem 0;
    }}
    .reason-item {{
        background: #081020;
        border: 1px solid #162442;
        border-radius: 10px;
        padding: 0.72rem 0.95rem;
        margin-bottom: 0.55rem;
        font-size: 0.90rem;
        color: #E2E8F0;
        display: flex;
        align-items: center;
        gap: 0.6rem;
    }}
    .reason-dot-pos {{
        width: 8px;
        height: 8px;
        border-radius: 999px;
        background: {LIME};
        box-shadow: 0 0 8px {LIME};
        flex-shrink: 0;
    }}
    .reason-dot-neg {{
        width: 8px;
        height: 8px;
        border-radius: 999px;
        background: {CORAL};
        box-shadow: 0 0 8px {CORAL};
        flex-shrink: 0;
    }}
    .action-callout {{
        background: linear-gradient(90deg, rgba(34, 211, 238, 0.12) 0%, rgba(163, 230, 53, 0.07) 100%);
        border: 1px solid rgba(34, 211, 238, 0.32);
        border-left: 4px solid {CYAN};
        border-radius: 10px;
        padding: 0.95rem 1.1rem;
        color: {TEXT_PRIMARY};
        font-weight: 600;
        font-size: 0.93rem;
        line-height: 1.45;
    }}

    /* Model Comparison Cards */
    .model-card {{
        background: {CARD_BG};
        border: 1px solid {CARD_BORDER};
        border-radius: 14px;
        padding: 1rem 1.1rem;
        transition: transform 0.18s ease, border-color 0.18s ease;
        height: 100%;
    }}
    .model-card:hover {{
        transform: translateY(-2px);
        border-color: rgba(34, 211, 238, 0.38);
    }}
    .model-card.selected {{
        background: linear-gradient(180deg, rgba(163, 230, 53, 0.08) 0%, {CARD_BG} 65%);
        border: 1px solid rgba(163, 230, 53, 0.45);
    }}
    .model-metric-row {{
        display: flex;
        justify-content: space-between;
        font-size: 0.82rem;
        padding: 0.24rem 0;
        border-bottom: 1px solid rgba(255, 255, 255, 0.04);
        color: #94A3B8;
    }}
    .model-metric-row strong {{
        font-family: 'JetBrains Mono', monospace;
        color: {TEXT_PRIMARY};
    }}

    /* Sidebar Info Box */
    .side-card {{
        background: {CARD_BG};
        border: 1px solid {CARD_BORDER};
        border-radius: 12px;
        padding: 0.9rem 1rem;
        margin-bottom: 0.9rem;
    }}
    .side-kv {{
        display: flex;
        justify-content: space-between;
        font-size: 0.82rem;
        padding: 0.22rem 0;
        color: #94A3B8;
    }}
    .side-kv span:last-child {{
        font-family: 'JetBrains Mono', monospace;
        color: {TEXT_PRIMARY};
        font-weight: 600;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_scorer() -> LeadScorer:
    return LeadScorer()


@st.cache_data
def load_metadata() -> dict[str, Any]:
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_evaluation() -> dict[str, Any]:
    with open(EVALUATION_RESULTS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_scored_enquiries() -> pd.DataFrame:
    df = pd.read_csv(RAW_DATA_PATH)
    scorer = load_scorer()
    probs = scorer.pipeline.predict_proba(df[ALL_FEATURES])[:, 1]
    scores = np.round(probs * 100).astype(int)
    df["lead_score"] = scores
    df["predicted_probability"] = np.round(probs, 4)
    df["potential"] = [LeadScorer.categorize_potential(int(s)) for s in scores]
    df["is_joined"] = (df["outcome"] == POSITIVE_CLASS).astype(int)
    return df


def apply_dark_plotly_theme(fig: go.Figure, height: int = 350, show_legend: bool = True) -> go.Figure:
    """Apply consistent dark navy SaaS styling to all Plotly figures."""
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=height,
        showlegend=show_legend,
        font=dict(
            family="Plus Jakarta Sans, sans-serif",
            color="#CBD5E1",
            size=12,
        ),
        title=dict(
            font=dict(size=14, color=TEXT_PRIMARY, family="Plus Jakarta Sans, sans-serif"),
            x=0.0,
            xanchor="left",
        ),
        legend=dict(
            bgcolor="rgba(12, 21, 41, 0.75)",
            bordercolor=CARD_BORDER,
            borderwidth=1,
            font=dict(size=11, color="#CBD5E1"),
        ),
        margin=dict(l=14, r=18, t=46, b=16),
    )
    fig.update_xaxes(
        gridcolor=GRID_COLOR,
        zerolinecolor=GRID_COLOR,
        tickfont=dict(color=TEXT_MUTED, size=11),
        title_font=dict(color="#94A3B8", size=12),
    )
    fig.update_yaxes(
        gridcolor=GRID_COLOR,
        zerolinecolor=GRID_COLOR,
        tickfont=dict(color=TEXT_MUTED, size=11),
        title_font=dict(color="#94A3B8", size=12),
    )
    return fig


def badge_html(potential: str) -> str:
    cls = {
        "High": "badge-high",
        "Medium": "badge-medium",
        "Low": "badge-low",
    }.get(potential, "badge-medium")
    return f'<span class="badge {cls}">{potential} Potential</span>'


def kpi_card(label: str, value: str, sub: str, accent: str = "") -> None:
    accent_cls = f"accent-{accent}" if accent in ("lime", "cyan") else ""
    val_cls = accent if accent in ("lime", "cyan") else ""
    st.markdown(
        f"""
        <div class="kpi-card {accent_cls}">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value {val_cls}">{value}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_reasons(reasons: list[str]) -> None:
    for r in reasons:
        is_neg = "(-" in r or "not yet" in r.lower() or "not attended" in r.lower() or "lowered" in r.lower() or "reduced" in r.lower() or "weighed down" in r.lower()
        dot_cls = "reason-dot-neg" if is_neg else "reason-dot-pos"
        st.markdown(
            f'<div class="reason-item"><span class="{dot_cls}"></span><span>{r}</span></div>',
            unsafe_allow_html=True,
        )


def main() -> None:
    scorer = load_scorer()
    metadata = load_metadata()
    eval_data = load_evaluation()
    df = load_scored_enquiries()

    # =========================================================================
    # SIDEBAR (Dark SaaS Control Rail)
    # =========================================================================
    with st.sidebar:
        st.markdown('<div class="eyebrow eyebrow-lime">4ARKS PLATFORM</div>', unsafe_allow_html=True)
        st.markdown("### Lead Intelligence AI")
        st.caption("Admissions Conversion Engine")

        st.markdown(
            f"""
            <div class="side-card">
                <div class="eyebrow">Active Production Model</div>
                <div style="font-size:1.05rem;font-weight:700;color:{LIME};margin-bottom:0.55rem;">
                    {metadata['best_model_name']}
                </div>
                <div class="side-kv"><span>CV Threshold</span><span>{metadata['best_threshold']:.2f}</span></div>
                <div class="side-kv"><span>High Tier</span><span>≥ {HIGH_POTENTIAL_MIN_SCORE}</span></div>
                <div class="side-kv"><span>Medium Tier</span><span>{MEDIUM_POTENTIAL_MIN_SCORE}–{HIGH_POTENTIAL_MIN_SCORE - 1}</span></div>
                <div class="side-kv"><span>Low Tier</span><span>&lt; {MEDIUM_POTENTIAL_MIN_SCORE}</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        api_url = os.getenv("API_BASE_URL", "http://127.0.0.1:5000")
        st.markdown('<div class="eyebrow">Inference Mode</div>', unsafe_allow_html=True)
        use_api = st.toggle("Route New Leads via Flask API", value=False)
        if use_api:
            st.caption(f"Endpoint: `{api_url}/score`")
        else:
            st.caption("Mode: Local `LeadScorer` Engine")

        st.divider()
        st.markdown('<div class="eyebrow">Data Governance</div>', unsafe_allow_html=True)
        st.caption(
            "100% synthetic dataset (`2,000` enquiries, `seed=42`). "
            "No real student records or PII."
        )

    # =========================================================================
    # TOP HEADER
    # =========================================================================
    st.markdown(
        f"""
        <div class="header-wrap">
            <div>
                <div class="eyebrow">4ARKS AI/ML ENGINEERING · CONVERSION INTELLIGENCE</div>
                <h1 class="hero-title">Lead Scoring &amp; Admissions Command Center</h1>
                <p class="hero-sub">
                    Calibrated 0–100 conversion scores, perturbation-based explainability, and counsellor next-best actions.
                </p>
            </div>
            <div class="pill-row">
                <div class="top-pill">Model: <strong>{metadata['best_model_name']}</strong></div>
                <div class="top-pill top-pill-cyan">Test ROC-AUC: <strong>{eval_data['models'][metadata['best_model_name']]['roc_auc']:.4f}</strong></div>
                <div class="top-pill">Cohort: <strong>{len(df):,} Leads</strong></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_overview, tab_explorer, tab_score, tab_perf = st.tabs(
        [
            "Overview",
            "Lead Explorer",
            "Score a New Lead",
            "Model Performance",
        ]
    )

    # =========================================================================
    # TAB 1: OVERVIEW
    # =========================================================================
    with tab_overview:
        total_enq = len(df)
        joined_enq = int(df["is_joined"].sum())
        conv_rate = joined_enq / total_enq * 100.0
        high_pot_cnt = int((df["potential"] == "High").sum())
        high_pot_pct = high_pot_cnt / total_enq * 100.0

        st.markdown('<div class="eyebrow">Pipeline Snapshot</div>', unsafe_allow_html=True)
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            kpi_card("Total Enquiries", f"{total_enq:,}", "Synthetic cohort (seed=42)", accent="cyan")
        with c2:
            kpi_card("Joined Enquiries", f"{joined_enq:,}", f"{total_enq - joined_enq:,} Not Joined", accent="lime")
        with c3:
            kpi_card("Conversion Rate", f"{conv_rate:.1f}%", "Overall realized admission yield", accent="cyan")
        with c4:
            kpi_card(
                "High-Potential Leads",
                f"{high_pot_cnt:,}",
                f"{high_pot_pct:.1f}% of pipeline (score ≥ {HIGH_POTENTIAL_MIN_SCORE})",
                accent="lime",
            )

        st.markdown("")
        col_left, col_right = st.columns([1.3, 1.0])

        with col_left:
            with st.container(border=True):
                st.markdown('<div class="eyebrow">Score Calibration & Separation</div>', unsafe_allow_html=True)
                fig_hist = px.histogram(
                    df,
                    x="lead_score",
                    color="outcome",
                    nbins=25,
                    barmode="overlay",
                    color_discrete_map={"Joined": LIME, "Not Joined": SLATE_BAR},
                    title="Lead Score Distribution by Actual Outcome",
                    labels={"lead_score": "Predicted Lead Score (0–100)", "count": "Enquiries"},
                )
                fig_hist.update_traces(opacity=0.82)
                fig_hist.add_vline(
                    x=MEDIUM_POTENTIAL_MIN_SCORE,
                    line_dash="dash",
                    line_color=CYAN,
                    annotation_text="Medium (35)",
                    annotation_font_color=CYAN,
                )
                fig_hist.add_vline(
                    x=HIGH_POTENTIAL_MIN_SCORE,
                    line_dash="dash",
                    line_color=LIME,
                    annotation_text="High (65)",
                    annotation_font_color=LIME,
                )
                apply_dark_plotly_theme(fig_hist, height=350)
                st.plotly_chart(fig_hist, use_container_width=True)

        with col_right:
            with st.container(border=True):
                st.markdown('<div class="eyebrow">Triage Tiers</div>', unsafe_allow_html=True)
                tier_counts = (
                    df["potential"]
                    .value_counts()
                    .reindex(["High", "Medium", "Low"], fill_value=0)
                    .reset_index()
                )
                tier_counts.columns = ["Potential", "Count"]
                tier_conv = (
                    df.groupby("potential")["is_joined"]
                    .mean()
                    .mul(100)
                    .round(1)
                    .reindex(["High", "Medium", "Low"])
                    .reset_index()
                )
                tier_summary = tier_counts.merge(tier_conv, left_on="Potential", right_on="potential")

                fig_tier = px.bar(
                    tier_summary,
                    x="Potential",
                    y="Count",
                    color="Potential",
                    text=tier_summary["is_joined"].map(lambda x: f"{x:.1f}% conv"),
                    color_discrete_map={"High": LIME, "Medium": CYAN, "Low": CORAL},
                    title="Lead Volume & Realized Conversion by Tier",
                )
                fig_tier.update_traces(textposition="outside", textfont_color=TEXT_PRIMARY)
                apply_dark_plotly_theme(fig_tier, height=350, show_legend=False)
                fig_tier.update_yaxes(range=[0, tier_summary["Count"].max() * 1.18])
                st.plotly_chart(fig_tier, use_container_width=True)

        col_c, col_s = st.columns(2)
        with col_c:
            with st.container(border=True):
                st.markdown('<div class="eyebrow">Program Demand</div>', unsafe_allow_html=True)
                course_stats = (
                    df.groupby("course", dropna=False)
                    .agg(enquiries=("enquiry_id", "count"), conv_rate=("is_joined", "mean"))
                    .reset_index()
                )
                course_stats["conv_pct"] = (course_stats["conv_rate"] * 100).round(1)
                course_stats = course_stats.sort_values("conv_pct", ascending=True)
                fig_course = px.bar(
                    course_stats,
                    x="conv_pct",
                    y="course",
                    orientation="h",
                    text="conv_pct",
                    hover_data=["enquiries"],
                    title="Conversion Rate by Course (%)",
                    labels={"conv_pct": "Conversion Rate (%)", "course": ""},
                )
                fig_course.update_traces(
                    marker_color=CYAN,
                    texttemplate="%{text:.1f}%",
                    textposition="outside",
                    textfont_color=TEXT_PRIMARY,
                )
                apply_dark_plotly_theme(fig_course, height=330, show_legend=False)
                fig_course.update_xaxes(range=[0, course_stats["conv_pct"].max() * 1.22])
                st.plotly_chart(fig_course, use_container_width=True)

        with col_s:
            with st.container(border=True):
                st.markdown('<div class="eyebrow eyebrow-lime">Channel Yield</div>', unsafe_allow_html=True)
                source_stats = (
                    df.groupby("source", dropna=False)
                    .agg(enquiries=("enquiry_id", "count"), conv_rate=("is_joined", "mean"))
                    .reset_index()
                )
                source_stats["conv_pct"] = (source_stats["conv_rate"] * 100).round(1)
                source_stats = source_stats.sort_values("conv_pct", ascending=True)
                fig_source = px.bar(
                    source_stats,
                    x="conv_pct",
                    y="source",
                    orientation="h",
                    text="conv_pct",
                    hover_data=["enquiries"],
                    title="Conversion Rate by Acquisition Source (%)",
                    labels={"conv_pct": "Conversion Rate (%)", "source": ""},
                )
                fig_source.update_traces(
                    marker_color=LIME,
                    texttemplate="%{text:.1f}%",
                    textposition="outside",
                    textfont_color=TEXT_PRIMARY,
                )
                apply_dark_plotly_theme(fig_source, height=330, show_legend=False)
                fig_source.update_xaxes(range=[0, source_stats["conv_pct"].max() * 1.22])
                st.plotly_chart(fig_source, use_container_width=True)

    # =========================================================================
    # TAB 2: LEAD EXPLORER
    # =========================================================================
    with tab_explorer:
        with st.container(border=True):
            st.markdown('<div class="eyebrow">Search & Segment Filters</div>', unsafe_allow_html=True)
            f1, f2, f3, f4, f5 = st.columns([1.3, 1.0, 1.0, 1.0, 1.1])
            with f1:
                search_q = st.text_input("Search ID or Location", placeholder="e.g. ENQ-0042 or Kota")
            with f2:
                sel_courses = st.multiselect("Course", sorted(df["course"].dropna().unique().tolist()))
            with f3:
                sel_sources = st.multiselect("Source", sorted(df["source"].dropna().unique().tolist()))
            with f4:
                sel_potentials = st.multiselect("Potential", ["High", "Medium", "Low"])
            with f5:
                sort_opt = st.selectbox(
                    "Sort By",
                    [
                        "Lead Score (High → Low)",
                        "Lead Score (Low → High)",
                        "Response Time (Fastest)",
                        "Enquiry Age (Newest)",
                    ],
                )
            score_range = st.slider("Lead Score Range", 0, 100, (0, 100))

        filtered = df.copy()
        if search_q.strip():
            q = search_q.strip().lower()
            filtered = filtered[
                filtered["enquiry_id"].str.lower().str.contains(q, na=False)
                | filtered["location"].fillna("").str.lower().str.contains(q, na=False)
            ]
        if sel_courses:
            filtered = filtered[filtered["course"].isin(sel_courses)]
        if sel_sources:
            filtered = filtered[filtered["source"].isin(sel_sources)]
        if sel_potentials:
            filtered = filtered[filtered["potential"].isin(sel_potentials)]
        filtered = filtered[
            (filtered["lead_score"] >= score_range[0]) & (filtered["lead_score"] <= score_range[1])
        ]

        if sort_opt == "Lead Score (High → Low)":
            filtered = filtered.sort_values("lead_score", ascending=False)
        elif sort_opt == "Lead Score (Low → High)":
            filtered = filtered.sort_values("lead_score", ascending=True)
        elif sort_opt == "Response Time (Fastest)":
            filtered = filtered.sort_values("response_time_hours", ascending=True)
        else:
            filtered = filtered.sort_values("enquiry_age_days", ascending=True)

        with st.container(border=True):
            st.markdown(
                f'<div class="eyebrow">Matching Pipeline · {len(filtered):,} of {len(df):,} Enquiries</div>',
                unsafe_allow_html=True,
            )
            display_cols = [
                "enquiry_id",
                "course",
                "source",
                "location",
                "response_time_hours",
                "follow_ups",
                "counselling_attended",
                "demo_class_attended",
                "fee_discussion_status",
                "lead_score",
                "potential",
                "outcome",
            ]
            st.dataframe(
                filtered[display_cols].head(250),
                use_container_width=True,
                hide_index=True,
                height=310,
            )

        if len(filtered) > 0:
            st.markdown("")
            selected_id = st.selectbox(
                "Inspect Enquiry Intelligence",
                options=filtered["enquiry_id"].head(200).tolist(),
            )
            row = filtered[filtered["enquiry_id"] == selected_id].iloc[0]
            payload = {
                feat: (None if pd.isna(row[feat]) else row[feat])
                for feat in ALL_FEATURES
            }
            for k in ("follow_ups", "enquiry_age_days"):
                if payload[k] is not None:
                    payload[k] = int(payload[k])
            if payload["response_time_hours"] is not None:
                payload["response_time_hours"] = float(payload["response_time_hours"])

            detail_res = scorer.score_enquiry(payload)
            score_color = (
                LIME if detail_res["potential"] == "High"
                else CYAN if detail_res["potential"] == "Medium"
                else CORAL
            )

            d1, d2 = st.columns([0.95, 1.35])
            with d1:
                with st.container(border=True):
                    st.markdown('<div class="eyebrow">Lead Profile</div>', unsafe_allow_html=True)
                    st.markdown(
                        f"""
                        <div class="score-hero" style="margin-bottom:0.85rem;">
                            <div style="font-size:0.85rem;color:{TEXT_MUTED};font-weight:600;">{selected_id}</div>
                            <div class="score-number" style="color:{score_color};">{detail_res['lead_score']}<span style="font-size:1.15rem;color:{TEXT_MUTED};"> / 100</span></div>
                            <div style="margin-top:0.35rem;">{badge_html(detail_res['potential'])}</div>
                            <div style="font-size:0.78rem;color:{TEXT_MUTED};margin-top:0.55rem;">Actual Outcome: <strong style="color:{TEXT_PRIMARY};">{row['outcome']}</strong></div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    st.markdown(
                        f"""
                        <div class="side-kv"><span>Course</span><span>{row['course']}</span></div>
                        <div class="side-kv"><span>Source</span><span>{row['source']}</span></div>
                        <div class="side-kv"><span>Location</span><span>{row['location'] if pd.notna(row['location']) else 'Missing'}</span></div>
                        <div class="side-kv"><span>Response Time</span><span>{f"{row['response_time_hours']} hrs" if pd.notna(row['response_time_hours']) else 'Missing'}</span></div>
                        <div class="side-kv"><span>Follow-Ups</span><span>{int(row['follow_ups'])}</span></div>
                        <div class="side-kv"><span>Enquiry Age</span><span>{int(row['enquiry_age_days'])} days</span></div>
                        <div class="side-kv"><span>Counselling / Demo</span><span>{row['counselling_attended']} / {row['demo_class_attended']}</span></div>
                        <div class="side-kv"><span>Fee Discussion</span><span>{row['fee_discussion_status'] if pd.notna(row['fee_discussion_status']) else 'Missing'}</span></div>
                        """,
                        unsafe_allow_html=True,
                    )

            with d2:
                with st.container(border=True):
                    st.markdown('<div class="eyebrow eyebrow-lime">Top 3 Model-Driven Reasons</div>', unsafe_allow_html=True)
                    render_reasons(detail_res["reasons"])
                    st.markdown('<div class="eyebrow" style="margin-top:1rem;">Recommended Next Action</div>', unsafe_allow_html=True)
                    st.markdown(
                        f'<div class="action-callout">{detail_res["recommended_action"]}</div>',
                        unsafe_allow_html=True,
                    )
        else:
            st.warning("No leads match the selected filters.")

    # =========================================================================
    # TAB 3: SCORE A NEW LEAD
    # =========================================================================
    with tab_score:
        st.markdown('<div class="eyebrow">Real-Time Scoring & Counterfactual Simulator</div>', unsafe_allow_html=True)
        with st.form("score_lead_form"):
            col1, col2, col3 = st.columns(3)
            with col1:
                course = st.selectbox("Course *", VALID_COURSES + ["Other / Custom"])
                custom_course = st.text_input("Custom Course (if Other)", value="Data Science Bootcamp") if course == "Other / Custom" else ""
                source = st.selectbox("Acquisition Source *", VALID_SOURCES + ["Other / Custom"])
                custom_source = st.text_input("Custom Source (if Other)", value="LinkedIn") if source == "Other / Custom" else ""
                location_opt = st.selectbox("Location (Optional)", ["(Missing / Unknown)"] + VALID_LOCATIONS)

            with col2:
                omit_resp = st.checkbox("Simulate missing response time", value=False)
                response_time = st.number_input("Response Time (hours)", min_value=0.0, max_value=720.0, value=2.5, step=0.5, disabled=omit_resp)
                follow_ups = st.number_input("Follow-Ups", min_value=0, max_value=50, value=2, step=1)
                enquiry_age = st.number_input("Enquiry Age (days)", min_value=0, max_value=365, value=5, step=1)

            with col3:
                interest = st.selectbox("Student Interest Level", ["(Missing)"] + VALID_INTEREST_LEVELS, index=3)
                counselling = st.selectbox("Counselling Attended", VALID_YES_NO, index=0)
                demo = st.selectbox("Demo Class Attended", VALID_YES_NO, index=0)
                fee_status = st.selectbox("Fee Discussion Status", ["(Missing)"] + VALID_FEE_STATUSES, index=2)

            submitted = st.form_submit_button(
                "Score Lead & Run What-If Analysis",
                type="primary",
                use_container_width=True,
            )

        if submitted:
            payload: dict[str, Any] = {
                "course": custom_course.strip() if course == "Other / Custom" else course,
                "source": custom_source.strip() if source == "Other / Custom" else source,
                "location": None if location_opt == "(Missing / Unknown)" else location_opt,
                "response_time_hours": None if omit_resp else float(response_time),
                "follow_ups": int(follow_ups),
                "enquiry_age_days": int(enquiry_age),
                "student_interest_level": None if interest == "(Missing)" else interest,
                "counselling_attended": counselling,
                "demo_class_attended": demo,
                "fee_discussion_status": None if fee_status == "(Missing)" else fee_status,
            }

            result = None
            what_if = None
            if use_api:
                try:
                    resp = requests.post(
                        f"{api_url}/score?include_what_if=true",
                        json=payload,
                        timeout=5,
                    )
                    if resp.status_code == 200:
                        result = resp.json()
                        what_if = result.pop("what_if", None)
                        st.success("Scored via live Flask API (`/score`).")
                    else:
                        st.error(f"API Error ({resp.status_code}): {resp.json()}")
                except requests.RequestException as exc:
                    st.warning(f"Flask API unreachable ({exc}). Falling back to local scoring engine.")

            if result is None:
                result = scorer.score_enquiry(payload)
                what_if = scorer.what_if_analysis(payload)

            if result.get("warnings"):
                for w in result["warnings"]:
                    st.info(w)

            gauge_color = (
                LIME if result["potential"] == "High"
                else CYAN if result["potential"] == "Medium"
                else CORAL
            )

            r_left, r_right = st.columns([0.95, 1.35])
            with r_left:
                with st.container(border=True):
                    st.markdown('<div class="eyebrow">Conversion Score</div>', unsafe_allow_html=True)
                    fig_gauge = go.Figure(
                        go.Indicator(
                            mode="gauge+number",
                            value=result["lead_score"],
                            number={"suffix": "", "font": {"size": 52, "color": gauge_color, "family": "JetBrains Mono"}},
                            gauge={
                                "axis": {"range": [0, 100], "tickcolor": TEXT_MUTED, "tickfont": {"color": TEXT_MUTED}},
                                "bar": {"color": gauge_color, "thickness": 0.32},
                                "bgcolor": "#070D1D",
                                "borderwidth": 1,
                                "bordercolor": CARD_BORDER,
                                "steps": [
                                    {"range": [0, 35], "color": "rgba(251, 113, 133, 0.14)"},
                                    {"range": [35, 65], "color": "rgba(34, 211, 238, 0.14)"},
                                    {"range": [65, 100], "color": "rgba(163, 230, 53, 0.14)"},
                                ],
                            },
                        )
                    )
                    apply_dark_plotly_theme(fig_gauge, height=240, show_legend=False)
                    fig_gauge.update_layout(margin=dict(l=20, r=20, t=20, b=10))
                    st.plotly_chart(fig_gauge, use_container_width=True)
                    st.markdown(
                        f"""
                        <div style="text-align:center;margin-top:-0.4rem;">
                            {badge_html(result['potential'])}
                            <div style="font-size:0.80rem;color:{TEXT_MUTED};margin-top:0.55rem;">
                                Prob: <strong style="color:{TEXT_PRIMARY};">{result['predicted_probability']:.4f}</strong> ·
                                Label (@ {result['threshold_used']:.2f}): <strong style="color:{LIME if result['predicted_label']=='Joined' else CORAL};">{result['predicted_label']}</strong>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

            with r_right:
                with st.container(border=True):
                    st.markdown('<div class="eyebrow eyebrow-lime">Top 3 Model-Driven Reasons</div>', unsafe_allow_html=True)
                    render_reasons(result["reasons"])
                    st.markdown('<div class="eyebrow" style="margin-top:1rem;">Recommended Counsellor Action</div>', unsafe_allow_html=True)
                    st.markdown(
                        f'<div class="action-callout">{result["recommended_action"]}</div>',
                        unsafe_allow_html=True,
                    )

            if what_if:
                st.markdown("")
                st.markdown('<div class="eyebrow">What-If Sensitivity Analysis</div>', unsafe_allow_html=True)
                st.info(what_if["disclaimer"])

                w1, w2 = st.columns(2)
                with w1:
                    with st.container(border=True):
                        rt_df = pd.DataFrame(what_if["response_time_what_if"])
                        fig_rt = px.line(
                            rt_df,
                            x="response_time_hours",
                            y="lead_score",
                            markers=True,
                            title="Simulated Score vs. Response Time (Hours)",
                            labels={"response_time_hours": "Response Time (hrs)", "lead_score": "Lead Score"},
                        )
                        fig_rt.update_traces(line=dict(color=CYAN, width=3), marker=dict(size=8, color=LIME))
                        apply_dark_plotly_theme(fig_rt, height=290, show_legend=False)
                        fig_rt.update_yaxes(range=[0, 105])
                        st.plotly_chart(fig_rt, use_container_width=True)

                with w2:
                    with st.container(border=True):
                        fu_df = pd.DataFrame(what_if["follow_ups_what_if"])
                        fig_fu = px.bar(
                            fu_df,
                            x="follow_ups",
                            y="lead_score",
                            text="lead_score",
                            title="Simulated Score vs. Follow-Up Count",
                            labels={"follow_ups": "Follow-Ups", "lead_score": "Lead Score"},
                        )
                        fig_fu.update_traces(marker_color=LIME, textposition="outside", textfont_color=TEXT_PRIMARY)
                        apply_dark_plotly_theme(fig_fu, height=290, show_legend=False)
                        fig_fu.update_yaxes(range=[0, 108])
                        st.plotly_chart(fig_fu, use_container_width=True)

    # =========================================================================
    # TAB 4: MODEL PERFORMANCE
    # =========================================================================
    with tab_perf:
        st.markdown('<div class="eyebrow">Untouched Test-Set Evaluation (n=400)</div>', unsafe_allow_html=True)

        # Model Comparison Cards
        model_cols = st.columns(4)
        for idx, (m_name, m) in enumerate(eval_data["models"].items()):
            is_best = m_name == eval_data["best_model_name"]
            card_cls = "model-card selected" if is_best else "model-card"
            tag_html = (
                f'<span class="badge badge-high" style="font-size:0.65rem;padding:0.16rem 0.55rem;">Selected</span>'
                if is_best
                else f'<span style="font-size:0.72rem;color:{TEXT_MUTED};">Thresh {m["threshold"]:.2f}</span>'
            )
            with model_cols[idx]:
                st.markdown(
                    f"""
                    <div class="{card_cls}">
                        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.55rem;">
                            <span style="font-weight:700;font-size:0.95rem;color:{TEXT_PRIMARY};">{m_name}</span>
                            {tag_html}
                        </div>
                        <div class="model-metric-row"><span>ROC-AUC</span><strong style="color:{LIME if is_best else CYAN};">{m['roc_auc']:.4f}</strong></div>
                        <div class="model-metric-row"><span>PR-AUC</span><strong>{m['pr_auc']:.4f}</strong></div>
                        <div class="model-metric-row"><span>F1-Score</span><strong>{m['f1']:.4f}</strong></div>
                        <div class="model-metric-row"><span>Recall</span><strong>{m['recall']:.4f}</strong></div>
                        <div class="model-metric-row"><span>Accuracy</span><strong>{m['accuracy']:.4f}</strong></div>
                        <div class="model-metric-row" style="border-bottom:none;"><span>Cost / 100</span><strong style="color:{LIME if is_best else TEXT_PRIMARY};">${m['business_cost']['total_misclassification_cost_per_100_usd']:.0f}</strong></div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        st.markdown("")
        with st.container(border=True):
            st.markdown('<div class="eyebrow">Full Benchmark vs. Majority-Class Baseline</div>', unsafe_allow_html=True)
            rows = []
            b = eval_data["majority_baseline"]
            rows.append(
                {
                    "Model": "Majority-Class Baseline",
                    "Threshold": "N/A",
                    "Accuracy": b["accuracy"],
                    "Precision": b["precision"],
                    "Recall": b["recall"],
                    "F1-Score": b["f1"],
                    "ROC-AUC": b["roc_auc"],
                    "PR-AUC": b["pr_auc"],
                    "Brier Score": b["brier_score"],
                    "Misclass Cost / 100 ($)": b["business_cost"]["total_misclassification_cost_per_100_usd"],
                }
            )
            for m_name, m in eval_data["models"].items():
                label = f"{m_name} ★" if m_name == eval_data["best_model_name"] else m_name
                rows.append(
                    {
                        "Model": label,
                        "Threshold": f"{m['threshold']:.2f}",
                        "Accuracy": m["accuracy"],
                        "Precision": m["precision"],
                        "Recall": m["recall"],
                        "F1-Score": m["f1"],
                        "ROC-AUC": m["roc_auc"],
                        "PR-AUC": m["pr_auc"],
                        "Brier Score": m["brier_score"],
                        "Misclass Cost / 100 ($)": m["business_cost"]["total_misclassification_cost_per_100_usd"],
                    }
                )
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        curve_colors = {
            eval_data["best_model_name"]: LIME,
            "Logistic Regression": CYAN,
            "Gradient Boosting": AMBER,
            "Decision Tree": "#818CF8",
        }

        p1, p2 = st.columns(2)
        with p1:
            with st.container(border=True):
                st.markdown('<div class="eyebrow">Discrimination</div>', unsafe_allow_html=True)
                fig_roc = go.Figure()
                for m_name, curve in eval_data["roc_curves"].items():
                    auc_val = eval_data["models"][m_name]["roc_auc"]
                    is_best = m_name == eval_data["best_model_name"]
                    fig_roc.add_trace(
                        go.Scatter(
                            x=curve["fpr"],
                            y=curve["tpr"],
                            mode="lines",
                            line=dict(color=curve_colors.get(m_name, CYAN), width=3 if is_best else 2),
                            name=f"{m_name} ({auc_val:.3f})",
                        )
                    )
                fig_roc.add_trace(
                    go.Scatter(
                        x=[0, 1],
                        y=[0, 1],
                        mode="lines",
                        line=dict(dash="dash", color=SLATE_BAR, width=1.5),
                        name="Random (0.500)",
                    )
                )
                fig_roc.update_layout(
                    title="Test-Set ROC Curves",
                    xaxis_title="False Positive Rate",
                    yaxis_title="True Positive Rate",
                )
                apply_dark_plotly_theme(fig_roc, height=360)
                st.plotly_chart(fig_roc, use_container_width=True)

        with p2:
            with st.container(border=True):
                st.markdown('<div class="eyebrow">Imbalance Precision</div>', unsafe_allow_html=True)
                fig_pr = go.Figure()
                for m_name, curve in eval_data["pr_curves"].items():
                    pr_val = eval_data["models"][m_name]["pr_auc"]
                    is_best = m_name == eval_data["best_model_name"]
                    fig_pr.add_trace(
                        go.Scatter(
                            x=curve["recall"],
                            y=curve["precision"],
                            mode="lines",
                            line=dict(color=curve_colors.get(m_name, CYAN), width=3 if is_best else 2),
                            name=f"{m_name} ({pr_val:.3f})",
                        )
                    )
                fig_pr.add_hline(
                    y=eval_data["test_positive_rate"],
                    line_dash="dash",
                    line_color=SLATE_BAR,
                    annotation_text=f"Baseline ({eval_data['test_positive_rate']:.3f})",
                    annotation_font_color=TEXT_MUTED,
                )
                fig_pr.update_layout(
                    title="Test-Set Precision-Recall Curves",
                    xaxis_title="Recall",
                    yaxis_title="Precision",
                )
                apply_dark_plotly_theme(fig_pr, height=360)
                st.plotly_chart(fig_pr, use_container_width=True)

        p3, p4 = st.columns([0.95, 1.15])
        with p3:
            with st.container(border=True):
                st.markdown('<div class="eyebrow">Error Breakdown</div>', unsafe_allow_html=True)
                cm_model = st.selectbox(
                    "Confusion Matrix Model",
                    options=list(eval_data["models"].keys()),
                    index=list(eval_data["models"].keys()).index(eval_data["best_model_name"]),
                )
                cm = eval_data["models"][cm_model]["confusion_matrix"]
                z = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
                fig_cm = px.imshow(
                    z,
                    x=["Pred: Not Joined", "Pred: Joined"],
                    y=["Actual: Not Joined", "Actual: Joined"],
                    text_auto=True,
                    color_continuous_scale=[[0.0, "#0A1326"], [0.5, "#0E7490"], [1.0, LIME]],
                    title=f"Confusion Matrix — {cm_model}",
                )
                fig_cm.update_traces(textfont=dict(size=16, color=TEXT_PRIMARY))
                apply_dark_plotly_theme(fig_cm, height=330, show_legend=False)
                fig_cm.update_layout(coloraxis_showscale=False)
                st.plotly_chart(fig_cm, use_container_width=True)

        with p4:
            with st.container(border=True):
                st.markdown('<div class="eyebrow eyebrow-lime">Global Drivers</div>', unsafe_allow_html=True)
                fi_df = pd.DataFrame(eval_data["feature_importance"]).sort_values(
                    "importance_mean", ascending=True
                )
                fig_fi = px.bar(
                    fi_df,
                    x="importance_mean",
                    y="feature",
                    orientation="h",
                    error_x="importance_std",
                    title=f"Permutation Feature Importance (PR-AUC Drop) — {eval_data['best_model_name']}",
                    labels={"importance_mean": "Mean Drop in PR-AUC", "feature": ""},
                )
                fig_fi.update_traces(marker_color=LIME, error_x=dict(color=CYAN, thickness=1.5))
                apply_dark_plotly_theme(fig_fi, height=395, show_legend=False)
                st.plotly_chart(fig_fi, use_container_width=True)

        st.markdown("")
        st.markdown('<div class="eyebrow">Business & Prediction Cost (Per 100 Requests)</div>', unsafe_allow_html=True)
        best_cost = eval_data["models"][eval_data["best_model_name"]]["business_cost"]
        base_cost = eval_data["majority_baseline"]["business_cost"]
        savings = round(
            base_cost["total_misclassification_cost_per_100_usd"]
            - best_cost["total_misclassification_cost_per_100_usd"],
            2,
        )

        bc1, bc2, bc3 = st.columns(3)
        with bc1:
            kpi_card(
                "Monetary API Cost / 100 Req",
                f"${API_COST_PER_100_REQUESTS_USD:.2f}",
                f"Local inference ({eval_data['latency_benchmark']['batch_100_requests_ms']} ms batch); hosting & electricity excluded",
                accent="cyan",
            )
        with bc2:
            kpi_card(
                f"{eval_data['best_model_name']} Misclass Cost / 100",
                f"${best_cost['total_misclassification_cost_per_100_usd']:.2f}",
                f"FP=${best_cost['fp_cost_per_100_usd']:.2f} (@ ${FALSE_POSITIVE_COST_USD:.0f}/FP) · FN=${best_cost['fn_cost_per_100_usd']:.2f} (@ ${FALSE_NEGATIVE_COST_USD:.0f}/FN)",
                accent="cyan",
            )
        with bc3:
            kpi_card(
                "Net Savings vs Baseline / 100",
                f"${savings:.2f}",
                f"Majority baseline misclass cost: ${base_cost['total_misclassification_cost_per_100_usd']:.2f} / 100 req",
                accent="lime",
            )


if __name__ == "__main__":
    main()
