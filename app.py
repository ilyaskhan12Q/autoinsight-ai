"""
AutoInsight AI — Main Streamlit Application  (v3.1)
Full platform: light/dark · Plotly charts · SHAP · hyperparameter tuning ·
class-imbalance handling · learning curves · model export · improved report
"""
from __future__ import annotations
import sys, os
ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import warnings; warnings.filterwarnings("ignore")
import io, time, zipfile
from typing import Optional

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from config.settings import APP_ICON, APP_SUBTITLE, APP_TITLE, SCALER_TYPE
from src.ai_insights import AIInsightsGenerator, GEMINI_MODEL
from src.data_loader import DataLoader
from src.eda import EDAAnalyzer
from src.model_trainer import ModelTrainer, export_model_bytes
from src.preprocessor import Preprocessor
from src.reporter import build_html_report, df_to_csv_bytes
from src.visualizer import (
    confusion_matrix_chart, cv_score_chart, feature_importance_chart,
    feature_importance_png, learning_curve_chart, model_comparison_chart,
    model_comparison_png, residual_plot, shap_summary_chart, compute_shap,
)

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(page_title="AutoInsight AI", page_icon="🔬",
                   layout="wide", initial_sidebar_state="expanded")

# ═══════════════════════════════════════════════════════════════════════════════
# THEME ENGINE
# ═══════════════════════════════════════════════════════════════════════════════

DARK = {
    "--bg":"#07101E","--surface":"#0C1929","--surface2":"#101F33",
    "--surface3":"#162843","--border":"#1B3050","--border2":"#243D5A",
    "--accent":"#00C9A7","--accent2":"#38BDF8","--accent3":"#A78BFA",
    "--danger":"#F87171","--warning":"#FBBF24","--success":"#34D399",
    "--text":"#E2E8F0","--text2":"#94A3B8","--text3":"#475569",
    "--text-inv":"#07101E","--shadow":"0 4px 24px rgba(0,0,0,0.35)",
}
LIGHT = {
    "--bg":"#F0F4F8","--surface":"#FFFFFF","--surface2":"#F8FAFC",
    "--surface3":"#EFF6FF","--border":"#E2E8F0","--border2":"#CBD5E1",
    "--accent":"#0891B2","--accent2":"#3B82F6","--accent3":"#7C3AED",
    "--danger":"#DC2626","--warning":"#D97706","--success":"#059669",
    "--text":"#0F172A","--text2":"#475569","--text3":"#94A3B8",
    "--text-inv":"#FFFFFF","--shadow":"0 2px 12px rgba(15,23,42,0.08)",
}

def inject_theme(dark: bool):
    p = DARK if dark else LIGHT
    root = "\n".join(f"    {k}: {v};" for k,v in p.items())
    st.markdown(f"""<style>
@import url('https://fonts.googleapis.com/css2?family=Nunito:wght@300;400;500;600;700;800&family=Familjen+Grotesk:wght@400;500;600;700&family=JetBrains+Mono:wght@300;400;500&display=swap');
:root {{{root}}}
*,*::before,*::after{{box-sizing:border-box;}}
html,body,[data-testid="stAppViewContainer"],[data-testid="stMain"],section.main{{
    background:var(--bg)!important;color:var(--text)!important;
    font-family:'Nunito',sans-serif!important;}}
.block-container{{padding:1.8rem 2.8rem!important;max-width:1380px!important;}}
h1,h2,h3{{font-family:'Familjen Grotesk',sans-serif!important;color:var(--text)!important;}}
[data-testid="stSidebar"]{{background:var(--surface)!important;border-right:1px solid var(--border)!important;}}
[data-testid="stSidebar"] *{{color:var(--text2)!important;}}
[data-testid="stSidebar"] .stTextInput input{{background:var(--surface2)!important;border:1px solid var(--border)!important;border-radius:8px!important;color:var(--text)!important;font-family:'JetBrains Mono',monospace!important;font-size:0.78rem!important;}}
[data-testid="stSidebar"] label{{font-family:'JetBrains Mono',monospace!important;font-size:0.68rem!important;text-transform:uppercase!important;letter-spacing:0.1em!important;}}
.hero{{background:var(--surface);border:1px solid var(--border);border-radius:20px;padding:52px 56px 44px;margin-bottom:28px;position:relative;overflow:hidden;box-shadow:var(--shadow);}}
.hero::before{{content:'';position:absolute;top:-80px;right:-80px;width:360px;height:360px;background:radial-gradient(circle,color-mix(in srgb,var(--accent) 14%,transparent) 0%,transparent 70%);pointer-events:none;}}
.hero-tag{{display:inline-flex;align-items:center;gap:6px;background:color-mix(in srgb,var(--accent) 12%,transparent);border:1px solid color-mix(in srgb,var(--accent) 30%,transparent);border-radius:99px;padding:4px 14px;font-family:'JetBrains Mono',monospace;font-size:0.7rem;color:var(--accent);letter-spacing:0.12em;text-transform:uppercase;margin-bottom:18px;}}
.hero-title{{font-family:'Familjen Grotesk',sans-serif;font-size:2.8rem;font-weight:700;color:var(--text);line-height:1.1;margin-bottom:14px;letter-spacing:-0.02em;}}
.hero-title em{{font-style:normal;color:var(--accent);}}
.hero-sub{{font-size:1rem;color:var(--text2);line-height:1.7;max-width:580px;font-weight:400;margin-bottom:28px;}}
.pill-row{{display:flex;gap:8px;flex-wrap:wrap;}}
.pill{{background:var(--surface2);border:1px solid var(--border);border-radius:8px;padding:6px 14px;font-size:0.78rem;color:var(--text2);font-weight:600;}}
.prog-bar{{display:flex;gap:0;align-items:center;background:var(--surface);border:1px solid var(--border);border-radius:14px;padding:14px 20px;margin-bottom:24px;box-shadow:var(--shadow);}}
.prog-step{{display:flex;flex-direction:column;align-items:center;gap:6px;flex:1;position:relative;}}
.prog-step:not(:last-child)::after{{content:'';position:absolute;top:14px;left:calc(50% + 14px);width:calc(100% - 28px);height:2px;background:var(--border);}}
.prog-step.done:not(:last-child)::after{{background:var(--accent);}}
.step-dot{{width:28px;height:28px;border-radius:50%;display:flex;align-items:center;justify-content:center;font-family:'JetBrains Mono',monospace;font-size:0.72rem;font-weight:500;border:2px solid var(--border);background:var(--surface2);color:var(--text3);z-index:1;}}
.prog-step.done .step-dot{{background:var(--accent);border-color:var(--accent);color:var(--text-inv);font-weight:700;}}
.prog-step.active .step-dot{{border-color:var(--accent);color:var(--accent);background:var(--surface);box-shadow:0 0 0 3px color-mix(in srgb,var(--accent) 20%,transparent);}}
.step-dot-lbl{{font-size:0.62rem;color:var(--text3);font-family:'JetBrains Mono',monospace;white-space:nowrap;}}
.prog-step.done .step-dot-lbl,.prog-step.active .step-dot-lbl{{color:var(--accent);}}
.section-card{{background:var(--surface);border:1px solid var(--border);border-radius:16px;padding:28px 32px;margin:0 0 4px;box-shadow:var(--shadow);}}
.step-hd{{display:flex;align-items:flex-start;gap:14px;margin-bottom:22px;}}
.step-badge{{background:color-mix(in srgb,var(--accent) 12%,transparent);border:1.5px solid color-mix(in srgb,var(--accent) 35%,transparent);border-radius:10px;padding:6px 10px;font-family:'JetBrains Mono',monospace;font-size:0.72rem;color:var(--accent);font-weight:600;flex-shrink:0;margin-top:2px;}}
.step-hd-text h3{{font-family:'Familjen Grotesk',sans-serif;font-size:1.2rem;font-weight:700;color:var(--text);margin:0 0 3px;}}
.step-hd-text p{{font-size:0.82rem;color:var(--text2);margin:0;line-height:1.5;}}
.kpi-grid{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:16px 0;}}
.kpi-card{{background:var(--surface2);border:1px solid var(--border);border-radius:12px;padding:18px 16px;text-align:center;transition:border-color 0.2s;}}
.kpi-card:hover{{border-color:var(--accent);}}
.kpi-val{{font-family:'Familjen Grotesk',sans-serif;font-size:1.7rem;font-weight:700;color:var(--accent);line-height:1;}}
.kpi-lbl{{font-family:'JetBrains Mono',monospace;font-size:0.68rem;color:var(--text3);margin-top:5px;text-transform:uppercase;letter-spacing:0.1em;}}
.metric-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:12px;margin:12px 0;}}
.metric-card{{background:var(--surface2);border:1px solid var(--border);border-radius:12px;padding:16px 18px;border-top:3px solid var(--accent);}}
.metric-card.warn{{border-top-color:var(--warning);}}
.metric-card.good{{border-top-color:var(--success);}}
.metric-name{{font-family:'JetBrains Mono',monospace;font-size:0.72rem;color:var(--text3);text-transform:uppercase;letter-spacing:0.1em;margin-bottom:4px;}}
.metric-value{{font-family:'Familjen Grotesk',sans-serif;font-size:1.5rem;font-weight:700;color:var(--text);line-height:1;margin-bottom:6px;}}
.metric-desc{{font-size:0.8rem;color:var(--text2);line-height:1.5;}}
.metric-bar-wrap{{margin-top:8px;background:var(--border);border-radius:99px;height:5px;}}
.metric-bar{{height:5px;border-radius:99px;background:var(--accent);}}
.edu-box{{background:color-mix(in srgb,var(--accent2) 6%,var(--surface2));border:1px solid color-mix(in srgb,var(--accent2) 25%,transparent);border-left:3px solid var(--accent2);border-radius:10px;padding:16px 20px;margin:12px 0;}}
.edu-box-hd{{font-family:'JetBrains Mono',monospace;font-size:0.68rem;color:var(--accent2);text-transform:uppercase;letter-spacing:0.12em;margin-bottom:8px;display:flex;align-items:center;gap:6px;}}
.edu-box p,.edu-box li{{font-size:0.85rem;color:var(--text2);line-height:1.7;margin:0;}}
.edu-box ul{{padding-left:18px;}}
.ai-box{{background:color-mix(in srgb,var(--accent) 5%,var(--surface2));border:1px solid color-mix(in srgb,var(--accent) 22%,transparent);border-left:3px solid var(--accent);border-radius:12px;padding:20px 24px;margin:12px 0;font-size:0.92rem;line-height:1.8;color:var(--text2);}}
.ai-box-hd{{font-family:'JetBrains Mono',monospace;font-size:0.66rem;color:var(--accent);text-transform:uppercase;letter-spacing:0.14em;margin-bottom:10px;}}
.log-box{{background:var(--surface2);border:1px solid var(--border);border-radius:10px;padding:16px 20px;font-family:'JetBrains Mono',monospace;font-size:0.78rem;color:var(--success);line-height:1.9;max-height:240px;overflow-y:auto;margin:10px 0;}}
.insight-item{{background:var(--surface2);border:1px solid var(--border);border-left:2px solid var(--accent2);border-radius:9px;padding:12px 16px;margin:7px 0;font-size:0.88rem;color:var(--text2);line-height:1.6;}}
.rec-row{{display:flex;gap:14px;align-items:flex-start;background:var(--surface2);border:1px solid var(--border);border-radius:10px;padding:14px 18px;margin:8px 0;}}
.rec-num{{background:color-mix(in srgb,var(--accent) 12%,transparent);border:1px solid color-mix(in srgb,var(--accent) 30%,transparent);border-radius:6px;min-width:26px;height:26px;display:flex;align-items:center;justify-content:center;font-family:'JetBrains Mono',monospace;font-size:0.72rem;color:var(--accent);font-weight:600;}}
.rec-text{{font-size:0.87rem;color:var(--text2);line-height:1.65;padding-top:2px;}}
.best-banner{{background:linear-gradient(135deg,color-mix(in srgb,var(--success) 8%,var(--surface2)),color-mix(in srgb,var(--accent) 6%,var(--surface2)));border:1px solid color-mix(in srgb,var(--success) 30%,transparent);border-radius:14px;padding:20px 26px;margin:14px 0;display:flex;align-items:center;gap:18px;}}
.best-name{{font-family:'Familjen Grotesk',sans-serif;font-size:1.3rem;font-weight:700;color:var(--text);}}
.best-meta{{font-family:'JetBrains Mono',monospace;font-size:0.75rem;color:var(--success);margin-top:4px;}}
.sec-div{{font-family:'JetBrains Mono',monospace;font-size:0.72rem;font-weight:600;color:var(--text3);text-transform:uppercase;letter-spacing:0.12em;margin:22px 0 10px;display:flex;align-items:center;gap:10px;}}
.sec-div::after{{content:'';flex:1;height:1px;background:var(--border);}}
.status-ok{{display:flex;align-items:center;gap:8px;background:color-mix(in srgb,var(--success) 8%,var(--surface2));border:1px solid color-mix(in srgb,var(--success) 25%,transparent);border-radius:8px;padding:10px 16px;margin-top:6px;font-family:'JetBrains Mono',monospace;font-size:0.78rem;color:var(--success);}}
.status-warn{{display:flex;align-items:center;gap:8px;background:color-mix(in srgb,var(--warning) 8%,var(--surface2));border:1px solid color-mix(in srgb,var(--warning) 25%,transparent);border-radius:8px;padding:10px 16px;margin-top:6px;font-family:'JetBrains Mono',monospace;font-size:0.78rem;color:var(--warning);}}
.status-info{{display:flex;align-items:center;gap:8px;background:color-mix(in srgb,var(--accent2) 8%,var(--surface2));border:1px solid color-mix(in srgb,var(--accent2) 25%,transparent);border-radius:8px;padding:10px 16px;margin-top:6px;font-family:'JetBrains Mono',monospace;font-size:0.78rem;color:var(--accent2);}}
.export-card{{background:var(--surface2);border:1px solid var(--border);border-radius:12px;padding:18px 20px;margin-bottom:10px;height:88px;}}
.export-card-title{{font-family:'JetBrains Mono',monospace;font-size:0.7rem;color:var(--accent);letter-spacing:0.1em;text-transform:uppercase;}}
.export-card-desc{{font-size:0.82rem;color:var(--text3);margin-top:5px;}}
[data-testid="stFileUploader"]{{background:var(--surface2)!important;border:2px dashed var(--border2)!important;border-radius:12px!important;}}
div.stButton>button{{background:linear-gradient(135deg,var(--accent),color-mix(in srgb,var(--accent) 80%,var(--accent2)))!important;color:var(--text-inv)!important;border:none!important;border-radius:10px!important;font-family:'Familjen Grotesk',sans-serif!important;font-weight:700!important;font-size:0.88rem!important;padding:10px 22px!important;box-shadow:0 4px 18px color-mix(in srgb,var(--accent) 28%,transparent)!important;transition:all 0.2s!important;}}
div.stButton>button:hover{{transform:translateY(-1px)!important;}}
div.stButton>button:disabled{{background:var(--surface3)!important;color:var(--text3)!important;box-shadow:none!important;}}
div[data-testid="stDownloadButton"]>button{{background:var(--surface2)!important;color:var(--accent)!important;border:1px solid color-mix(in srgb,var(--accent) 35%,transparent)!important;border-radius:10px!important;font-family:'Familjen Grotesk',sans-serif!important;font-weight:700!important;font-size:0.85rem!important;}}
div[data-baseweb="select"]>div{{background:var(--surface2)!important;border:1px solid var(--border)!important;border-radius:8px!important;color:var(--text)!important;}}
div[data-baseweb="select"] *{{color:var(--text)!important;}}
button[data-baseweb="tab"]{{font-family:'Familjen Grotesk',sans-serif!important;font-weight:600!important;font-size:0.85rem!important;color:var(--text2)!important;background:transparent!important;}}
button[data-baseweb="tab"][aria-selected="true"]{{color:var(--accent)!important;border-bottom:2px solid var(--accent)!important;}}
[data-testid="metric-container"]{{background:var(--surface2)!important;border:1px solid var(--border)!important;border-radius:12px!important;padding:16px!important;}}
[data-testid="metric-container"] label{{color:var(--text3)!important;font-family:'JetBrains Mono',monospace!important;font-size:0.7rem!important;}}
[data-testid="metric-container"] [data-testid="stMetricValue"]{{color:var(--accent)!important;font-family:'Familjen Grotesk',sans-serif!important;}}
[data-testid="stDataFrame"]{{border:1px solid var(--border)!important;border-radius:10px!important;overflow:hidden!important;}}
[data-testid="stAlert"]{{background:var(--surface2)!important;border:1px solid var(--border)!important;border-radius:10px!important;}}
[data-testid="stExpander"]{{background:var(--surface2)!important;border:1px solid var(--border)!important;border-radius:10px!important;}}
[data-testid="stSpinner"] p{{color:var(--accent)!important;font-family:'JetBrains Mono',monospace!important;}}
[data-testid="stImage"] img{{border-radius:10px!important;border:1px solid var(--border)!important;}}
[data-testid="stProgressBar"]>div{{background:var(--accent)!important;}}
[data-testid="stCheckbox"] label span{{color:var(--text2)!important;font-family:'Nunito',sans-serif!important;}}
hr{{border:none!important;border-top:1px solid var(--border)!important;margin:24px 0!important;}}
.stCaption{{color:var(--text3)!important;font-family:'JetBrains Mono',monospace!important;font-size:0.7rem!important;}}
#MainMenu,footer{{visibility:hidden!important;}}
</style>""", unsafe_allow_html=True)


# ── Helpers ────────────────────────────────────────────────────────────────────
def sec(label):
    st.markdown(f'<div class="sec-div">{label}</div>', unsafe_allow_html=True)

def status(msg, kind="ok"):
    icon = {"ok":"✓","warn":"⚠","info":"ℹ"}.get(kind,"ℹ")
    st.markdown(f'<div class="status-{kind}">{icon} {msg}</div>', unsafe_allow_html=True)

def edu(title, body):
    st.markdown(f'<div class="edu-box"><div class="edu-box-hd">📘 {title}</div><p>{body}</p></div>',
                unsafe_allow_html=True)

def step_hd(num, title, desc=""):
    st.markdown(f'<div class="step-hd"><div class="step-badge">{num}</div>'
                f'<div class="step-hd-text"><h3>{title}</h3><p>{desc}</p></div></div>',
                unsafe_allow_html=True)

def plotly_iframe(html_str: str, height: int = 420):
    """Render a Plotly HTML string via components."""
    components.html(html_str, height=height, scrolling=False)


# ── Progress tracker ───────────────────────────────────────────────────────────
def render_progress(ss):
    steps = [("Upload",bool(ss.get("profile"))),("Target",bool(ss.get("target_col"))),
             ("Clean",bool(ss.get("prep_result"))),("EDA",bool(ss.get("eda_result"))),
             ("Train",bool(ss.get("training_report"))),("AI",bool(ss.get("insight_report"))),
             ("Export",False)]
    first_active = next((i for i,(_, done) in enumerate(steps) if not done), len(steps)-1)
    dots = ""
    for i,(label,done) in enumerate(steps):
        cls  = "done" if done else ("active" if i==first_active else "")
        icon = "✓" if done else str(i+1)
        dots += (f'<div class="prog-step {cls}">'
                 f'<div class="step-dot">{icon}</div>'
                 f'<div class="step-dot-lbl">{label}</div></div>')
    st.markdown(f'<div class="prog-bar">{dots}</div>', unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════════
def render_sidebar(dark):
    with st.sidebar:
        st.markdown(f"""<div style='padding:20px 0 6px;'>
            <div style='font-family:JetBrains Mono,monospace;font-size:0.62rem;letter-spacing:0.18em;color:var(--accent);text-transform:uppercase;margin-bottom:4px;'>AutoInsight AI</div>
            <div style='font-family:Familjen Grotesk,sans-serif;font-size:1.25rem;font-weight:700;color:var(--text);'>Data Intelligence</div>
        </div>""", unsafe_allow_html=True)
        st.divider()

        toggle = st.button(("☀️ Light Mode" if dark else "🌙 Dark Mode"), use_container_width=True)
        new_dark = not dark if toggle else dark

        st.divider()
        st.markdown('<div style="font-family:JetBrains Mono,monospace;font-size:0.62rem;letter-spacing:0.1em;color:var(--text3);text-transform:uppercase;margin-bottom:8px;">Gemini API Key</div>', unsafe_allow_html=True)
        api_key = st.text_input("API Key", type="password", placeholder="AIza...",
                                label_visibility="collapsed",
                                help="Free at aistudio.google.com/apikey")
        if api_key:
            st.markdown('<div class="status-ok" style="margin-top:6px;">● API key connected</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="status-warn" style="margin-top:6px;">○ No key — AI insights off</div>', unsafe_allow_html=True)

        st.divider()
        for num,label,desc in [
            ("01","Upload","CSV file ingestion"),("02","Target","Select prediction column"),
            ("03","Clean","Preprocess & impute"),("04","EDA","Explore & visualise"),
            ("05","Train","Fit ML models"),("06","Insights","AI explanations"),("07","Export","Download results"),
        ]:
            st.markdown(f"""<div style='display:flex;align-items:flex-start;gap:10px;padding:6px 0;border-bottom:1px solid var(--border);'>
                <span style='font-family:JetBrains Mono,monospace;font-size:0.65rem;color:var(--accent);opacity:0.7;padding-top:1px;'>{num}</span>
                <div><div style='font-family:Familjen Grotesk,sans-serif;font-size:0.82rem;font-weight:600;color:var(--text2);'>{label}</div>
                <div style='font-family:JetBrains Mono,monospace;font-size:0.65rem;color:var(--text3);'>{desc}</div></div>
            </div>""", unsafe_allow_html=True)

        st.divider()
        st.markdown(f'<div style="font-family:JetBrains Mono,monospace;font-size:0.62rem;color:var(--text3);">model · {GEMINI_MODEL}<br>version · 3.1</div>', unsafe_allow_html=True)
    return api_key or None, new_dark


# ═══════════════════════════════════════════════════════════════════════════════
# HERO
# ═══════════════════════════════════════════════════════════════════════════════
def render_hero():
    st.markdown("""<div class="hero">
        <div class="hero-tag">🔬 Automated ML Platform · v3.1</div>
        <div class="hero-title">Turn Raw Data Into<br><em>Actionable Intelligence</em></div>
        <div class="hero-sub">Upload any CSV · Get automated cleaning, interactive EDA, model training with SHAP explainability, and AI insights — built for <strong>students</strong> and <strong>professionals</strong>.</div>
        <div class="pill-row">
            <span class="pill">📊 Interactive Plotly Charts</span>
            <span class="pill">🤖 5 ML Models + Tuning</span>
            <span class="pill">🔍 SHAP Explainability</span>
            <span class="pill">📈 Learning Curves</span>
            <span class="pill">⚖️ Imbalance Handling</span>
            <span class="pill">📥 Model Export</span>
            <span class="pill">🌓 Light / Dark</span>
        </div>
    </div>""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 1 — UPLOAD
# ═══════════════════════════════════════════════════════════════════════════════
def step_upload(dark):
    step_hd("01","Upload Dataset","Accepts CSV files up to 50 MB · Auto-detects column types")
    with st.expander("📘 What should my CSV look like?"):
        edu("CSV Format Guide","<ul><li><strong>Header row required</strong> — first row must be column names</li>"
            "<li><strong>One row per observation</strong> — each row is one record</li>"
            "<li><strong>Mixed types OK</strong> — numbers, text, dates all supported</li>"
            "<li><strong>Missing values OK</strong> — handled automatically in Step 03</li>"
            "<li><strong>Target column</strong> — include the column you want to predict</li></ul>")

    uploaded = st.file_uploader("Drop CSV here", type=["csv"], label_visibility="collapsed")
    if not uploaded:
        st.markdown('<div style="text-align:center;padding:18px 0;color:var(--text3);font-family:JetBrains Mono,monospace;font-size:0.75rem;">↑ Drag & drop or click ↑<br><span style="font-size:0.65rem;">CSV · Max 50 MB</span></div>', unsafe_allow_html=True)
        return None

    with st.spinner("Profiling…"):
        profile = DataLoader().load(uploaded)
    if profile.validation_errors:
        for e in profile.validation_errors: st.error(f"❌ {e}")
        return None
    for w in profile.warnings: st.warning(f"⚠️ {w}")

    st.markdown(f"""<div class="kpi-grid">
        <div class="kpi-card"><div class="kpi-val">{profile.shape[0]:,}</div><div class="kpi-lbl">Rows</div></div>
        <div class="kpi-card"><div class="kpi-val">{profile.shape[1]}</div><div class="kpi-lbl">Columns</div></div>
        <div class="kpi-card"><div class="kpi-val">{len(profile.numerical_cols)}</div><div class="kpi-lbl">Numerical</div></div>
        <div class="kpi-card"><div class="kpi-val">{len(profile.categorical_cols)}</div><div class="kpi-lbl">Categorical</div></div>
    </div>""", unsafe_allow_html=True)

    if profile.missing_summary:
        worst = max(profile.missing_summary.values())
        if worst > 30: status(f"High missing data — worst: {worst:.0f}% missing. Handled in Step 03.","warn")

    c1, c2 = st.columns(2)
    with c1:
        with st.expander("🔍 Missing Value Summary"):
            if profile.missing_summary:
                st.dataframe(pd.DataFrame.from_dict(profile.missing_summary, orient="index",
                    columns=["Missing %"]).sort_values("Missing %", ascending=False), use_container_width=True)
            else: st.success("✓ No missing values!")
    with c2:
        with st.expander("👀 Data Preview"):
            st.dataframe(profile.df.head(30), use_container_width=True)

    status(f"Dataset validated · {profile.shape[0]:,} rows × {profile.shape[1]} columns")
    return profile


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 2 — TARGET
# ═══════════════════════════════════════════════════════════════════════════════
def step_target(profile):
    step_hd("02","Select Target Variable","The column your model will learn to predict")
    edu("What is a target variable?",
        "The <strong>target variable</strong> is what you want to predict. Everything else = features (inputs). "
        "Example: predicting house <em>price</em> from sqft, bedrooms, location.")

    c1, c2 = st.columns(2)
    with c1:
        cols = profile.df.columns.tolist()
        default_idx = cols.index(profile.suggested_target) if profile.suggested_target in cols else 0
        target = st.selectbox("Target column", cols, index=default_idx)
    with c2:
        from src.data_loader import DataLoader as _DL
        auto_type = _DL._detect_problem_type(profile.df[target])
        problem_type = st.selectbox("Problem type", ["regression","classification"],
                                    index=0 if auto_type=="regression" else 1)

    if problem_type=="regression":
        st.markdown('<div class="status-info">ℹ Regression → predicting a <strong>continuous number</strong></div>', unsafe_allow_html=True)
    else:
        n = profile.df[target].nunique()
        st.markdown(f'<div class="status-info">ℹ Classification → predicting a <strong>category</strong> · {n} classes in "{target}"</div>', unsafe_allow_html=True)
        vc = profile.df[target].value_counts(normalize=True)
        if len(vc) > 1 and vc.iloc[0] > 0.75:
            status(f"Class imbalance: '{vc.index[0]}' = {vc.iloc[0]*100:.0f}% of data. Enable 'Handle Imbalance' in Step 05.","warn")

    with st.expander(f"📊 Target column analysis — '{target}'"):
        c1, c2 = st.columns(2)
        with c1: st.write(profile.df[target].describe())
        with c2:
            if problem_type=="classification": st.write(profile.df[target].value_counts())
            else:
                s = profile.df[target]
                st.write(f"Range: {s.min():.3g} → {s.max():.3g}\nMean: {s.mean():.3g}\nStd: {s.std():.3g}")
    return target, problem_type


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 3 — PREPROCESS
# ═══════════════════════════════════════════════════════════════════════════════
def step_preprocess(profile, target_col, problem_type):
    step_hd("03","Data Preprocessing","Clean · Impute · Encode · Scale")
    edu("Why preprocess?",
        "Raw data needs: <strong>missing value imputation</strong> (models can't handle gaps), "
        "<strong>outlier capping</strong> (extreme values distort learning), "
        "<strong>encoding</strong> (models need numbers, not text), "
        "and <strong>scaling</strong> (so large-valued columns don't dominate).")

    c1, c2, c3 = st.columns([2,1,1])
    with c1:
        scaler = st.selectbox("Scaling", ["standard","minmax","robust"],
            help="Standard=z-score · MinMax=0–1 · Robust=IQR-safe for outliers")
    with c2:
        st.markdown("<br>", unsafe_allow_html=True)
        st.caption({"standard":"Best for normal data","minmax":"Best for 0–1 range","robust":"Best with outliers"}[scaler])
    with c3:
        st.markdown("<br>", unsafe_allow_html=True)
        run = st.button("▶ Run Preprocessing", key="btn_pre", use_container_width=True)

    if run:
        with st.spinner("Cleaning…"):
            result = Preprocessor(target_col=target_col, problem_type=problem_type,
                numerical_cols=profile.numerical_cols, categorical_cols=profile.categorical_cols,
                scaler_type=scaler).run(profile.df)

        st.markdown(f"""<div class="kpi-grid">
            <div class="kpi-card"><div class="kpi-val">{result.df.shape[0]:,}</div><div class="kpi-lbl">Clean Rows</div></div>
            <div class="kpi-card"><div class="kpi-val">{len(result.feature_cols)}</div><div class="kpi-lbl">Features</div></div>
            <div class="kpi-card"><div class="kpi-val">{len(result.dropped_columns)}</div><div class="kpi-lbl">Dropped</div></div>
            <div class="kpi-card"><div class="kpi-val">{len(result.steps_log)}</div><div class="kpi-lbl">Steps</div></div>
        </div>""", unsafe_allow_html=True)

        sec("Audit Log — every decision explained")
        st.markdown(f'<div class="log-box">{"<br>".join(result.steps_log)}</div>', unsafe_allow_html=True)
        if result.dropped_columns: status(f"Dropped: {', '.join(result.dropped_columns)}","warn")
        with st.expander("👀 Cleaned Data Preview"): st.dataframe(result.df.head(40), use_container_width=True)
        status("Preprocessing complete — data is model-ready")
        return result
    return None


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 4 — EDA
# ═══════════════════════════════════════════════════════════════════════════════
def step_eda(profile, prep_result, target_col, problem_type, api_key, dark):
    step_hd("04","Exploratory Data Analysis","Understand your data before modelling")
    edu("Why EDA matters",
        "EDA is how data scientists <em>get to know</em> their data. "
        "We find <strong>patterns</strong>, <strong>correlations</strong>, and <strong>anomalies</strong> "
        "before training. Skipping EDA is like driving without a map.")

    if st.button("▶ Run EDA", key="btn_eda"):
        with st.spinner("Analysing…"):
            eda_r = EDAAnalyzer(df=profile.df, target_col=target_col,
                numerical_cols=profile.numerical_cols, categorical_cols=profile.categorical_cols,
                problem_type=problem_type, dark=dark).run()

        sec("Descriptive Statistics")
        if not eda_r.descriptive_stats.empty:
            st.dataframe(eda_r.descriptive_stats, use_container_width=True)
        edu("Reading the table",
            "<strong>mean</strong>=average · <strong>std</strong>=spread · "
            "<strong>skewness</strong>&gt;1 or &lt;-1 = skewed distribution · "
            "<strong>missing %</strong>=percentage of empty values")

        if not eda_r.correlation_matrix.empty:
            with st.expander("🔗 Correlation Matrix"):
                st.dataframe(eda_r.correlation_matrix, use_container_width=True)
                edu("Correlations","Values -1 to +1. ±1=perfect relationship · 0=none · >0.85 between features=multicollinearity risk.")

        if eda_r.insights:
            sec("Statistical Highlights")
            for ins in eda_r.insights:
                st.markdown(f'<div class="insight-item">{ins}</div>', unsafe_allow_html=True)

        eda_nar = ""
        if api_key:
            with st.spinner("🤖 AI narrative…"):
                gen = AIInsightsGenerator(api_key=api_key)
                ds = {"rows":profile.shape[0],"cols":profile.shape[1],"target":target_col,
                      "problem_type":problem_type,"num_features":profile.numerical_cols[:10],
                      "cat_features":profile.categorical_cols[:10]}
                eda_nar = gen._call_gemini(gen._build_eda_prompt(
                    ds, eda_r.insights, prep_result.steps_log if prep_result else []))
            sec("AI Narrative")
            st.markdown(f'<div class="ai-box"><div class="ai-box-hd">✦ Gemini · Dataset Analysis</div>{eda_nar}</div>', unsafe_allow_html=True)
        else:
            status("Add Gemini API key for AI narratives","warn")

        sec("Interactive Visualisations")
        tabs = st.tabs(list(eda_r.figures.keys()))
        for tab,(title,html_str) in zip(tabs, eda_r.figures.items()):
            with tab:
                plotly_iframe(html_str, height=480)

        return eda_r, eda_nar
    return None, None


# ═══════════════════════════════════════════════════════════════════════════════
# METRIC EXPLAINERS
# ═══════════════════════════════════════════════════════════════════════════════
def render_metric_explainers(best, problem_type):
    sec("What do these metrics mean?")
    if problem_type == "regression":
        r2, rmse, mae = best.metrics.get("r2",0), best.metrics.get("rmse",0), best.metrics.get("mae",0)
        r2p = max(0,min(100,r2*100))
        q = "good" if r2>0.75 else "warn" if r2>0.5 else ""
        st.markdown(f"""<div class="metric-grid">
            <div class="metric-card {q}">
                <div class="metric-name">R² Score</div><div class="metric-value">{r2:.4f}</div>
                <div class="metric-bar-wrap"><div class="metric-bar" style="width:{r2p:.0f}%"></div></div>
                <div class="metric-desc">Model explains <strong>{r2p:.0f}%</strong> of target variation. {"🟢 Strong" if r2>0.75 else "🟡 Moderate" if r2>0.5 else "🔴 Weak"}.</div>
            </div>
            <div class="metric-card">
                <div class="metric-name">RMSE</div><div class="metric-value">{rmse:.4f}</div>
                <div class="metric-desc">Average error in <strong>target units</strong>. Lower=better. Penalises large errors heavily.</div>
            </div>
            <div class="metric-card">
                <div class="metric-name">MAE</div><div class="metric-value">{mae:.4f}</div>
                <div class="metric-desc">Plain-English average error — "predictions are off by <strong>{mae:.4g} units</strong> on average."</div>
            </div>
        </div>""", unsafe_allow_html=True)
        edu("Which metric to focus on?",
            "<strong>R²</strong>=overall headline · <strong>RMSE</strong>=when large errors are costly (finance) · <strong>MAE</strong>=for plain-English reporting to stakeholders.")
    else:
        acc,f1,prec,rec = [best.metrics.get(k,0) for k in ("accuracy","f1","precision","recall")]
        q = "good" if f1>0.8 else "warn" if f1>0.6 else ""
        st.markdown(f"""<div class="metric-grid">
            <div class="metric-card {q}">
                <div class="metric-name">F1 Score</div><div class="metric-value">{f1:.4f}</div>
                <div class="metric-bar-wrap"><div class="metric-bar" style="width:{f1*100:.0f}%"></div></div>
                <div class="metric-desc">Balanced precision+recall. Best for imbalanced data. {"🟢 Strong" if f1>0.8 else "🟡 Moderate" if f1>0.6 else "🔴 Weak"}.</div>
            </div>
            <div class="metric-card {"good" if acc>0.8 else "warn"}">
                <div class="metric-name">Accuracy</div><div class="metric-value">{acc:.1%}</div>
                <div class="metric-bar-wrap"><div class="metric-bar" style="width:{acc*100:.0f}%"></div></div>
                <div class="metric-desc"><strong>{acc:.1%}</strong> predictions correct. Can mislead on imbalanced datasets.</div>
            </div>
            <div class="metric-card">
                <div class="metric-name">Precision</div><div class="metric-value">{prec:.4f}</div>
                <div class="metric-desc">Of positive predictions, <strong>{prec:.1%}</strong> were actually correct. Low false alarm rate.</div>
            </div>
            <div class="metric-card">
                <div class="metric-name">Recall</div><div class="metric-value">{rec:.4f}</div>
                <div class="metric-desc">Caught <strong>{rec:.1%}</strong> of all real positives. Critical in medical/fraud detection.</div>
            </div>
        </div>""", unsafe_allow_html=True)
        edu("Precision vs Recall",
            "There's always a trade-off: higher precision = fewer false alarms but more misses. "
            "Higher recall = catch more real cases but more false alarms. "
            "<strong>F1</strong> balances both. Prioritise <strong>Recall</strong> in medicine/fraud · <strong>Precision</strong> in spam detection.")


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 5 — TRAIN
# ═══════════════════════════════════════════════════════════════════════════════
def step_train(prep_result, target_col, problem_type, dark):
    step_hd("05","Model Training & Evaluation","Train · Compare · Explain")
    edu("How model training works",
        "Data is split: <strong>training set</strong> (model learns from) + <strong>test set</strong> (never seen, measures real performance). "
        "<strong>Cross-validation</strong> repeats this multiple times on different subsets for reliable estimates.")

    if prep_result is None:
        status("Complete Step 03 (Preprocessing) first","warn"); return None, None

    # Config row
    c1, c2, c3 = st.columns(3)
    with c1: test_size = st.slider("Test split %", 10, 40, 20) / 100
    with c2: cv_folds  = st.slider("CV folds", 3, 10, 5)
    with c3: st.markdown("<br>", unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    with c1: tune_hp   = st.checkbox("🔧 Tune Hyperparameters", help="RandomizedSearchCV — slower but finds better configs")
    with c2: handle_imb = st.checkbox("⚖️ Handle Class Imbalance", help="Apply sample weights to balance uneven classes")
    with c3: compute_lc = st.checkbox("📈 Learning Curves", help="Plot train vs validation score vs dataset size")
    with c4:
        st.markdown("<br>", unsafe_allow_html=True)
        run = st.button("▶ Train Models", key="btn_train", use_container_width=True)

    if tune_hp:
        edu("Hyperparameter Tuning",
            "<strong>Hyperparameters</strong> are settings you choose before training (like n_estimators, learning_rate). "
            "RandomizedSearchCV tries multiple combinations and picks the best. "
            "Takes 2–5× longer but often meaningfully improves accuracy.")
    if handle_imb:
        edu("Class Imbalance Handling",
            "When one class has far more samples (e.g. 95% no-fraud, 5% fraud), models learn to predict the majority always. "
            "Sample weights make the model treat minority-class errors as more costly, leading to fairer predictions.")

    if run:
        X, y = prep_result.df[prep_result.feature_cols], prep_result.df[target_col]
        prog = st.progress(0, text="Initialising…")
        with st.spinner("Training — may take 30–120s…"):
            t0 = time.time()
            prog.progress(15, "Linear models…")
            trainer = ModelTrainer(problem_type=problem_type, test_size=test_size, cv_folds=cv_folds,
                tune_hyperparams=tune_hp, handle_imbalance=handle_imb, compute_lc=compute_lc)
            prog.progress(40, "Ensemble models…")
            report = trainer.train(X, y)
            prog.progress(90, "Ranking & evaluating…")
            elapsed = round(time.time() - t0, 1)
            prog.progress(100, "Done!")
        time.sleep(0.3); prog.empty()

        if report.imbalance_handled:
            status("Class imbalance handled via sample weights")

        best    = report.best_model
        primary = "r2" if problem_type=="regression" else "f1"
        bs      = best.metrics.get(primary, 0) if best else 0
        st.markdown(f"""<div class="best-banner">
            <div style="font-size:2.2rem;">🏆</div>
            <div>
                <div style="font-family:JetBrains Mono,monospace;font-size:0.65rem;color:var(--success);letter-spacing:0.12em;text-transform:uppercase;">Best Model</div>
                <div class="best-name">{best.name if best else "N/A"}</div>
                <div class="best-meta">{primary.upper()} = {bs:.4f} · CV = {best.cv_score_mean:.4f} ±{best.cv_score_std:.4f} · {elapsed}s
                {"· 🔧 Tuned" if tune_hp and best.best_params else ""}</div>
            </div>
        </div>""", unsafe_allow_html=True)

        if tune_hp and best and best.best_params:
            with st.expander("🔧 Best Hyperparameters Found"):
                st.json(best.best_params)

        sec("Model Comparison")
        table_rows = []
        for r in report.results:
            row = {"Model": r.name}
            row.update({k:f"{v:.4f}" if isinstance(v,float) else v for k,v in r.metrics.items()})
            row["CV Mean"] = f"{r.cv_score_mean:.4f}"
            row["CV ±"] = f"±{r.cv_score_std:.4f}"
            row["Time (s)"] = r.training_time_s
            table_rows.append(row)
        st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)
        edu("Reading the table",
            "Top row = best model. <strong>CV Mean</strong> is most trustworthy. "
            "Large <strong>CV ±</strong> = unstable model. Fast + slightly lower accuracy often wins in production.")

        # ── Charts ─────────────────────────────────────────────────────────────
        sec("Interactive Evaluation Charts")
        tabs = st.tabs(["📊 Comparison","📈 CV Stability","🎯 Feature Importance",
                         "📈 Learning Curve","🔍 Diagnostics","🧠 SHAP"])

        with tabs[0]:
            plotly_iframe(model_comparison_chart(report.results, problem_type, dark=dark), 360)
        with tabs[1]:
            plotly_iframe(cv_score_chart(report.results, problem_type, dark=dark), 360)
            edu("CV error bars","Short bar = stable model · Long bar = unreliable, performance varies across folds.")
        with tabs[2]:
            if best and best.feature_importances is not None:
                plotly_iframe(feature_importance_chart(best.feature_importances, best.name, dark=dark), 480)
                edu("Feature importance","Longer bar = more impact on predictions. One feature dominating >60% may indicate data leakage.")
            else:
                status("Feature importances not available for this model type","info")
        with tabs[3]:
            if compute_lc and best and best.learning_curve_data:
                plotly_iframe(learning_curve_chart(best.learning_curve_data, best.name, dark=dark), 420)
                edu("Learning curves",
                    "<strong>Training score</strong> (usually higher) vs <strong>Validation score</strong>. "
                    "Large gap = overfitting (model memorised training data). "
                    "Both low = underfitting (model too simple). "
                    "Curves converging = healthy generalisation.")
            else:
                status("Enable 'Learning Curves' checkbox above and retrain to see this chart","info")
        with tabs[4]:
            if best and report.X_test is not None:
                y_pred = best.model.predict(report.X_test)
                if problem_type == "regression":
                    plotly_iframe(residual_plot(report.y_test, y_pred, best.name, dark=dark), 420)
                    edu("Residual plots","Left: dots should scatter randomly around zero — a pattern means the model misses something. Right: bell curve centred at zero = healthy residuals.")
                else:
                    plotly_iframe(confusion_matrix_chart(report.y_test, y_pred, best.name,
                                   sorted(set(report.y_test)), dark=dark), 420)
                    edu("Confusion matrix","Diagonal = correct predictions (want these large). Off-diagonal = mistakes. Large off-diagonal = model confuses those two classes.")

                    if best.per_class_report:
                        sec("Per-Class Report")
                        st.code(best.per_class_report, language="text")
                        edu("Per-class metrics","Support = number of actual samples in that class. Low support classes are harder to learn — consider collecting more data.")
        with tabs[5]:
            st.markdown('<div style="padding:8px 0;">', unsafe_allow_html=True)
            if st.button("🧠 Compute SHAP Values", key="btn_shap",
                          help="SHAP explains each prediction — may take 10–30s for large datasets"):
                with st.spinner("Computing SHAP values…"):
                    X_sample = report.X_test if report.X_test is not None else prep_result.df[prep_result.feature_cols].values[:200]
                    sv, Xs = compute_shap(best.model, X_sample, problem_type)
                if sv is not None:
                    plotly_iframe(shap_summary_chart(sv, report.feature_names, Xs, best.name, dark=dark), 480)
                    edu("Reading SHAP values",
                        "Each dot is one sample. <strong>X-axis</strong> = SHAP value (how much that feature pushed the prediction up or down). "
                        "<strong>Colour</strong> = feature value (red=high, blue=low). "
                        "Features at the top have the most impact. "
                        "Rightward shift = pushes prediction higher · Leftward = pushes lower.")
                    status("SHAP computed successfully")
                else:
                    status("SHAP not available for this model type — try Random Forest or Gradient Boosting","warn")
            st.markdown("</div>", unsafe_allow_html=True)

        # Metric explainers
        if best: render_metric_explainers(best, problem_type)

        return report, table_rows
    return None, None


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 6 — AI INSIGHTS
# ═══════════════════════════════════════════════════════════════════════════════
def step_insights(api_key, profile, prep_result, target_col, problem_type,
                  training_report, model_table_rows, eda_nar):
    step_hd("06","AI Insights & Recommendations","Gemini explains your results in plain English")
    if training_report is None:
        status("Complete Step 05 (Model Training) first","warn"); return None
    if not api_key:
        status("Add Gemini API key in sidebar to unlock AI insights","warn"); return None

    if st.button("▶ Generate AI Insights", key="btn_ins"):
        with st.spinner("🤖 Gemini analysing…"):
            gen = AIInsightsGenerator(api_key=api_key)
            ds  = {"rows":profile.shape[0],"cols":profile.shape[1],"target":target_col,
                   "problem_type":problem_type,"num_features":profile.numerical_cols[:10],
                   "cat_features":profile.categorical_cols[:10]}
            ir  = gen.generate(dataset_summary=ds, eda_insights=[],
                model_results_summary=model_table_rows or [],
                best_model_name=training_report.best_model.name,
                problem_type=problem_type,
                preprocessing_log=prep_result.steps_log if prep_result else [])

        c1, c2 = st.columns(2)
        with c1:
            sec("Dataset Analysis")
            st.markdown(f'<div class="ai-box"><div class="ai-box-hd">✦ EDA Narrative</div>{ir.eda_narrative}</div>', unsafe_allow_html=True)
        with c2:
            sec("Model Selection")
            st.markdown(f'<div class="ai-box"><div class="ai-box-hd">✦ Why This Model Won</div>{ir.model_narrative}</div>', unsafe_allow_html=True)

        sec("Actionable Recommendations")
        for i, rec in enumerate(ir.recommendations, 1):
            st.markdown(f'<div class="rec-row"><div class="rec-num">{i:02d}</div><div class="rec-text">{rec}</div></div>', unsafe_allow_html=True)
        return ir
    return None


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 7 — EXPORT
# ═══════════════════════════════════════════════════════════════════════════════
def step_export(profile, prep_result, target_col, problem_type,
                training_report, model_table_rows, insight_report, eda_result, eda_nar):
    step_hd("07","Export & Download","Take your results away")

    c1,c2,c3,c4 = st.columns(4)
    for col,icon,lbl,desc in [
        (c1,"📄","Cleaned CSV","Preprocessed data"),
        (c2,"📊","HTML Report","Interactive charts + AI insights"),
        (c3,"🖼️","Charts ZIP","All PNG visualisations"),
        (c4,"🤖","Model (.joblib)","Best model for deployment"),
    ]:
        with col:
            st.markdown(f'<div class="export-card"><div class="export-card-title">{icon} {lbl}</div><div class="export-card-desc">{desc}</div></div>', unsafe_allow_html=True)

    with c1:
        if prep_result:
            st.download_button("📄 Download CSV", df_to_csv_bytes(prep_result.df),
                               "autoinsight_clean.csv","text/csv", use_container_width=True)
        else:
            st.button("📄 CSV (preprocess first)", disabled=True, use_container_width=True)

    with c2:
        if training_report:
            png_figs = {}
            if training_report.best_model and training_report.best_model.feature_importances is not None:
                png_figs["Feature Importance"] = feature_importance_png(
                    training_report.best_model.feature_importances, training_report.best_model.name)
            png_figs["Model Comparison"] = model_comparison_png(training_report.results, problem_type)

            best_metrics = training_report.best_model.metrics if training_report.best_model else None
            html = build_html_report(
                dataset_name="dataset", shape=profile.shape, target_col=target_col,
                problem_type=problem_type, preprocessing_log=prep_result.steps_log if prep_result else [],
                eda_insights=eda_result.insights if eda_result else [],
                ai_eda_narrative=(insight_report.eda_narrative if insight_report else "") or eda_nar or "",
                model_rows=model_table_rows or [],
                best_model_name=training_report.best_model.name,
                ai_model_narrative=insight_report.model_narrative if insight_report else "",
                recommendations=insight_report.recommendations if insight_report else [],
                figures=png_figs,
                plotly_charts=None,
                best_metrics=best_metrics,
            )
            st.download_button("📊 Download Report", html.encode("utf-8"),
                               "autoinsight_report.html","text/html", use_container_width=True)
        else:
            st.button("📊 Report (train first)", disabled=True, use_container_width=True)

    with c3:
        if eda_result and eda_result.figures:
            buf = io.BytesIO()
            with zipfile.ZipFile(buf,"w") as zf:
                for name,html_str in eda_result.figures.items():
                    zf.writestr(f"{name.replace(' ','_')}.html", html_str)
            buf.seek(0)
            st.download_button("🖼️ Download Charts", buf.read(),
                               "autoinsight_charts.zip","application/zip", use_container_width=True)
        else:
            st.button("🖼️ Charts (run EDA first)", disabled=True, use_container_width=True)

    with c4:
        if training_report and training_report.best_model:
            model_bytes = export_model_bytes(training_report.best_model)
            st.download_button("🤖 Download Model", model_bytes,
                               f"{training_report.best_model.name.replace(' ','_')}.joblib",
                               "application/octet-stream", use_container_width=True)
            edu("Using the downloaded model",
                "Load with: <code>import joblib; model = joblib.load('model.joblib')</code>. "
                "Then: <code>predictions = model.predict(X_new)</code>. "
                "Make sure X_new has the same columns and scaling as your training data.")
        else:
            st.button("🤖 Model (train first)", disabled=True, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# SAMPLE INFO
# ═══════════════════════════════════════════════════════════════════════════════
def show_sample_info():
    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown('<div style="text-align:center;font-family:Familjen Grotesk,sans-serif;font-size:1.1rem;font-weight:700;color:var(--text2);padding:8px 0 20px;">No file yet — try a sample dataset</div>', unsafe_allow_html=True)
    for col,(name,task,size,desc,badge) in zip(st.columns(3),[
        ("🏠 House Prices","Regression","500 rows","Predict property value","var(--accent2)"),
        ("📱 Customer Churn","Classification","1000 rows","Predict customer churn","var(--accent3)"),
        ("🌸 Iris Species","Classification","150 rows","Classify flower species","var(--success)"),
    ]):
        with col:
            st.markdown(f"""<div style='background:var(--surface2);border:1px solid var(--border);border-radius:12px;padding:20px;text-align:center;'>
                <div style='font-family:Familjen Grotesk,sans-serif;font-size:1rem;font-weight:700;color:var(--text);margin-bottom:6px;'>{name}</div>
                <div style='display:inline-block;background:color-mix(in srgb,{badge} 12%,transparent);border:1px solid color-mix(in srgb,{badge} 30%,transparent);border-radius:99px;padding:2px 10px;font-family:JetBrains Mono,monospace;font-size:0.68rem;color:{badge};margin-bottom:8px;'>{task}</div>
                <div style='font-family:JetBrains Mono,monospace;font-size:0.7rem;color:var(--text3);margin-bottom:6px;'>{size}</div>
                <div style='font-size:0.82rem;color:var(--text2);'>{desc}</div>
            </div>""", unsafe_allow_html=True)
    st.markdown('<div style="text-align:center;margin-top:14px;font-family:JetBrains Mono,monospace;font-size:0.7rem;color:var(--text3);">Generate → python sample_data/generate.py</div>', unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════
def main():
    defaults = {"dark_mode":True,"profile":None,"target_col":None,"problem_type":None,
                "prep_result":None,"eda_result":None,"eda_nar":"",
                "training_report":None,"model_table_rows":None,"insight_report":None}
    for k,v in defaults.items():
        if k not in st.session_state: st.session_state[k] = v
    ss = st.session_state

    inject_theme(ss.dark_mode)
    api_key, new_dark = render_sidebar(ss.dark_mode)
    if new_dark != ss.dark_mode:
        ss.dark_mode = new_dark; st.rerun()

    render_hero()
    render_progress(ss)

    def card(fn, *args, **kw):
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        result = fn(*args, **kw)
        st.markdown('</div>', unsafe_allow_html=True)
        return result

    profile = card(step_upload, ss.dark_mode)
    if profile is None:
        show_sample_info(); return
    ss.profile = profile

    st.markdown("<hr>", unsafe_allow_html=True)
    target_col, problem_type = card(step_target, profile)
    ss.target_col = target_col; ss.problem_type = problem_type

    st.markdown("<hr>", unsafe_allow_html=True)
    prep = card(step_preprocess, profile, target_col, problem_type)
    if prep: ss.prep_result = prep

    st.markdown("<hr>", unsafe_allow_html=True)
    eda, eda_nar = card(step_eda, profile, ss.prep_result, target_col, problem_type, api_key, ss.dark_mode)
    if eda: ss.eda_result = eda; ss.eda_nar = eda_nar or ""

    st.markdown("<hr>", unsafe_allow_html=True)
    tr, rows = card(step_train, ss.prep_result, target_col, problem_type, ss.dark_mode)
    if tr: ss.training_report = tr; ss.model_table_rows = rows

    st.markdown("<hr>", unsafe_allow_html=True)
    ir = card(step_insights, api_key, profile, ss.prep_result, target_col, problem_type,
              ss.training_report, ss.model_table_rows, ss.eda_nar)
    if ir: ss.insight_report = ir

    st.markdown("<hr>", unsafe_allow_html=True)
    card(step_export, profile, ss.prep_result, target_col, problem_type,
         ss.training_report, ss.model_table_rows, ss.insight_report,
         ss.eda_result, ss.eda_nar)

    st.markdown('<div style="text-align:center;padding:36px 0 16px;font-family:JetBrains Mono,monospace;font-size:0.62rem;color:var(--text3);letter-spacing:0.12em;">AUTOINSIGHT AI · v3.1 · GEMINI + SCIKIT-LEARN · FOR LEARNING &amp; PRODUCTION</div>',
                unsafe_allow_html=True)


if __name__ == "__main__":
    main()
