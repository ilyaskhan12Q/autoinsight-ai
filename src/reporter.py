"""
AutoInsight AI — Report Generator  v2
Builds a polished, self-contained HTML report with embedded Plotly charts,
an executive summary, metric explainers, and full audit trail.
"""
from __future__ import annotations

import base64
import io
from datetime import datetime
from typing import Dict, List, Optional

import pandas as pd
import plotly.graph_objects as go


def df_to_csv_bytes(df: pd.DataFrame) -> bytes:
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")


def _b64_png(png_bytes: bytes) -> str:
    return base64.b64encode(png_bytes).decode()


def build_html_report(
    dataset_name: str,
    shape: tuple,
    target_col: str,
    problem_type: str,
    preprocessing_log: List[str],
    eda_insights: List[str],
    ai_eda_narrative: str,
    model_rows: List[Dict],
    best_model_name: str,
    ai_model_narrative: str,
    recommendations: List[str],
    figures: Dict[str, bytes],           # PNG bytes (fallback)
    plotly_charts: Optional[Dict[str, str]] = None,  # Plotly HTML strings
    best_metrics: Optional[Dict] = None,
    feature_importances_html: Optional[str] = None,
) -> str:
    now = datetime.now().strftime("%B %d, %Y · %H:%M")

    # ── Executive summary bullets ─────────────────────────────────────────────
    primary = "r2" if problem_type == "regression" else "f1"
    primary_label = "R²" if problem_type == "regression" else "F1 Score"
    best_score = ""
    if model_rows:
        best_row = next((r for r in model_rows if r.get("Model") == best_model_name), model_rows[0])
        best_score = best_row.get(primary, best_row.get("r2", best_row.get("f1", "N/A")))

    exec_bullets = [
        f"Dataset contains <strong>{shape[0]:,} rows</strong> and <strong>{shape[1]} columns</strong>.",
        f"Problem type: <strong>{problem_type.title()}</strong> · Target: <strong>{target_col}</strong>.",
        f"Best model: <strong>{best_model_name}</strong> with {primary_label} = <strong>{best_score}</strong>.",
    ]
    if ai_eda_narrative and not ai_eda_narrative.startswith("_"):
        first_sentence = ai_eda_narrative.split(".")[0] + "." if "." in ai_eda_narrative else ai_eda_narrative[:120]
        exec_bullets.append(first_sentence)
    if recommendations:
        exec_bullets.append(f"<strong>{len(recommendations)} recommendations</strong> generated for next steps.")

    exec_html = "".join(f"<li>{b}</li>" for b in exec_bullets)

    # ── Preprocessing log ─────────────────────────────────────────────────────
    log_html = "".join(f"<li>{s}</li>" for s in preprocessing_log) if preprocessing_log else "<li>No steps logged.</li>"

    # ── EDA insights ─────────────────────────────────────────────────────────
    eda_ins_html = "".join(f"<li>{i}</li>" for i in eda_insights) if eda_insights else "<li>No highlights.</li>"

    # ── Model table ───────────────────────────────────────────────────────────
    if model_rows:
        header_keys = list(model_rows[0].keys())
        th   = "".join(f"<th>{k}</th>" for k in header_keys)
        tbody = ""
        for row in model_rows:
            is_best = str(row.get("Model", "")) == best_model_name
            cls     = ' class="best"' if is_best else ""
            tds     = "".join(f"<td>{row.get(k,'')}</td>" for k in header_keys)
            tbody  += f"<tr{cls}>{tds}</tr>"
        model_table = f"""
        <table>
          <thead><tr>{th}</tr></thead>
          <tbody>{tbody}</tbody>
        </table>"""
    else:
        model_table = "<p>No model results available.</p>"

    # ── Metric explainer cards ────────────────────────────────────────────────
    metric_cards_html = ""
    if best_metrics:
        if problem_type == "regression":
            r2   = best_metrics.get("r2", 0)
            rmse = best_metrics.get("rmse", 0)
            mae  = best_metrics.get("mae", 0)
            r2p  = max(0, min(100, r2 * 100))
            q    = "good" if r2 > 0.75 else "warn" if r2 > 0.5 else "bad"
            metric_cards_html = f"""
            <div class="metric-grid">
              <div class="metric-card {q}">
                <div class="mc-name">R² Score</div>
                <div class="mc-val">{r2:.4f}</div>
                <div class="mc-bar"><div class="mc-fill" style="width:{r2p:.0f}%"></div></div>
                <div class="mc-desc">Model explains <strong>{r2p:.0f}%</strong> of target variance.
                  {"Strong fit." if r2>0.75 else "Moderate fit." if r2>0.5 else "Weak fit — consider more features."}</div>
              </div>
              <div class="metric-card">
                <div class="mc-name">RMSE</div>
                <div class="mc-val">{rmse:.4f}</div>
                <div class="mc-desc">Average prediction error in <strong>target units</strong>. Lower is better.</div>
              </div>
              <div class="metric-card">
                <div class="mc-name">MAE</div>
                <div class="mc-val">{mae:.4f}</div>
                <div class="mc-desc">On average, predictions are off by <strong>{mae:.4g} units</strong>.</div>
              </div>
            </div>"""
        else:
            acc  = best_metrics.get("accuracy", 0)
            f1   = best_metrics.get("f1", 0)
            prec = best_metrics.get("precision", 0)
            rec  = best_metrics.get("recall", 0)
            q    = "good" if f1 > 0.8 else "warn" if f1 > 0.6 else "bad"
            metric_cards_html = f"""
            <div class="metric-grid">
              <div class="metric-card {q}">
                <div class="mc-name">F1 Score</div>
                <div class="mc-val">{f1:.4f}</div>
                <div class="mc-bar"><div class="mc-fill" style="width:{f1*100:.0f}%"></div></div>
                <div class="mc-desc">Balanced precision/recall.
                  {"Strong." if f1>0.8 else "Moderate." if f1>0.6 else "Weak — check class balance."}</div>
              </div>
              <div class="metric-card {"good" if acc>0.8 else "warn"}">
                <div class="mc-name">Accuracy</div>
                <div class="mc-val">{acc:.1%}</div>
                <div class="mc-bar"><div class="mc-fill" style="width:{acc*100:.0f}%"></div></div>
                <div class="mc-desc"><strong>{acc:.1%}</strong> of predictions correct. Can be misleading on imbalanced data.</div>
              </div>
              <div class="metric-card">
                <div class="mc-name">Precision</div>
                <div class="mc-val">{prec:.4f}</div>
                <div class="mc-desc">Of positive predictions, <strong>{prec:.1%}</strong> were correct.</div>
              </div>
              <div class="metric-card">
                <div class="mc-name">Recall</div>
                <div class="mc-val">{rec:.4f}</div>
                <div class="mc-desc">Caught <strong>{rec:.1%}</strong> of all actual positive cases.</div>
              </div>
            </div>"""

    # ── Charts ────────────────────────────────────────────────────────────────
    charts_section = ""
    if plotly_charts:
        for title, html_str in plotly_charts.items():
            charts_section += f"""
            <div class="chart-block">
              <h3>{title}</h3>
              {html_str}
            </div>"""
    elif figures:
        for title, png in figures.items():
            b64 = _b64_png(png)
            charts_section += f"""
            <div class="chart-block">
              <h3>{title}</h3>
              <img src="data:image/png;base64,{b64}" alt="{title}" />
            </div>"""

    # ── Recommendations ───────────────────────────────────────────────────────
    recs_html = ""
    for i, rec in enumerate(recommendations, 1):
        recs_html += f"""
        <div class="rec-card">
          <div class="rec-num">{i:02d}</div>
          <div class="rec-body">{rec}</div>
        </div>"""
    if not recs_html:
        recs_html = "<p>No recommendations generated.</p>"

    # ── Full HTML ─────────────────────────────────────────────────────────────
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1.0"/>
<title>AutoInsight AI — Report</title>
<script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
<style>
@import url('https://fonts.googleapis.com/css2?family=Nunito:wght@300;400;500;600;700;800&family=Familjen+Grotesk:wght@400;500;600;700&family=JetBrains+Mono:wght@300;400;500&display=swap');

:root {{
  --bg:       #F0F4F8;
  --surface:  #FFFFFF;
  --surface2: #F8FAFC;
  --border:   #E2E8F0;
  --accent:   #0891B2;
  --accent2:  #3B82F6;
  --success:  #059669;
  --warning:  #D97706;
  --danger:   #DC2626;
  --text:     #0F172A;
  --text2:    #475569;
  --text3:    #94A3B8;
  --shadow:   0 2px 12px rgba(15,23,42,0.08);
}}
* {{ box-sizing:border-box; margin:0; padding:0; }}
body {{ font-family:'Nunito',sans-serif; background:var(--bg); color:var(--text); line-height:1.6; }}

/* ── Header ───────────────────────────────────────────────────────────────── */
header {{
  background: linear-gradient(135deg, #0F172A, #1E3A5F);
  color: white; padding: 44px 52px;
  position: relative; overflow: hidden;
}}
header::after {{
  content:''; position:absolute; top:-80px; right:-80px;
  width:320px; height:320px;
  background:radial-gradient(circle,rgba(8,145,178,0.2) 0%,transparent 70%);
}}
.header-tag {{
  font-family:'JetBrains Mono',monospace; font-size:0.68rem;
  letter-spacing:0.16em; color:#38BDF8; text-transform:uppercase;
  margin-bottom:10px;
}}
header h1 {{
  font-family:'Familjen Grotesk',sans-serif;
  font-size:2.2rem; font-weight:700; color:white;
  letter-spacing:-0.02em; margin-bottom:8px;
}}
.header-meta {{
  font-family:'JetBrains Mono',monospace;
  font-size:0.75rem; color:#94A3B8; margin-top:6px;
}}
.badges {{ display:flex; gap:8px; margin-top:16px; flex-wrap:wrap; }}
.badge {{
  background:rgba(255,255,255,0.08); border:1px solid rgba(255,255,255,0.15);
  border-radius:99px; padding:4px 12px;
  font-family:'JetBrains Mono',monospace;
  font-size:0.7rem; color:#CBD5E1; letter-spacing:0.06em;
}}

/* ── Layout ───────────────────────────────────────────────────────────────── */
main {{ max-width:1200px; margin:32px auto; padding:0 24px 80px; }}

/* ── Section card ─────────────────────────────────────────────────────────── */
.card {{
  background:var(--surface); border:1px solid var(--border);
  border-radius:16px; padding:30px 34px; margin-bottom:22px;
  box-shadow:var(--shadow);
}}
.card-title {{
  font-family:'Familjen Grotesk',sans-serif;
  font-size:1.1rem; font-weight:700; color:var(--text);
  border-left:3px solid var(--accent); padding-left:12px;
  margin-bottom:18px; display:flex; align-items:center; gap:8px;
}}

/* ── Executive summary ───────────────────────────────────────────────────── */
.exec-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(200px,1fr)); gap:14px; margin:16px 0 22px; }}
.exec-kpi {{
  background:var(--surface2); border:1px solid var(--border);
  border-radius:12px; padding:18px; text-align:center;
}}
.exec-kpi-val {{
  font-family:'Familjen Grotesk',sans-serif;
  font-size:1.6rem; font-weight:700; color:var(--accent); line-height:1;
}}
.exec-kpi-lbl {{
  font-family:'JetBrains Mono',monospace;
  font-size:0.65rem; color:var(--text3); margin-top:5px;
  text-transform:uppercase; letter-spacing:0.1em;
}}
.exec-bullets {{ padding-left:20px; }}
.exec-bullets li {{ padding:5px 0; color:var(--text2); font-size:0.92rem; }}

/* ── Log ─────────────────────────────────────────────────────────────────── */
.log-box {{
  background:#0F172A; border-radius:10px; padding:18px 20px;
  font-family:'JetBrains Mono',monospace; font-size:0.78rem;
  color:#4ADE80; line-height:1.9; max-height:280px; overflow-y:auto;
}}

/* ── AI box ──────────────────────────────────────────────────────────────── */
.ai-box {{
  background:linear-gradient(135deg,#EFF6FF,#F0FDF4);
  border:1px solid #BFDBFE; border-left:3px solid var(--accent);
  border-radius:10px; padding:18px 22px; margin:12px 0;
  font-size:0.92rem; line-height:1.8; color:var(--text2);
}}
.ai-box-hd {{
  font-family:'JetBrains Mono',monospace;
  font-size:0.65rem; color:var(--accent);
  text-transform:uppercase; letter-spacing:0.12em; margin-bottom:8px;
}}

/* ── Model table ─────────────────────────────────────────────────────────── */
.table-wrap {{ overflow-x:auto; margin:12px 0; }}
table {{ width:100%; border-collapse:collapse; font-size:0.84rem; }}
th {{ background:#0F172A; color:white; padding:10px 14px; text-align:left; font-family:'JetBrains Mono',monospace; font-size:0.7rem; letter-spacing:0.08em; text-transform:uppercase; }}
td {{ padding:9px 14px; border-bottom:1px solid var(--border); color:var(--text2); }}
tr:hover td {{ background:var(--surface2); }}
tr.best td {{ background:#F0FDF4; font-weight:700; color:var(--text); }}

/* ── Metric cards ────────────────────────────────────────────────────────── */
.metric-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(200px,1fr)); gap:12px; margin:14px 0; }}
.metric-card {{
  background:var(--surface2); border:1px solid var(--border);
  border-radius:12px; padding:16px 18px; border-top:3px solid var(--accent);
}}
.metric-card.good {{ border-top-color:var(--success); }}
.metric-card.warn {{ border-top-color:var(--warning); }}
.metric-card.bad  {{ border-top-color:var(--danger); }}
.mc-name {{ font-family:'JetBrains Mono',monospace; font-size:0.68rem; color:var(--text3); text-transform:uppercase; letter-spacing:0.1em; margin-bottom:4px; }}
.mc-val  {{ font-family:'Familjen Grotesk',sans-serif; font-size:1.5rem; font-weight:700; color:var(--text); line-height:1; margin-bottom:8px; }}
.mc-bar  {{ background:var(--border); border-radius:99px; height:4px; margin-bottom:8px; }}
.mc-fill {{ height:4px; border-radius:99px; background:var(--accent); }}
.mc-desc {{ font-size:0.8rem; color:var(--text2); line-height:1.5; }}

/* ── Charts ──────────────────────────────────────────────────────────────── */
.chart-block {{ margin:20px 0; }}
.chart-block h3 {{ font-family:'Familjen Grotesk',sans-serif; font-size:0.95rem; font-weight:600; color:var(--text2); margin-bottom:10px; }}
.chart-block img {{ max-width:100%; border-radius:10px; border:1px solid var(--border); }}

/* ── Recommendations ─────────────────────────────────────────────────────── */
.rec-card {{
  display:flex; gap:14px; align-items:flex-start;
  background:var(--surface2); border:1px solid var(--border);
  border-radius:10px; padding:14px 18px; margin:10px 0;
}}
.rec-num {{
  background:color-mix(in srgb,var(--accent) 12%,transparent);
  border:1px solid color-mix(in srgb,var(--accent) 30%,transparent);
  border-radius:6px; min-width:28px; height:28px;
  display:flex; align-items:center; justify-content:center;
  font-family:'JetBrains Mono',monospace; font-size:0.75rem;
  color:var(--accent); font-weight:700;
}}
.rec-body {{ font-size:0.88rem; color:var(--text2); line-height:1.65; padding-top:3px; }}

/* ── Insight items ────────────────────────────────────────────────────────── */
.insight {{ background:var(--surface2); border:1px solid var(--border);
  border-left:2px solid var(--accent2); border-radius:8px;
  padding:10px 14px; margin:6px 0; font-size:0.87rem; color:var(--text2); }}

/* ── Section divider ─────────────────────────────────────────────────────── */
.sec-div {{
  font-family:'JetBrains Mono',monospace; font-size:0.7rem;
  font-weight:600; color:var(--text3); text-transform:uppercase;
  letter-spacing:0.12em; margin:22px 0 10px;
  display:flex; align-items:center; gap:10px;
}}
.sec-div::after {{ content:''; flex:1; height:1px; background:var(--border); }}

/* ── Footer ──────────────────────────────────────────────────────────────── */
footer {{
  text-align:center; padding:24px;
  font-family:'JetBrains Mono',monospace;
  font-size:0.65rem; color:var(--text3); letter-spacing:0.1em;
}}
</style>
</head>
<body>

<header>
  <div class="header-tag">🔬 AutoInsight AI · Automated ML Report</div>
  <h1>Analysis Report</h1>
  <div class="header-meta">Generated on {now}</div>
  <div class="badges">
    <span class="badge">{problem_type.upper()}</span>
    <span class="badge">TARGET · {target_col}</span>
    <span class="badge">{shape[0]:,} ROWS · {shape[1]} COLS</span>
    <span class="badge">BEST · {best_model_name}</span>
  </div>
</header>

<main>

  <!-- Executive Summary -->
  <div class="card">
    <div class="card-title">📋 Executive Summary</div>
    <div class="exec-grid">
      <div class="exec-kpi"><div class="exec-kpi-val">{shape[0]:,}</div><div class="exec-kpi-lbl">Rows</div></div>
      <div class="exec-kpi"><div class="exec-kpi-val">{shape[1]}</div><div class="exec-kpi-lbl">Columns</div></div>
      <div class="exec-kpi"><div class="exec-kpi-val">{best_score}</div><div class="exec-kpi-lbl">{primary_label}</div></div>
      <div class="exec-kpi"><div class="exec-kpi-val">{best_model_name.split()[0]}</div><div class="exec-kpi-lbl">Best Model</div></div>
    </div>
    <ul class="exec-bullets">{exec_html}</ul>
  </div>

  <!-- Preprocessing -->
  <div class="card">
    <div class="card-title">🧹 Preprocessing Audit Trail</div>
    <div class="log-box">{"<br>".join(preprocessing_log) if preprocessing_log else "No steps logged."}</div>
  </div>

  <!-- EDA -->
  <div class="card">
    <div class="card-title">📊 Exploratory Data Analysis</div>
    {"".join(f'<div class="insight">{i}</div>' for i in eda_insights) if eda_insights else ""}
    {"<div class='ai-box'><div class='ai-box-hd'>✦ AI EDA Narrative</div>" + ai_eda_narrative + "</div>" if ai_eda_narrative and not ai_eda_narrative.startswith("_") else ""}
    <div class="sec-div">Visualisations</div>
    {charts_section}
  </div>

  <!-- Model Results -->
  <div class="card">
    <div class="card-title">🤖 Model Training & Evaluation</div>
    <div class="table-wrap">{model_table}</div>
    {metric_cards_html}
    {"<div class='ai-box'><div class='ai-box-hd'>✦ Model Selection Rationale</div>" + ai_model_narrative + "</div>" if ai_model_narrative and not ai_model_narrative.startswith("_") else ""}
  </div>

  <!-- Recommendations -->
  <div class="card">
    <div class="card-title">💡 AI Recommendations</div>
    {recs_html}
  </div>

</main>

<footer>AUTOINSIGHT AI · v3.0 · GEMINI + SCIKIT-LEARN · AUTOMATED ML REPORT</footer>
</body>
</html>"""
    return html
