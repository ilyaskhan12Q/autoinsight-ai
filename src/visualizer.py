"""
AutoInsight AI — Visualizer  v2
All charts are interactive Plotly figures returned as HTML strings.
Matplotlib kept only as PNG fallback for the export report.
"""
from __future__ import annotations

import io
import warnings
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ── Plotly ─────────────────────────────────────────────────────────────────────
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ── Matplotlib (PNG export only) ───────────────────────────────────────────────
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="darkgrid", palette="muted")

# ── Shared Plotly theme ────────────────────────────────────────────────────────

PLOTLY_DARK = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(13,24,41,0)",
    plot_bgcolor="rgba(13,24,41,0)",
    font=dict(family="Nunito, sans-serif", color="#94A3B8", size=12),
    colorway=["#00C9A7","#38BDF8","#A78BFA","#FBBF24","#F87171","#34D399"],
)

PLOTLY_LIGHT = dict(
    template="plotly_white",
    paper_bgcolor="rgba(255,255,255,0)",
    plot_bgcolor="rgba(248,250,252,0.8)",
    font=dict(family="Nunito, sans-serif", color="#475569", size=12),
    colorway=["#0891B2","#3B82F6","#7C3AED","#D97706","#DC2626","#059669"],
)

ACCENT      = "#00C9A7"
ACCENT_LIGHT = "#0891B2"


def _theme(dark: bool = True) -> dict:
    return PLOTLY_DARK if dark else PLOTLY_LIGHT


def _fig_html(fig: go.Figure) -> str:
    return fig.to_html(full_html=False, include_plotlyjs="cdn", config={"displayModeBar": True})


# ═══════════════════════════════════════════════════════════════════════════════
# MODEL COMPARISON
# ═══════════════════════════════════════════════════════════════════════════════

def model_comparison_chart(results, problem_type: str, dark: bool = True) -> str:
    primary = "r2" if problem_type == "regression" else "f1"
    label   = "R² Score" if problem_type == "regression" else "F1 Score (Weighted)"

    names, scores = [], []
    for r in results:
        v = r.metrics.get(primary)
        if v is not None and not isinstance(v, str):
            names.append(r.name); scores.append(v)

    if not names:
        return "<p>No model results.</p>"

    t = _theme(dark)
    colors = [t["colorway"][0] if s == max(scores) else t["colorway"][5] for s in scores]

    fig = go.Figure(go.Bar(
        x=scores, y=names, orientation="h",
        marker_color=colors,
        text=[f"{s:.4f}" for s in scores], textposition="outside",
        hovertemplate="<b>%{y}</b><br>" + label + ": %{x:.4f}<extra></extra>",
    ))
    fig.update_layout(
        **{k: v for k, v in t.items() if k != "colorway"},
        title=dict(text=f"Model Comparison — {label}", font=dict(size=15)),
        xaxis_title=label, yaxis_title="",
        xaxis=dict(range=[0, max(scores) * 1.18]),
        height=300 + len(names) * 28, margin=dict(l=20, r=20, t=50, b=20),
        showlegend=False,
    )
    return _fig_html(fig)


# ═══════════════════════════════════════════════════════════════════════════════
# CV SCORE CHART
# ═══════════════════════════════════════════════════════════════════════════════

def cv_score_chart(results, problem_type: str, dark: bool = True) -> str:
    label = "R² (CV)" if problem_type == "regression" else "F1 Weighted (CV)"
    valid = [r for r in results if not r.metrics.get("error")]
    if not valid:
        return "<p>No CV data.</p>"

    names = [r.name for r in valid]
    means = [r.cv_score_mean for r in valid]
    stds  = [r.cv_score_std  for r in valid]

    t = _theme(dark)
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=means, y=names, orientation="h",
        marker_color=t["colorway"][1],
        error_x=dict(type="data", array=stds, color=t["colorway"][4], thickness=2),
        text=[f"{m:.4f} ±{s:.4f}" for m, s in zip(means, stds)],
        textposition="outside",
        hovertemplate="<b>%{y}</b><br>CV Mean: %{x:.4f}<extra></extra>",
    ))
    fig.update_layout(
        **{k: v for k, v in t.items() if k != "colorway"},
        title=dict(text=f"Cross-Validation Stability — {label}", font=dict(size=15)),
        xaxis_title=label,
        height=300 + len(names) * 28, margin=dict(l=20, r=20, t=50, b=20),
        showlegend=False,
    )
    return _fig_html(fig)


# ═══════════════════════════════════════════════════════════════════════════════
# FEATURE IMPORTANCE
# ═══════════════════════════════════════════════════════════════════════════════

def feature_importance_chart(fi: pd.Series, model_name: str,
                              top_n: int = 15, dark: bool = True) -> str:
    fi = fi.head(top_n).sort_values()
    t  = _theme(dark)
    colors = [t["colorway"][0]] * len(fi)

    fig = go.Figure(go.Bar(
        x=fi.values, y=fi.index, orientation="h",
        marker=dict(
            color=fi.values,
            colorscale=[[0,"#1E3A5F"],[0.5,t["colorway"][1]],[1,t["colorway"][0]]],
            showscale=True, colorbar=dict(title="Importance", thickness=12),
        ),
        hovertemplate="<b>%{y}</b><br>Importance: %{x:.4f}<extra></extra>",
    ))
    fig.update_layout(
        **{k: v for k, v in t.items() if k != "colorway"},
        title=dict(text=f"Feature Importances — {model_name}", font=dict(size=15)),
        xaxis_title="Importance Score",
        height=max(350, 28 * len(fi) + 120), margin=dict(l=20, r=80, t=50, b=20),
        showlegend=False,
    )
    return _fig_html(fig)


# ═══════════════════════════════════════════════════════════════════════════════
# RESIDUAL PLOT (Regression)
# ═══════════════════════════════════════════════════════════════════════════════

def residual_plot(y_true, y_pred, model_name: str, dark: bool = True) -> str:
    residuals = np.array(y_true) - np.array(y_pred)
    t = _theme(dark)
    accent = t["colorway"][0]

    fig = make_subplots(rows=1, cols=2,
        subplot_titles=["Residuals vs Fitted", "Residual Distribution"])

    fig.add_trace(go.Scatter(
        x=np.array(y_pred), y=residuals, mode="markers",
        marker=dict(color=accent, opacity=0.5, size=5),
        hovertemplate="Fitted: %{x:.3g}<br>Residual: %{y:.3g}<extra></extra>",
        name="Residuals",
    ), row=1, col=1)
    fig.add_hline(y=0, line=dict(color="white" if dark else "#475569", dash="dash", width=1),
                  row=1, col=1)

    fig.add_trace(go.Histogram(
        x=residuals, nbinsx=35,
        marker_color=t["colorway"][1], opacity=0.75,
        hovertemplate="Residual: %{x:.3g}<br>Count: %{y}<extra></extra>",
        name="Distribution",
    ), row=1, col=2)

    fig.update_layout(
        **{k: v for k, v in t.items() if k != "colorway"},
        title=dict(text=f"Residual Analysis — {model_name}", font=dict(size=15)),
        height=380, margin=dict(l=20, r=20, t=70, b=20),
        showlegend=False,
    )
    return _fig_html(fig)


# ═══════════════════════════════════════════════════════════════════════════════
# CONFUSION MATRIX
# ═══════════════════════════════════════════════════════════════════════════════

def confusion_matrix_chart(y_true, y_pred, model_name: str,
                            labels=None, dark: bool = True) -> str:
    from sklearn.metrics import confusion_matrix as sk_cm
    cm     = sk_cm(y_true, y_pred, labels=labels)
    labels = [str(l) for l in (labels if labels is not None else sorted(set(y_true)))]
    t      = _theme(dark)

    # Normalised for annotation
    cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-9)
    annotations = [[f"{cm[i][j]}<br>({cm_norm[i][j]:.0%})" for j in range(len(labels))]
                    for i in range(len(labels))]

    fig = go.Figure(go.Heatmap(
        z=cm, x=labels, y=labels,
        colorscale=[[0,"#0A1628"],[0.5,t["colorway"][1]],[1,t["colorway"][0]]],
        text=annotations, texttemplate="%{text}",
        hovertemplate="Actual: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>",
        showscale=True,
    ))
    fig.update_layout(
        **{k: v for k, v in t.items() if k != "colorway"},
        title=dict(text=f"Confusion Matrix — {model_name}", font=dict(size=15)),
        xaxis_title="Predicted", yaxis_title="Actual",
        xaxis=dict(side="bottom"),
        height=max(380, 70 * len(labels) + 120),
        margin=dict(l=20, r=20, t=60, b=60),
    )
    return _fig_html(fig)


# ═══════════════════════════════════════════════════════════════════════════════
# LEARNING CURVE
# ═══════════════════════════════════════════════════════════════════════════════

def learning_curve_chart(lc_data: dict, model_name: str, dark: bool = True) -> str:
    if not lc_data or not lc_data.get("sizes"):
        return "<p>No learning curve data available.</p>"

    sizes      = lc_data["sizes"]
    train_mean = lc_data["train_mean"]
    train_std  = lc_data["train_std"]
    val_mean   = lc_data["val_mean"]
    val_std    = lc_data["val_std"]
    t          = _theme(dark)

    def _band(x, mean, std, color, name):
        upper = [m + s for m, s in zip(mean, std)]
        lower = [m - s for m, s in zip(mean, std)]
        return [
            go.Scatter(x=x + x[::-1], y=upper + lower[::-1],
                       fill="toself", fillcolor=color.replace(")", ",0.15)").replace("rgb","rgba"),
                       line=dict(color="rgba(0,0,0,0)"), showlegend=False, hoverinfo="skip"),
            go.Scatter(x=x, y=mean, mode="lines+markers",
                       name=name, line=dict(color=color, width=2),
                       marker=dict(size=7),
                       hovertemplate=f"{name}: %{{y:.4f}} ±{0:.4f}<extra></extra>"),
        ]

    fig = go.Figure()
    for trace in _band(sizes, train_mean, train_std, t["colorway"][0], "Training Score"):
        fig.add_trace(trace)
    for trace in _band(sizes, val_mean, val_std, t["colorway"][1], "Validation Score"):
        fig.add_trace(trace)

    fig.update_layout(
        **{k: v for k, v in t.items() if k != "colorway"},
        title=dict(text=f"Learning Curve — {model_name}", font=dict(size=15)),
        xaxis_title="Training Set Size", yaxis_title="Score",
        height=380, margin=dict(l=20, r=20, t=60, b=40),
        legend=dict(orientation="h", y=1.08),
    )
    return _fig_html(fig)


# ═══════════════════════════════════════════════════════════════════════════════
# SHAP SUMMARY
# ═══════════════════════════════════════════════════════════════════════════════

def shap_summary_chart(shap_values, feature_names: List[str],
                        X_sample, model_name: str, dark: bool = True) -> str:
    """Build an interactive SHAP beeswarm-style plot using Plotly."""
    try:
        vals = np.array(shap_values)
        if vals.ndim == 3:          # multi-class: take mean abs over classes
            vals = np.mean(np.abs(vals), axis=0)

        mean_abs = np.mean(np.abs(vals), axis=0)
        idx      = np.argsort(mean_abs)[-15:][::-1]
        top_feats = [feature_names[i] for i in idx]
        top_shap  = vals[:, idx]
        top_x     = np.array(X_sample)[:, idx] if hasattr(X_sample, "__len__") else None

        t = _theme(dark)
        fig = go.Figure()

        for fi, fname in enumerate(top_feats):
            sv = top_shap[:, fi]
            fv = top_x[:, fi] if top_x is not None else np.zeros(len(sv))
            fig.add_trace(go.Scatter(
                x=sv,
                y=[fname] * len(sv),
                mode="markers",
                marker=dict(
                    color=fv, colorscale="RdBu_r",
                    size=4, opacity=0.6, showscale=(fi == 0),
                    colorbar=dict(title="Feature Value", thickness=12) if fi == 0 else None,
                ),
                hovertemplate=f"<b>{fname}</b><br>SHAP: %{{x:.4f}}<extra></extra>",
                name=fname, showlegend=False,
            ))

        fig.add_vline(x=0, line=dict(dash="dash", color="white" if dark else "#94A3B8", width=1))
        fig.update_layout(
            **{k: v for k, v in t.items() if k != "colorway"},
            title=dict(text=f"SHAP Values — {model_name}", font=dict(size=15)),
            xaxis_title="SHAP Value (impact on prediction)",
            height=max(400, 30 * min(len(top_feats), 15) + 150),
            margin=dict(l=20, r=80, t=60, b=40),
        )
        return _fig_html(fig)
    except Exception as e:
        return f"<p>SHAP chart error: {e}</p>"


def compute_shap(model, X_sample, problem_type: str):
    """Compute SHAP values. Returns (shap_values, explainer) or (None, None)."""
    try:
        import shap
        n = min(200, len(X_sample))
        Xs = X_sample[:n] if hasattr(X_sample, "__getitem__") else X_sample

        model_type = type(model).__name__
        if "Forest" in model_type or "Boosting" in model_type or "Tree" in model_type:
            explainer = shap.TreeExplainer(model)
            sv = explainer.shap_values(Xs)
        else:
            bg = shap.maskers.Independent(Xs, max_samples=50)
            explainer = shap.Explainer(model.predict, bg)
            sv = explainer(Xs).values
        return sv, Xs
    except Exception as e:
        return None, None


# ═══════════════════════════════════════════════════════════════════════════════
# EDA CHARTS (Plotly versions)
# ═══════════════════════════════════════════════════════════════════════════════

def eda_correlation_heatmap(corr: pd.DataFrame, dark: bool = True) -> str:
    t = _theme(dark)
    fig = go.Figure(go.Heatmap(
        z=corr.values,
        x=list(corr.columns), y=list(corr.index),
        colorscale="RdBu_r", zmid=0, zmin=-1, zmax=1,
        text=np.round(corr.values, 2),
        texttemplate="%{text}" if len(corr) <= 15 else "",
        hovertemplate="<b>%{x} × %{y}</b><br>r = %{z:.3f}<extra></extra>",
        colorbar=dict(title="r", thickness=14),
    ))
    fig.update_layout(
        **{k: v for k, v in t.items() if k != "colorway"},
        title=dict(text="Correlation Heatmap", font=dict(size=15)),
        height=max(450, 35 * len(corr) + 100),
        margin=dict(l=20, r=20, t=60, b=60),
    )
    return _fig_html(fig)


def eda_distributions(df: pd.DataFrame, numerical_cols: list,
                       dark: bool = True, max_cols: int = 12) -> str:
    cols = [c for c in numerical_cols if c in df.columns][:max_cols]
    if not cols:
        return "<p>No numerical features.</p>"

    n_cols = min(3, len(cols))
    n_rows = (len(cols) + n_cols - 1) // n_cols
    t      = _theme(dark)

    fig = make_subplots(rows=n_rows, cols=n_cols,
                        subplot_titles=cols, vertical_spacing=0.1)
    for i, col in enumerate(cols):
        r, c = divmod(i, n_cols)
        fig.add_trace(go.Histogram(
            x=df[col].dropna(), nbinsx=30,
            marker_color=t["colorway"][i % len(t["colorway"])],
            opacity=0.8, name=col, showlegend=False,
            hovertemplate=col + ": %{x}<br>Count: %{y}<extra></extra>",
        ), row=r+1, col=c+1)

    fig.update_layout(
        **{k: v for k, v in t.items() if k != "colorway"},
        title=dict(text="Feature Distributions", font=dict(size=15)),
        height=260 * n_rows + 80, margin=dict(l=10, r=10, t=60, b=20),
        showlegend=False,
    )
    return _fig_html(fig)


def eda_target_distribution(df: pd.DataFrame, target_col: str,
                              problem_type: str, dark: bool = True) -> str:
    t      = _theme(dark)
    series = df[target_col].dropna()
    accent = t["colorway"][0]

    if problem_type == "regression":
        fig = go.Figure()
        fig.add_trace(go.Histogram(x=series, nbinsx=40, marker_color=accent,
                                   opacity=0.8, name="Count"))
        # KDE overlay approximation
        from scipy import stats as sp_stats
        kde_x = np.linspace(series.min(), series.max(), 200)
        kde_y = sp_stats.gaussian_kde(series)(kde_x) * len(series) * (series.max() - series.min()) / 40
        fig.add_trace(go.Scatter(x=kde_x, y=kde_y, mode="lines",
                                  line=dict(color=t["colorway"][1], width=2), name="KDE"))
    else:
        vc = series.value_counts()
        pct = (vc / vc.sum() * 100).round(1)
        fig = go.Figure(go.Bar(
            x=vc.index.astype(str), y=vc.values,
            marker_color=t["colorway"][:len(vc)],
            text=[f"{v} ({p}%)" for v, p in zip(vc.values, pct)],
            textposition="outside",
            hovertemplate="Class: %{x}<br>Count: %{y}<extra></extra>",
        ))

    fig.update_layout(
        **{k: v for k, v in t.items() if k != "colorway"},
        title=dict(text=f"Target Distribution — {target_col}", font=dict(size=15)),
        xaxis_title=target_col, yaxis_title="Count",
        height=360, margin=dict(l=20, r=20, t=60, b=40),
        showlegend=problem_type == "regression",
    )
    return _fig_html(fig)


def eda_feature_vs_target(df: pd.DataFrame, numerical_cols: list,
                           target_col: str, problem_type: str,
                           dark: bool = True, max_cols: int = 9) -> str:
    cols   = [c for c in numerical_cols if c in df.columns and c != target_col][:max_cols]
    if not cols:
        return "<p>No features to plot.</p>"

    n_cols = min(3, len(cols))
    n_rows = (len(cols) + n_cols - 1) // n_cols
    t      = _theme(dark)

    fig = make_subplots(rows=n_rows, cols=n_cols,
                        subplot_titles=[f"{c} vs {target_col}" for c in cols],
                        vertical_spacing=0.12)
    for i, col in enumerate(cols):
        r, c_idx = divmod(i, n_cols)
        color = t["colorway"][i % len(t["colorway"])]
        if problem_type == "regression":
            fig.add_trace(go.Scatter(
                x=df[col], y=df[target_col], mode="markers",
                marker=dict(color=color, size=4, opacity=0.5),
                hovertemplate=col + ": %{x:.3g}<br>" + target_col + ": %{y:.3g}<extra></extra>",
                name=col, showlegend=False,
            ), row=r+1, col=c_idx+1)
        else:
            for j, cls in enumerate(sorted(df[target_col].unique())):
                mask = df[target_col] == cls
                fig.add_trace(go.Box(
                    y=df.loc[mask, col], name=str(cls),
                    marker_color=t["colorway"][j % len(t["colorway"])],
                    showlegend=(i == 0), legendgroup=str(cls),
                    hovertemplate=col + ": %{y:.3g}<extra></extra>",
                ), row=r+1, col=c_idx+1)

    fig.update_layout(
        **{k: v for k, v in t.items() if k != "colorway"},
        title=dict(text="Feature vs Target", font=dict(size=15)),
        height=280 * n_rows + 80, margin=dict(l=10, r=10, t=60, b=20),
    )
    return _fig_html(fig)


def eda_box_plots(df: pd.DataFrame, numerical_cols: list,
                   dark: bool = True, max_cols: int = 12) -> str:
    cols   = [c for c in numerical_cols if c in df.columns][:max_cols]
    if not cols:
        return "<p>No numerical features.</p>"

    n_cols = min(4, len(cols))
    n_rows = (len(cols) + n_cols - 1) // n_cols
    t      = _theme(dark)

    fig = make_subplots(rows=n_rows, cols=n_cols,
                        subplot_titles=cols, vertical_spacing=0.12)
    for i, col in enumerate(cols):
        r, c = divmod(i, n_cols)
        fig.add_trace(go.Box(
            y=df[col].dropna(),
            name=col, showlegend=False,
            marker_color=t["colorway"][i % len(t["colorway"])],
            hovertemplate=col + "<br>%{y:.3g}<extra></extra>",
        ), row=r+1, col=c+1)

    fig.update_layout(
        **{k: v for k, v in t.items() if k != "colorway"},
        title=dict(text="Box Plots — Outlier Overview", font=dict(size=15)),
        height=260 * n_rows + 80, margin=dict(l=10, r=10, t=60, b=20),
        showlegend=False,
    )
    return _fig_html(fig)


# ═══════════════════════════════════════════════════════════════════════════════
# PNG FALLBACK (for HTML report export)
# ═══════════════════════════════════════════════════════════════════════════════

def _fig_to_bytes(fig: plt.Figure) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=90, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf.read()


def model_comparison_png(results, problem_type: str) -> bytes:
    primary = "r2" if problem_type == "regression" else "f1"
    label   = "R²" if problem_type == "regression" else "F1"
    names, scores = [], []
    for r in results:
        v = r.metrics.get(primary)
        if v is not None and not isinstance(v, str):
            names.append(r.name); scores.append(v)
    if not names:
        fig, ax = plt.subplots(figsize=(5,2)); ax.text(.5,.5,"No data",ha="center"); ax.axis("off")
        return _fig_to_bytes(fig)
    fig, ax = plt.subplots(figsize=(9, 3 + len(names) * 0.4))
    colors = ["#00C9A7" if s == max(scores) else "#1E3A5F" for s in scores]
    ax.barh(names, scores, color=colors, edgecolor="none")
    ax.set_xlabel(label); ax.set_title(f"Model Comparison — {label}", fontsize=12)
    plt.tight_layout()
    return _fig_to_bytes(fig)


def feature_importance_png(fi: pd.Series, model_name: str, top_n: int = 12) -> bytes:
    fi = fi.head(top_n).sort_values()
    fig, ax = plt.subplots(figsize=(8, max(4, len(fi) * 0.4)))
    fi.plot.barh(ax=ax, color="#00C9A7")
    ax.set_title(f"Feature Importances — {model_name}", fontsize=12)
    plt.tight_layout()
    return _fig_to_bytes(fig)
