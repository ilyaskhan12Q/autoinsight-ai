# Changelog

## v3.1 — Current
- **Interactive Plotly charts** — all EDA and model charts fully interactive (zoom, hover, export)
- **SHAP explainability** — per-prediction feature attribution via TreeExplainer
- **Learning curves** — diagnose overfitting vs underfitting visually
- **Hyperparameter tuning** — RandomizedSearchCV for all models (optional toggle)
- **Class imbalance handling** — sample-weight correction (optional toggle)
- **Model export** — download best model as `.joblib` for deployment
- **Metric explainer cards** — plain-English definitions with progress bars for every metric
- **Per-class classification report** — precision/recall/F1/support per class
- **Better HTML report** — executive summary, metric cards, full audit trail
- **Light / Dark mode** — full CSS variable theme engine, one-click toggle
- **Progress tracker** — visual pipeline showing completed / active / pending steps
- **New fonts** — Familjen Grotesk + Nunito + JetBrains Mono
- **Education panels** — 📘 Learn More boxes on every step
- **Chart reading guides** — explain how to interpret every chart type
- **Status badges** — ✓ ok / ⚠ warn / ℹ info replace generic Streamlit alerts
- **Class imbalance early warning** — detected at upload and target selection steps
- **Feature leakage warning** — flags when one feature dominates importances

## v2.0
- Switched from Anthropic Claude to Google Gemini 2.0 Flash
- Updated model name (gemini-1.5-flash → gemini-2.0-flash)
- Redesigned dark UI with teal accent (#00D4AA)
- Syne + DM Mono + DM Sans fonts

## v1.0
- Initial release
- 7-step ML pipeline
- 5 regression + 4 classification models
- Claude-powered AI insights
- HTML report export
