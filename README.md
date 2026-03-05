# 🔬 AutoInsight AI — v3.1

> **Automated Data Analysis & ML Platform** · Built for students learning data science and professionals moving fast.

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35%2B-FF4B4B?style=flat-square&logo=streamlit)](https://streamlit.io)
[![Plotly](https://img.shields.io/badge/Plotly-5.20%2B-3F4F75?style=flat-square&logo=plotly)](https://plotly.com)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4%2B-F7931E?style=flat-square&logo=scikit-learn)](https://scikit-learn.org)
[![Gemini](https://img.shields.io/badge/Gemini-2.0_Flash-4285F4?style=flat-square&logo=google)](https://aistudio.google.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)

---

## ✨ What's New in v3.1

| Feature | Description |
|---------|-------------|
| 🌓 **Light / Dark Mode** | One-click toggle, full CSS variable theme engine |
| 📊 **Interactive Plotly Charts** | All EDA & model charts are fully interactive (zoom, hover, filter) |
| 🧠 **SHAP Explainability** | Per-prediction feature attribution for any tree-based model |
| 📈 **Learning Curves** | Diagnose overfitting and underfitting visually |
| 🔧 **Hyperparameter Tuning** | Optional RandomizedSearchCV for all models |
| ⚖️ **Class Imbalance Handling** | Sample-weighted training for skewed datasets |
| 📖 **Metric Explainers** | Plain-English cards explaining every metric to students |
| 🤖 **Model Export** | Download best model as `.joblib` for deployment |
| 📋 **Better HTML Report** | Executive summary, metric cards, interactive charts |
| 🔢 **Per-Class Report** | Classification report per class with support counts |

---

## 🚀 Quick Start

```bash
# 1. Clone / unzip
cd autoinsight-ai

# 2. Create virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. (Optional) Enable SHAP explainability
pip install shap

# 5. Add your free Gemini API key
mkdir -p .streamlit
echo '[secrets]
ANTHROPIC_API_KEY = ""
GEMINI_API_KEY = "AIza..."' > .streamlit/secrets.toml

# 6. Generate sample datasets
python sample_data/generate.py

# 7. Launch
streamlit run app.py
```

Open → **http://localhost:8501**

---

## 📂 Project Structure

```
autoinsight-ai/
├── app.py                    # Main Streamlit app (v3.1)
├── requirements.txt
├── config/
│   └── settings.py           # All tunable parameters
├── src/
│   ├── data_loader.py        # CSV ingestion & profiling
│   ├── preprocessor.py       # Clean · Impute · Encode · Scale
│   ├── eda.py                # EDA with Plotly interactive charts
│   ├── model_trainer.py      # Training · CV · Tuning · Imbalance · Export
│   ├── visualizer.py         # All Plotly + PNG fallback charts
│   ├── ai_insights.py        # Gemini API integration
│   └── reporter.py           # HTML report generator
├── utils/
│   └── helpers.py
├── tests/
│   ├── test_data_loader.py
│   ├── test_preprocessor.py
│   └── test_model_trainer.py
├── sample_data/
│   └── generate.py           # Creates 3 sample CSV datasets
├── docs/
│   └── architecture.md
└── .streamlit/
    └── config.toml
```

---

## 🎓 For Students

Every step includes:
- **📘 Learn More** — explains the *why*, not just the what
- **Metric explainer cards** — R², RMSE, F1, Precision, Recall in plain English
- **Chart reading guides** — how to interpret every visualisation
- **SHAP values** — understand what drove each individual prediction
- **Audit log** — every preprocessing decision is recorded and explained

---

## 💼 For Professionals

- **Hyperparameter tuning** — RandomizedSearchCV for all models
- **Class imbalance** — sample-weight correction for skewed datasets
- **SHAP** — TreeExplainer + fallback KernelExplainer
- **Learning curves** — diagnose overfitting/underfitting
- **Model export** — download `.joblib` for deployment
- **Per-class metrics** — precision, recall, F1 and support per class
- **Interactive charts** — zoom, filter, hover via Plotly
- **Executive summary** — report section for stakeholders

---

## 🤖 AI Insights (Gemini)

Get a **free Gemini API key** at [aistudio.google.com/apikey](https://aistudio.google.com/apikey) — no billing required, 1,500 requests/day free tier.

Paste it into the sidebar when running the app. Enables:
- AI-generated EDA narrative
- Model selection rationale
- 5 actionable recommendations

---

## 🌐 Deployment

### Streamlit Community Cloud (free)
1. Push to GitHub
2. Visit [share.streamlit.io](https://share.streamlit.io)
3. Add `GEMINI_API_KEY` in Secrets settings

### Docker
```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY . .
RUN pip install -r requirements.txt
EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
```

### Hugging Face Spaces
Set runtime to **Streamlit**, upload files, add `GEMINI_API_KEY` in Space secrets.

---

## 🗺 Roadmap

- [ ] Time-series detection & forecasting mode
- [ ] Automated feature engineering
- [ ] PDF export of the HTML report
- [ ] Multi-dataset comparison
- [ ] REST API endpoint for predictions

---

## 📄 License

MIT © AutoInsight AI
