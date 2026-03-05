# AutoInsight AI — Architecture

## High-Level Flow

```
┌─────────────┐     ┌──────────────┐     ┌───────────────┐
│  CSV Upload  │────▶│  DataLoader  │────▶│  DataProfile  │
└─────────────┘     └──────────────┘     └───────┬───────┘
                                                  │
                    ┌─────────────────────────────▼────────────────────────────┐
                    │                      Preprocessor                         │
                    │  Missing imputation → Outlier capping → OHE → Scaling    │
                    └─────────────────────────────┬────────────────────────────┘
                                                  │
              ┌───────────────────────────────────▼──────────────────────────────┐
              │                            EDAAnalyzer                            │
              │  Descriptive stats · Correlation matrix · 4+ Matplotlib figures   │
              └───────────────────────────────────┬──────────────────────────────┘
                                                  │
          ┌───────────────────────────────────────▼─────────────────────────────────┐
          │                             ModelTrainer                                  │
          │  Linear/Ridge/Lasso/RF/GB (regression) · LogReg/RF/SVM/GB (classif.)    │
          │  train_test_split · cross_val_score · metrics · feature importances       │
          └───────────────────────────────────────┬─────────────────────────────────┘
                                                  │
                         ┌────────────────────────▼─────────────────────────┐
                         │               AIInsightsGenerator                  │
                         │  EDA prompt → Claude API → NL narrative            │
                         │  Model prompt → Claude API → selection rationale   │
                         │  Recommendation prompt → 5 actionable items        │
                         └────────────────────────┬─────────────────────────┘
                                                  │
                                    ┌─────────────▼──────────────┐
                                    │         Reporter             │
                                    │  HTML report · CSV · ZIP    │
                                    └─────────────────────────────┘
```

## Module Responsibilities

| Module | Responsibility |
|--------|----------------|
| `data_loader.py` | File I/O, validation, column-type detection, target suggestion |
| `preprocessor.py` | Imputation, outlier capping, OHE, scaling, audit log |
| `eda.py` | Statistics + Matplotlib/Seaborn figure generation |
| `model_trainer.py` | Multi-model training, evaluation, CV, feature importance |
| `visualizer.py` | Post-training charts (comparison, FI, residuals, confusion matrix) |
| `ai_insights.py` | Anthropic API integration, prompt engineering |
| `reporter.py` | Self-contained HTML report builder, CSV export |
| `app.py` | Streamlit UI, session state management, step orchestration |

## Design Principles

1. **Every automated decision is explainable** — preprocessing steps are logged, model selection is justified.
2. **Graceful failure** — each step returns structured results with error fields; the UI surfaces readable messages.
3. **Modular & testable** — each `src/` module is independently testable with no Streamlit dependency.
4. **Separation of concerns** — UI logic lives only in `app.py`; business logic lives in `src/`.
