# Contributing to AutoInsight AI

Thank you for considering a contribution! 🎉

## How to contribute

### Reporting bugs
Open an issue with the **bug** label. Include:
- Python version
- Steps to reproduce
- Expected vs actual behaviour
- CSV sample (anonymised) if relevant

### Suggesting features
Open an issue with the **enhancement** label and describe your use case.

### Submitting a Pull Request

1. **Fork** the repo and create a branch: `git checkout -b feat/your-feature`
2. **Write tests** for any new logic in `tests/`
3. **Run tests** locally: `pytest tests/ -v`
4. **Follow the code style** — we use `black` and `isort`
5. Open a **Pull Request** with a clear title and description

### Code style

```bash
pip install black isort
black src/ app.py
isort src/ app.py
```

### Commit conventions

We follow [Conventional Commits](https://www.conventionalcommits.org/):

```
feat: add SHAP explainability support
fix: handle empty target column edge case
docs: update deployment section in README
test: add preprocessor unit tests
```

## Development setup

```bash
git clone https://github.com/ilyaskhan12Q/autoinsight-ai.git
cd autoinsight-ai
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install pytest black isort
python sample_data/generate.py
streamlit run app.py
```

## Questions?

Open a [Discussion](https://github.com/yourusername/autoinsight-ai/discussions) — we're happy to help!
