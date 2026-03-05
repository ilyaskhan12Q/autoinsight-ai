"""Tests for Preprocessor"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import pytest
from src.preprocessor import Preprocessor


def _base_df():
    return pd.DataFrame({
        "age": [25.0, np.nan, 35.0, 40.0, 28.0],
        "salary": [50000, 60000, np.nan, 80000, 55000],
        "city": ["NY", "LA", "NY", np.nan, "LA"],
        "target": [1, 0, 1, 0, 1],
    })


def test_imputes_numerical():
    df = _base_df()
    p = Preprocessor("target", "classification", ["age", "salary"], ["city"])
    result = p.run(df)
    assert result.df["age"].isna().sum() == 0
    assert result.df["salary"].isna().sum() == 0


def test_imputes_categorical():
    df = _base_df()
    p = Preprocessor("target", "classification", ["age", "salary"], ["city"])
    result = p.run(df)
    # City should be OHE after imputation — no NaNs in resulting columns
    ohe_cols = [c for c in result.df.columns if c.startswith("city_")]
    if ohe_cols:
        assert result.df[ohe_cols].isna().sum().sum() == 0


def test_feature_cols_excludes_target():
    df = _base_df()
    p = Preprocessor("target", "regression", ["age", "salary"], ["city"])
    result = p.run(df)
    assert "target" not in result.feature_cols


def test_steps_log_not_empty():
    df = _base_df()
    p = Preprocessor("target", "regression", ["age", "salary"], ["city"])
    result = p.run(df)
    assert len(result.steps_log) > 0


def test_scaler_applied():
    df = _base_df().dropna()
    p = Preprocessor("target", "regression", ["age", "salary"], [], scaler_type="standard")
    result = p.run(df)
    assert result.scaler is not None
