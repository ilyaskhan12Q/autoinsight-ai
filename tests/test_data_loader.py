"""Tests for DataLoader"""
import io
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd
import pytest
from src.data_loader import DataLoader


def _make_csv(data: dict) -> io.BytesIO:
    df = pd.DataFrame(data)
    buf = io.BytesIO()
    df.to_csv(buf, index=False)
    buf.seek(0)
    return buf


def test_basic_load():
    buf = _make_csv({"age": [25, 30, 35], "salary": [50000, 60000, 70000], "target": [0, 1, 0]})
    loader = DataLoader()
    profile = loader.load(buf)
    assert not profile.validation_errors
    assert profile.shape == (3, 3)


def test_numerical_detection():
    buf = _make_csv({"a": [1.0, 2.0], "b": [3.0, 4.0], "label": [0, 1]})
    profile = DataLoader().load(buf)
    assert "a" in profile.numerical_cols
    assert "b" in profile.numerical_cols


def test_categorical_detection():
    buf = _make_csv({"name": ["Alice", "Bob"], "city": ["NY", "LA"], "price": [100, 200]})
    profile = DataLoader().load(buf)
    assert "name" in profile.categorical_cols or "city" in profile.categorical_cols


def test_empty_file():
    buf = io.BytesIO(b"")
    profile = DataLoader().load(buf)
    assert profile.validation_errors


def test_suggested_target_keyword():
    buf = _make_csv({"feature1": [1, 2], "feature2": [3, 4], "price": [100, 200]})
    profile = DataLoader().load(buf)
    assert profile.suggested_target == "price"


def test_problem_type_regression():
    buf = _make_csv({"x": range(50), "price": range(100, 150)})
    profile = DataLoader().load(buf)
    assert profile.problem_type == "regression"


def test_problem_type_classification():
    buf = _make_csv({"x": range(20), "label": [0, 1] * 10})
    profile = DataLoader().load(buf)
    assert profile.problem_type == "classification"
