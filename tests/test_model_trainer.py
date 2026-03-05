"""Tests for ModelTrainer"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import pytest
from src.model_trainer import ModelTrainer


def _regression_data(n=100):
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.normal(0, 1, n), "b": rng.normal(0, 1, n)})
    y = pd.Series(2 * X["a"] - X["b"] + rng.normal(0, 0.1, n), name="target")
    return X, y


def _classification_data(n=100):
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.normal(0, 1, n), "b": rng.normal(0, 1, n)})
    y = pd.Series((X["a"] + X["b"] > 0).astype(int), name="label")
    return X, y


def test_regression_runs():
    X, y = _regression_data()
    trainer = ModelTrainer("regression", cv_folds=2)
    report = trainer.train(X, y)
    assert report.best_model is not None
    assert "r2" in report.best_model.metrics


def test_classification_runs():
    X, y = _classification_data()
    trainer = ModelTrainer("classification", cv_folds=2)
    report = trainer.train(X, y)
    assert report.best_model is not None
    assert "f1" in report.best_model.metrics


def test_results_sorted_by_primary_metric():
    X, y = _regression_data()
    trainer = ModelTrainer("regression", cv_folds=2)
    report = trainer.train(X, y)
    r2_scores = [r.metrics.get("r2", -999) for r in report.results]
    assert r2_scores == sorted(r2_scores, reverse=True)


def test_feature_importances_available():
    X, y = _regression_data()
    trainer = ModelTrainer("regression", cv_folds=2)
    report = trainer.train(X, y)
    rf_result = next((r for r in report.results if "Random Forest" in r.name), None)
    assert rf_result is not None
    assert rf_result.feature_importances is not None
