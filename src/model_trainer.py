"""
AutoInsight AI — Model Trainer  v2
Adds: hyperparameter tuning (RandomizedSearchCV), class-imbalance handling,
      learning curves, model export (joblib), per-class metrics.
"""
from __future__ import annotations

import io
import logging
import time
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (GradientBoostingClassifier,
                               GradientBoostingRegressor,
                               RandomForestClassifier, RandomForestRegressor)
from sklearn.linear_model import (Lasso, LinearRegression, LogisticRegression,
                                   Ridge)
from sklearn.metrics import (accuracy_score, classification_report,
                              f1_score, mean_absolute_error,
                              mean_squared_error, precision_score, r2_score,
                              recall_score)
from sklearn.model_selection import (RandomizedSearchCV, cross_val_score,
                                      learning_curve, train_test_split)
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)

TEST_SIZE    = 0.20
RANDOM_STATE = 42
CV_FOLDS     = 5


# ── Data containers ────────────────────────────────────────────────────────────

@dataclass
class ModelResult:
    name: str
    model: Any
    metrics: Dict[str, float]             = field(default_factory=dict)
    cv_score_mean: float                  = 0.0
    cv_score_std: float                   = 0.0
    training_time_s: float                = 0.0
    feature_importances: Optional[pd.Series] = None
    best_params: Optional[Dict]           = None   # from hyperparameter search
    per_class_report: Optional[str]       = None   # classification_report string
    learning_curve_data: Optional[Dict]   = None   # train/val scores vs size


@dataclass
class TrainingReport:
    problem_type: str
    results: List[ModelResult]            = field(default_factory=list)
    best_model: Optional[ModelResult]     = None
    X_test:  Optional[np.ndarray]         = None
    y_test:  Optional[np.ndarray]         = None
    feature_names: List[str]              = field(default_factory=list)
    class_labels: Optional[List]          = None
    imbalance_handled: bool               = False


# ── Hyperparameter search spaces ───────────────────────────────────────────────

REG_PARAM_GRIDS: Dict[str, Dict] = {
    "Ridge Regression":     {"alpha": [0.01, 0.1, 1.0, 10.0, 100.0]},
    "Lasso Regression":     {"alpha": [0.001, 0.01, 0.1, 1.0]},
    "Random Forest":        {"n_estimators": [50, 100, 200],
                             "max_depth": [None, 5, 10, 20],
                             "min_samples_split": [2, 5, 10]},
    "Gradient Boosting":    {"n_estimators": [50, 100, 200],
                             "learning_rate": [0.05, 0.1, 0.2],
                             "max_depth": [3, 5, 7]},
}

CLF_PARAM_GRIDS: Dict[str, Dict] = {
    "Logistic Regression":  {"C": [0.01, 0.1, 1.0, 10.0],
                             "solver": ["lbfgs", "saga"]},
    "Random Forest":        {"n_estimators": [50, 100, 200],
                             "max_depth": [None, 5, 10, 20],
                             "min_samples_split": [2, 5, 10]},
    "SVM":                  {"C": [0.1, 1.0, 10.0],
                             "gamma": ["scale", "auto"]},
    "Gradient Boosting":    {"n_estimators": [50, 100, 200],
                             "learning_rate": [0.05, 0.1, 0.2],
                             "max_depth": [3, 5, 7]},
}


# ── Main trainer ───────────────────────────────────────────────────────────────

class ModelTrainer:
    """
    Trains and evaluates a suite of models.

    Parameters
    ----------
    problem_type        : "regression" | "classification"
    test_size           : fraction held out for test
    cv_folds            : k-fold cross-validation
    tune_hyperparams    : run RandomizedSearchCV (slower but better)
    handle_imbalance    : apply sample weights for class imbalance
    compute_learning_curve : compute learning curves for best model
    n_iter_search       : iterations for RandomizedSearchCV
    """

    def __init__(
        self,
        problem_type: str,
        test_size: float = TEST_SIZE,
        random_state: int = RANDOM_STATE,
        cv_folds: int = CV_FOLDS,
        tune_hyperparams: bool = False,
        handle_imbalance: bool = False,
        compute_lc: bool = False,
        n_iter_search: int = 10,
    ):
        self.problem_type     = problem_type
        self.test_size        = test_size
        self.random_state     = random_state
        self.cv_folds         = cv_folds
        self.tune_hyperparams = tune_hyperparams
        self.handle_imbalance = handle_imbalance
        self.compute_lc       = compute_lc
        self.n_iter_search    = n_iter_search

    # ── Public API ─────────────────────────────────────────────────────────────

    def train(self, X: pd.DataFrame, y: pd.Series) -> TrainingReport:
        report = TrainingReport(problem_type=self.problem_type,
                                feature_names=list(X.columns))

        X_arr = X.values
        y_arr = y.values

        stratify = y_arr if self.problem_type == "classification" else None
        X_train, X_test, y_train, y_test = train_test_split(
            X_arr, y_arr,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=stratify,
        )
        report.X_test = X_test
        report.y_test = y_test

        # Class labels for classification
        if self.problem_type == "classification":
            report.class_labels = sorted(set(y_arr))

        # Sample weights for imbalance
        sample_weights = None
        if self.handle_imbalance and self.problem_type == "classification":
            sample_weights = compute_sample_weight("balanced", y_train)
            report.imbalance_handled = True

        models = self._get_models()
        param_grids = REG_PARAM_GRIDS if self.problem_type == "regression" else CLF_PARAM_GRIDS

        results: List[ModelResult] = []
        for name, model in models.items():
            pg = param_grids.get(name, {})
            r = self._train_one(
                name, model, pg,
                X_train, y_train, X_test, y_test,
                list(X.columns), sample_weights
            )
            results.append(r)

        # Sort by primary metric
        primary = "r2" if self.problem_type == "regression" else "f1"
        results.sort(key=lambda r: r.metrics.get(primary, -999), reverse=True)
        report.results = results
        report.best_model = results[0] if results else None

        # Learning curves for best model
        if self.compute_lc and report.best_model:
            report.best_model.learning_curve_data = self._learning_curve(
                report.best_model.model, X_train, y_train
            )

        # Per-class classification report
        if self.problem_type == "classification" and report.best_model:
            y_pred = report.best_model.model.predict(X_test)
            report.best_model.per_class_report = classification_report(
                y_test, y_pred, zero_division=0
            )

        return report

    # ── Model catalogue ────────────────────────────────────────────────────────

    def _get_models(self) -> Dict[str, Any]:
        rs = self.random_state
        if self.problem_type == "regression":
            return {
                "Linear Regression":  LinearRegression(),
                "Ridge Regression":   Ridge(alpha=1.0),
                "Lasso Regression":   Lasso(alpha=0.01, max_iter=5000),
                "Random Forest":      RandomForestRegressor(n_estimators=100, random_state=rs, n_jobs=-1),
                "Gradient Boosting":  GradientBoostingRegressor(n_estimators=100, random_state=rs),
            }
        return {
            "Logistic Regression":  LogisticRegression(max_iter=2000, random_state=rs),
            "Random Forest":        RandomForestClassifier(n_estimators=100, random_state=rs, n_jobs=-1),
            "SVM":                  SVC(kernel="rbf", probability=True, random_state=rs),
            "Gradient Boosting":    GradientBoostingClassifier(n_estimators=100, random_state=rs),
        }

    # ── Single model ───────────────────────────────────────────────────────────

    def _train_one(self, name, model, param_grid,
                   X_train, y_train, X_test, y_test,
                   feature_names, sample_weights) -> ModelResult:
        try:
            t0 = time.time()
            best_params = None

            if self.tune_hyperparams and param_grid:
                search = RandomizedSearchCV(
                    model, param_grid,
                    n_iter=self.n_iter_search,
                    cv=min(self.cv_folds, 3),
                    scoring="r2" if self.problem_type == "regression" else "f1_weighted",
                    random_state=self.random_state,
                    n_jobs=-1,
                )
                fit_params = {}
                if sample_weights is not None and name not in ("SVM",):
                    fit_params["sample_weight"] = sample_weights
                search.fit(X_train, y_train, **fit_params)
                model = search.best_estimator_
                best_params = search.best_params_
            else:
                fit_params = {}
                if sample_weights is not None and hasattr(model, "fit"):
                    try:
                        model.fit(X_train, y_train, sample_weight=sample_weights)
                    except TypeError:
                        model.fit(X_train, y_train)
                else:
                    model.fit(X_train, y_train)

            elapsed = round(time.time() - t0, 3)
            y_pred  = model.predict(X_test)
            metrics = self._compute_metrics(y_test, y_pred)

            cv_scoring = "r2" if self.problem_type == "regression" else "f1_weighted"
            cv_scores  = cross_val_score(model, X_train, y_train,
                                         cv=self.cv_folds, scoring=cv_scoring, n_jobs=-1)
            fi = self._extract_importances(model, feature_names)

            return ModelResult(
                name=name, model=model, metrics=metrics,
                cv_score_mean=round(float(np.mean(cv_scores)), 4),
                cv_score_std=round(float(np.std(cv_scores)), 4),
                training_time_s=elapsed,
                feature_importances=fi,
                best_params=best_params,
            )
        except Exception as exc:
            logger.warning(f"Model '{name}' failed: {exc}")
            return ModelResult(name=name, model=model, metrics={"error": str(exc)})

    # ── Metrics ────────────────────────────────────────────────────────────────

    def _compute_metrics(self, y_true, y_pred) -> Dict[str, float]:
        if self.problem_type == "regression":
            mse = mean_squared_error(y_true, y_pred)
            return {
                "mse":  round(float(mse), 4),
                "rmse": round(float(np.sqrt(mse)), 4),
                "mae":  round(float(mean_absolute_error(y_true, y_pred)), 4),
                "r2":   round(float(r2_score(y_true, y_pred)), 4),
            }
        avg = "weighted"
        return {
            "accuracy":  round(float(accuracy_score(y_true, y_pred)), 4),
            "precision": round(float(precision_score(y_true, y_pred, average=avg, zero_division=0)), 4),
            "recall":    round(float(recall_score(y_true, y_pred, average=avg, zero_division=0)), 4),
            "f1":        round(float(f1_score(y_true, y_pred, average=avg, zero_division=0)), 4),
        }

    # ── Feature importances ────────────────────────────────────────────────────

    @staticmethod
    def _extract_importances(model, feature_names) -> Optional[pd.Series]:
        if hasattr(model, "feature_importances_"):
            s = pd.Series(model.feature_importances_, index=feature_names)
            return s.sort_values(ascending=False)
        if hasattr(model, "coef_"):
            coef = model.coef_.flatten() if model.coef_.ndim > 1 else model.coef_
            if len(coef) == len(feature_names):
                return pd.Series(np.abs(coef), index=feature_names).sort_values(ascending=False)
        return None

    # ── Learning curve ─────────────────────────────────────────────────────────

    def _learning_curve(self, model, X_train, y_train) -> Dict:
        try:
            scoring = "r2" if self.problem_type == "regression" else "f1_weighted"
            sizes, train_scores, val_scores = learning_curve(
                model, X_train, y_train,
                cv=min(self.cv_folds, 3),
                scoring=scoring,
                train_sizes=np.linspace(0.2, 1.0, 6),
                n_jobs=-1,
            )
            return {
                "sizes":       sizes.tolist(),
                "train_mean":  np.mean(train_scores, axis=1).tolist(),
                "train_std":   np.std(train_scores, axis=1).tolist(),
                "val_mean":    np.mean(val_scores, axis=1).tolist(),
                "val_std":     np.std(val_scores, axis=1).tolist(),
            }
        except Exception as e:
            logger.warning(f"Learning curve failed: {e}")
            return {}


# ── Model export ───────────────────────────────────────────────────────────────

def export_model_bytes(model_result: ModelResult) -> bytes:
    """Serialise a trained model to joblib bytes for download."""
    buf = io.BytesIO()
    joblib.dump(model_result.model, buf)
    buf.seek(0)
    return buf.read()
