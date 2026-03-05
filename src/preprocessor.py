"""
AutoInsight AI — Data Preprocessor
Handles missing values, outliers, encoding, and scaling.
Every step is logged to a human-readable audit trail.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, RobustScaler, StandardScaler

logger = logging.getLogger(__name__)

MISSING_DROP_THRESHOLD = 0.50   # Drop column if > 50 % missing
OUTLIER_IQR_FACTOR = 1.5
CATEGORICAL_UNIQUE_LIMIT = 20   # OHE only if ≤ this many unique values


@dataclass
class PreprocessingResult:
    df: pd.DataFrame
    feature_cols: List[str] = field(default_factory=list)
    target_col: Optional[str] = None
    steps_log: List[str] = field(default_factory=list)
    dropped_columns: List[str] = field(default_factory=list)
    encoded_columns: Dict[str, list] = field(default_factory=dict)  # col → new columns
    scaler: object = None
    label_encoder: Optional[LabelEncoder] = None   # for classification targets


class Preprocessor:
    """Full preprocessing pipeline producing a clean, model-ready DataFrame."""

    def __init__(
        self,
        target_col: str,
        problem_type: str,
        numerical_cols: List[str],
        categorical_cols: List[str],
        scaler_type: str = "standard",
    ):
        self.target_col = target_col
        self.problem_type = problem_type
        self.numerical_cols = [c for c in numerical_cols if c != target_col]
        self.categorical_cols = [c for c in categorical_cols if c != target_col]
        self.scaler_type = scaler_type

    def run(self, df: pd.DataFrame) -> PreprocessingResult:
        result = PreprocessingResult(df=df.copy(), target_col=self.target_col)
        log = result.steps_log

        df = result.df

        # 1 ── Drop high-missing columns ───────────────────────────────────────
        missing_ratio = df.isnull().mean()
        high_missing = missing_ratio[missing_ratio > MISSING_DROP_THRESHOLD].index.tolist()
        high_missing = [c for c in high_missing if c != self.target_col]
        if high_missing:
            df.drop(columns=high_missing, inplace=True)
            result.dropped_columns.extend(high_missing)
            log.append(
                f"✂️  Dropped {len(high_missing)} column(s) with >{int(MISSING_DROP_THRESHOLD*100)}% missing values: {high_missing}"
            )
            self.numerical_cols = [c for c in self.numerical_cols if c not in high_missing]
            self.categorical_cols = [c for c in self.categorical_cols if c not in high_missing]

        # 2 ── Impute numerical missing values ─────────────────────────────────
        num_imputed = []
        for col in self.numerical_cols:
            if col in df.columns and df[col].isnull().any():
                median_val = df[col].median()
                df[col].fillna(median_val, inplace=True)
                num_imputed.append(col)
        if num_imputed:
            log.append(f"🔢 Imputed missing numerics (median) in: {num_imputed}")

        # 3 ── Impute categorical missing values ───────────────────────────────
        cat_imputed = []
        for col in self.categorical_cols:
            if col in df.columns and df[col].isnull().any():
                mode_val = df[col].mode(dropna=True)
                fill = mode_val.iloc[0] if not mode_val.empty else "Unknown"
                df[col].fillna(fill, inplace=True)
                cat_imputed.append(col)
        if cat_imputed:
            log.append(f"🔤 Imputed missing categoricals (mode) in: {cat_imputed}")

        # 4 ── Impute target column if needed ─────────────────────────────────
        if self.target_col in df.columns and df[self.target_col].isnull().any():
            before = df[self.target_col].isnull().sum()
            df.dropna(subset=[self.target_col], inplace=True)
            log.append(f"🎯 Dropped {before} rows where target '{self.target_col}' was NaN.")

        # 5 ── Outlier capping (IQR) for numerical features ───────────────────
        capped = []
        for col in self.numerical_cols:
            if col not in df.columns:
                continue
            Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower, upper = Q1 - OUTLIER_IQR_FACTOR * IQR, Q3 + OUTLIER_IQR_FACTOR * IQR
            n_outliers = ((df[col] < lower) | (df[col] > upper)).sum()
            if n_outliers > 0:
                df[col] = df[col].clip(lower, upper)
                capped.append(f"{col} ({n_outliers} rows capped)")
        if capped:
            log.append(f"📏 Outliers capped (IQR×{OUTLIER_IQR_FACTOR}): {capped}")

        # 6 ── Encode target for classification ───────────────────────────────
        if self.problem_type == "classification" and df[self.target_col].dtype == object:
            le = LabelEncoder()
            df[self.target_col] = le.fit_transform(df[self.target_col].astype(str))
            result.label_encoder = le
            log.append(f"🏷️  Label-encoded target '{self.target_col}': {list(le.classes_)}")

        # 7 ── One-hot-encode categorical features ────────────────────────────
        cats_to_encode = []
        cats_to_drop = []
        for col in self.categorical_cols:
            if col not in df.columns:
                continue
            n_unique = df[col].nunique()
            if n_unique <= CATEGORICAL_UNIQUE_LIMIT:
                cats_to_encode.append(col)
            else:
                cats_to_drop.append(col)

        if cats_to_drop:
            df.drop(columns=cats_to_drop, inplace=True)
            result.dropped_columns.extend(cats_to_drop)
            log.append(
                f"🗑️  Dropped high-cardinality categoricals (>{CATEGORICAL_UNIQUE_LIMIT} unique): {cats_to_drop}"
            )

        if cats_to_encode:
            df = pd.get_dummies(df, columns=cats_to_encode, drop_first=True)
            log.append(f"🔀 One-hot-encoded: {cats_to_encode}")

        # 8 ── Scale numerical features ────────────────────────────────────────
        num_feat_cols = [
            c for c in self.numerical_cols
            if c in df.columns and c != self.target_col
        ]
        if num_feat_cols:
            scaler = self._build_scaler()
            df[num_feat_cols] = scaler.fit_transform(df[num_feat_cols])
            result.scaler = scaler
            log.append(f"⚖️  Scaled {len(num_feat_cols)} numerical feature(s) using {self.scaler_type}Scaler.")

        result.df = df
        result.feature_cols = [c for c in df.columns if c != self.target_col]
        log.append(f"✅ Preprocessing complete — {df.shape[0]} rows × {len(result.feature_cols)} features.")
        return result

    def _build_scaler(self):
        mapping = {
            "standard": StandardScaler,
            "minmax": MinMaxScaler,
            "robust": RobustScaler,
        }
        return mapping.get(self.scaler_type, StandardScaler)()
