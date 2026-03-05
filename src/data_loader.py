"""
AutoInsight AI — Data Loader & Validator
Handles CSV ingestion, column-type detection, and target-variable suggestion.
"""

from __future__ import annotations

import io
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ── Result container ──────────────────────────────────────────────────────────

@dataclass
class DataProfile:
    df: pd.DataFrame
    numerical_cols: List[str] = field(default_factory=list)
    categorical_cols: List[str] = field(default_factory=list)
    datetime_cols: List[str] = field(default_factory=list)
    suggested_target: Optional[str] = None
    problem_type: Optional[str] = None          # "regression" | "classification"
    validation_errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    shape: Tuple[int, int] = (0, 0)
    missing_summary: Dict[str, float] = field(default_factory=dict)


# ── Main class ────────────────────────────────────────────────────────────────

class DataLoader:
    """Loads a CSV from a Streamlit UploadedFile or file-like object,
    validates its structure, and produces a DataProfile."""

    MAX_FILE_BYTES = 50 * 1024 * 1024   # 50 MB

    def load(self, file_obj) -> DataProfile:
        """Entry point: validate, parse, profile."""
        profile = DataProfile(df=pd.DataFrame())

        # ── 1. Basic file validation ──────────────────────────────────────────
        raw_bytes = self._read_bytes(file_obj, profile)
        if profile.validation_errors:
            return profile

        # ── 2. Parse CSV ──────────────────────────────────────────────────────
        df = self._parse_csv(raw_bytes, profile)
        if profile.validation_errors:
            return profile

        profile.df = df
        profile.shape = df.shape

        # ── 3. Detect column types ────────────────────────────────────────────
        self._detect_column_types(profile)

        # ── 4. Missing-value summary ──────────────────────────────────────────
        profile.missing_summary = {
            col: round(df[col].isna().mean() * 100, 2)
            for col in df.columns
            if df[col].isna().any()
        }

        # ── 5. Suggest target column ──────────────────────────────────────────
        profile.suggested_target = self._suggest_target(profile)

        # ── 6. Detect problem type ────────────────────────────────────────────
        if profile.suggested_target:
            profile.problem_type = self._detect_problem_type(
                df[profile.suggested_target]
            )

        return profile

    # ── helpers ───────────────────────────────────────────────────────────────

    def _read_bytes(self, file_obj, profile: DataProfile) -> bytes:
        try:
            raw = file_obj.read() if hasattr(file_obj, "read") else open(file_obj, "rb").read()
        except Exception as exc:
            profile.validation_errors.append(f"Cannot read file: {exc}")
            return b""

        if len(raw) == 0:
            profile.validation_errors.append("Uploaded file is empty.")
        elif len(raw) > self.MAX_FILE_BYTES:
            profile.validation_errors.append(
                f"File size exceeds 50 MB limit ({len(raw)/1e6:.1f} MB)."
            )
        return raw

    def _parse_csv(self, raw: bytes, profile: DataProfile) -> pd.DataFrame:
        try:
            df = pd.read_csv(io.BytesIO(raw))
        except Exception as exc:
            profile.validation_errors.append(f"CSV parse error: {exc}")
            return pd.DataFrame()

        if df.empty:
            profile.validation_errors.append("CSV has no data rows.")
        if df.columns.duplicated().any():
            profile.validation_errors.append("CSV has duplicate column headers.")

        # Unnamed index columns
        unnamed = [c for c in df.columns if str(c).startswith("Unnamed:")]
        if unnamed:
            df.drop(columns=unnamed, inplace=True)
            profile.warnings.append(
                f"Dropped {len(unnamed)} unnamed index column(s): {unnamed}"
            )

        if len(df.columns) < 2:
            profile.validation_errors.append(
                "Dataset must have at least 2 columns."
            )

        return df

    def _detect_column_types(self, profile: DataProfile) -> None:
        df = profile.df
        for col in df.columns:
            # Try datetime
            if df[col].dtype == object:
                try:
                    parsed = pd.to_datetime(df[col], infer_datetime_format=True, errors="raise")
                    df[col] = parsed
                    profile.datetime_cols.append(col)
                    continue
                except Exception:
                    pass

            if pd.api.types.is_datetime64_any_dtype(df[col]):
                profile.datetime_cols.append(col)
            elif pd.api.types.is_numeric_dtype(df[col]):
                profile.numerical_cols.append(col)
            else:
                profile.categorical_cols.append(col)

    @staticmethod
    def _suggest_target(profile: DataProfile) -> Optional[str]:
        """Heuristically pick the most likely target column."""
        target_keywords = [
            "target", "label", "output", "result", "class", "y",
            "price", "salary", "score", "sales", "revenue", "churn",
            "survived", "diagnosis", "outcome", "response",
        ]
        df = profile.df
        columns_lower = {c.lower(): c for c in df.columns}

        # Keyword match
        for kw in target_keywords:
            if kw in columns_lower:
                return columns_lower[kw]

        # Last numerical column as fallback
        if profile.numerical_cols:
            return profile.numerical_cols[-1]

        return None

    @staticmethod
    def _detect_problem_type(series: pd.Series) -> str:
        """Decide regression vs. classification from the target series."""
        n_unique = series.nunique()
        if pd.api.types.is_numeric_dtype(series):
            # Treat as classification if very few unique values
            return "classification" if n_unique <= 10 else "regression"
        return "classification"
