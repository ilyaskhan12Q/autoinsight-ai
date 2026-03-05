"""
AutoInsight AI — EDA Analyzer  v2
Returns Plotly interactive HTML strings for all figures.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from src.visualizer import (
    eda_box_plots,
    eda_correlation_heatmap,
    eda_distributions,
    eda_feature_vs_target,
    eda_target_distribution,
)


@dataclass
class EDAResult:
    descriptive_stats:  pd.DataFrame         = field(default_factory=pd.DataFrame)
    correlation_matrix: pd.DataFrame         = field(default_factory=pd.DataFrame)
    figures: Dict[str, str]                  = field(default_factory=dict)   # name → Plotly HTML
    insights: List[str]                      = field(default_factory=list)


class EDAAnalyzer:
    def __init__(self, df, target_col, numerical_cols, categorical_cols, problem_type, dark=True):
        self.df           = df
        self.target       = target_col
        self.numerical    = [c for c in numerical_cols if c in df.columns]
        self.categorical  = [c for c in categorical_cols if c in df.columns]
        self.problem_type = problem_type
        self.dark         = dark

    def run(self) -> EDAResult:
        result = EDAResult()
        result.descriptive_stats  = self._descriptive_stats()
        result.correlation_matrix = self._correlation_matrix()
        result.insights           = self._quick_insights(result.correlation_matrix)

        figs: Dict[str, str] = {}

        if not result.correlation_matrix.empty:
            figs["Correlation Heatmap"] = eda_correlation_heatmap(
                result.correlation_matrix, dark=self.dark)

        if self.numerical:
            figs["Feature Distributions"] = eda_distributions(
                self.df, self.numerical, dark=self.dark)

        if self.target in self.df.columns:
            figs["Target Distribution"] = eda_target_distribution(
                self.df, self.target, self.problem_type, dark=self.dark)
            if self.numerical:
                figs["Feature vs Target"] = eda_feature_vs_target(
                    self.df, self.numerical, self.target,
                    self.problem_type, dark=self.dark)

        if self.numerical:
            figs["Box Plots (Outliers)"] = eda_box_plots(
                self.df, self.numerical, dark=self.dark)

        result.figures = figs
        return result

    # ── helpers ───────────────────────────────────────────────────────────────

    def _descriptive_stats(self) -> pd.DataFrame:
        num_cols = [c for c in self.numerical if c in self.df.columns]
        if not num_cols:
            return pd.DataFrame()
        stats = self.df[num_cols].describe().T
        stats["missing_%"] = (self.df[num_cols].isnull().mean() * 100).round(2)
        stats["skewness"]  = self.df[num_cols].skew().round(3)
        stats["kurtosis"]  = self.df[num_cols].kurt().round(3)
        return stats.round(4)

    def _correlation_matrix(self) -> pd.DataFrame:
        num_df = self.df.select_dtypes(include=[np.number])
        if num_df.shape[1] < 2:
            return pd.DataFrame()
        return num_df.corr().round(3)

    def _quick_insights(self, corr: pd.DataFrame) -> List[str]:
        insights = []
        if corr.empty or self.target not in corr.columns:
            return insights

        target_corr = corr[self.target].drop(self.target).abs().sort_values(ascending=False)
        for feat, val in target_corr.head(3).items():
            direction = "positively" if corr[self.target][feat] > 0 else "negatively"
            insights.append(
                f"<strong>{feat}</strong> is {direction} correlated with the target "
                f"(r = {corr[self.target][feat]:.3f})."
            )

        cols = corr.columns.tolist()
        for i in range(len(cols)):
            for j in range(i+1, len(cols)):
                if cols[i] == self.target or cols[j] == self.target:
                    continue
                if abs(corr.iloc[i, j]) > 0.85:
                    insights.append(
                        f"⚠️ Potential multicollinearity: "
                        f"<strong>{cols[i]}</strong> & <strong>{cols[j]}</strong> "
                        f"(r = {corr.iloc[i,j]:.2f}). Consider removing one."
                    )
        return insights
