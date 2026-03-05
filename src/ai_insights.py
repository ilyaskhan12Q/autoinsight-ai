"""
AutoInsight AI — AI Insights Generator
Calls the Google Gemini API to produce natural-language explanations
of EDA findings, model results, and actionable recommendations.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import requests

logger = logging.getLogger(__name__)

GEMINI_MODEL = "gemini-2.5-flash-lite"
GEMINI_API_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"


@dataclass
class InsightReport:
    eda_narrative: str = ""
    model_narrative: str = ""
    recommendations: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    raw_response: str = ""


class AIInsightsGenerator:
    """Uses Claude to generate human-readable insights from analysis results."""

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key   # passed from UI (st.secrets or manual input)

    # ── Public ────────────────────────────────────────────────────────────────

    def generate(
        self,
        dataset_summary: Dict[str, Any],
        eda_insights: List[str],
        model_results_summary: List[Dict],
        best_model_name: str,
        problem_type: str,
        preprocessing_log: List[str],
    ) -> InsightReport:
        report = InsightReport()

        eda_prompt = self._build_eda_prompt(
            dataset_summary, eda_insights, preprocessing_log
        )
        model_prompt = self._build_model_prompt(
            model_results_summary, best_model_name, problem_type
        )

        report.eda_narrative = self._call_claude(eda_prompt)
        report.model_narrative = self._call_claude(model_prompt)
        report.recommendations = self._parse_recommendations(
            self._call_claude(self._build_recommendation_prompt(
                dataset_summary, model_results_summary, best_model_name, problem_type
            ))
        )
        return report

    # ── Prompt builders ───────────────────────────────────────────────────────

    @staticmethod
    def _build_eda_prompt(
        summary: Dict,
        eda_insights: List[str],
        preprocessing_log: List[str],
    ) -> str:
        return f"""You are an expert data scientist writing a concise, clear EDA narrative for a non-technical audience.

Dataset Overview:
- Rows: {summary.get('rows', 'N/A')}
- Columns: {summary.get('cols', 'N/A')}
- Target: {summary.get('target', 'N/A')}
- Problem type: {summary.get('problem_type', 'N/A')}
- Numerical features: {summary.get('num_features', [])}
- Categorical features: {summary.get('cat_features', [])}

Preprocessing steps taken:
{chr(10).join(preprocessing_log) if preprocessing_log else 'No major preprocessing needed.'}

Statistical insights found:
{chr(10).join(eda_insights) if eda_insights else 'No strong correlations detected.'}

Write a 3–5 sentence plain-English narrative explaining:
1. What the dataset is about (inferred from column names)
2. Key patterns and correlations found
3. Any data quality issues addressed

Be specific, insightful, and avoid jargon. Do NOT use bullet points — write in flowing paragraphs."""

    @staticmethod
    def _build_model_prompt(
        results: List[Dict],
        best_name: str,
        problem_type: str,
    ) -> str:
        results_text = json.dumps(results, indent=2)
        return f"""You are an expert ML engineer explaining model evaluation results to a non-technical audience.

Problem type: {problem_type}
Best performing model: {best_name}

Model results:
{results_text}

Write a 3–5 sentence explanation covering:
1. Why {best_name} performed best
2. What the metrics mean in practical terms
3. Any trade-offs between the models (e.g., speed vs. accuracy)

Use plain English. No bullet points. Be concise and specific."""

    @staticmethod
    def _build_recommendation_prompt(
        summary: Dict,
        results: List[Dict],
        best_name: str,
        problem_type: str,
    ) -> str:
        return f"""You are a senior data scientist. Based on this analysis:

Dataset: {summary.get('rows')} rows, {summary.get('cols')} columns
Problem: {problem_type}
Best model: {best_name}
Model results: {json.dumps(results[:3], indent=2)}

Provide exactly 5 actionable recommendations as a numbered list (1. ... 2. ... etc.) covering:
- Feature engineering ideas
- Data quality improvements
- Model improvement strategies
- Risks or limitations to be aware of
- Next steps for deployment or further analysis

Keep each recommendation to 1–2 sentences. Be specific."""

    # ── API caller ────────────────────────────────────────────────────────────

    def _call_claude(self, prompt: str) -> str:
        """Alias kept for compatibility — routes to Gemini."""
        return self._call_gemini(prompt)

    def _call_gemini(self, prompt: str) -> str:
        if not self.api_key:
            return "_AI insights unavailable — please provide a Gemini API key in the sidebar._"

        url = GEMINI_API_URL.format(model=GEMINI_MODEL)
        params = {"key": self.api_key}
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "maxOutputTokens": 1000,
                "temperature": 0.4,
            },
        }
        try:
            resp = requests.post(url, params=params, json=payload, timeout=60)
            resp.raise_for_status()
            data = resp.json()
            return data["candidates"][0]["content"]["parts"][0]["text"].strip()
        except requests.exceptions.Timeout:
            return "_Request timed out. Please try again._"
        except requests.exceptions.HTTPError as e:
            detail = ""
            try:
                detail = resp.json().get("error", {}).get("message", "")
            except Exception:
                pass
            return f"_Gemini API error: {e}. {detail}_"
        except (KeyError, IndexError) as e:
            logger.error(f"Gemini response parse error: {e}")
            return "_Could not parse Gemini response. Please try again._"
        except Exception as e:
            logger.error(f"Gemini API call failed: {e}")
            return f"_Insight generation failed: {e}_"

    @staticmethod
    def _parse_recommendations(text: str) -> List[str]:
        """Split numbered list into individual strings."""
        lines = text.strip().splitlines()
        recs = []
        for line in lines:
            line = line.strip()
            if line and (line[0].isdigit() or line.startswith("-")):
                cleaned = line.lstrip("0123456789.-) ").strip()
                if cleaned:
                    recs.append(cleaned)
        return recs if recs else [text]
