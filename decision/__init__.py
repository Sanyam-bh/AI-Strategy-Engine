"""
Layer 5: Decision Engine
========================
Converts numeric outputs from Layers 2 (Forecast), 3 (Financial), and 4 (Optimization)
into human-interpretable strategic directives and a composite risk score.

Public API
----------
generate_decisions(forecast_result, financials, optimization_result) -> dict
    Master function that runs all decision sub-routines and returns the full
    decisions payload consumed by the FastAPI layer and the LLM Explanation layer.

compute_risk_score(financials, forecast_result, optimization_result) -> dict
    Standalone risk scorer — returns a 0–100 composite score with per-dimension
    breakdown (runway, margin, forecast uncertainty, growth trend, break-even).

Risk Label Thresholds
---------------------
RISK_LOW      < 30   — Healthy operating range
RISK_MODERATE 30–50  — Normal caution advised
RISK_HIGH     50–70  — Significant monitoring and mitigation required
RISK_CRITICAL > 70   — Immediate corrective action required
"""

from decision.engine import (
    generate_decisions,
    compute_risk_score,
    RISK_LOW,
    RISK_MODERATE,
    RISK_HIGH,
    RISK_CRITICAL,
)

__all__ = [
    "generate_decisions",
    "compute_risk_score",
    "RISK_LOW",
    "RISK_MODERATE",
    "RISK_HIGH",
    "RISK_CRITICAL",
]
