"""
Layer 7: Scenario Simulation Engine
=====================================
Business Logic:
  Scenario analysis allows executives to test "what-if" decisions BEFORE committing
  resources. This is standard practice in:
    - Management consulting (McKinsey's 3-scenario framework: base / bull / bear)
    - Corporate finance (sensitivity analysis on key value drivers)
    - Startup strategy (scenario planning around burn rate and hiring)

  Implementation:
    - Accepts a set of overrides (e.g., marketing +20%, 2 new hires, price +10%)
    - Re-runs the financial modeling and decision pipeline with the modified inputs
    - Returns DELTA comparison: what changes vs. baseline
    - Runs multiple scenarios in one call for side-by-side comparison

  This module is deliberately stateless (pure functions) so it can be called
  from both the API and the Streamlit UI without coupling.
"""

import pandas as pd
import numpy as np
from loguru import logger
from typing import Optional

from forecasting.prophet_model import run_forecast
from financial.modeler import compute_all_financials
from optimization.optimizer import run_optimization
from decision.engine import generate_decisions


# ── Pre-defined scenario templates ────────────────────────────────────────────
SCENARIO_TEMPLATES = {
    "marketing_boost": {
        "label": "Marketing +20%",
        "description": "Increase marketing spend by 20% — tests ROI sensitivity",
        "overrides": {"marketing_spend_multiplier": 1.20},
    },
    "team_expansion": {
        "label": "Team +2 Hires",
        "description": "Add 2 team members — tests capacity and margin impact",
        "overrides": {"team_cost_multiplier": 1.25},
    },
    "price_increase": {
        "label": "Price +10%",
        "description": "Increase pricing by 10% — tests revenue uplift vs. demand elasticity",
        "overrides": {"revenue_multiplier": 1.10},
    },
    "cost_cut": {
        "label": "Cost Cut -15%",
        "description": "Cut all variable costs by 15% — tests defensive scenario",
        "overrides": {
            "marketing_spend_multiplier": 0.85,
            "variable_expenses_multiplier": 0.85,
        },
    },
    "bear_case": {
        "label": "Bear Case (Revenue -20%)",
        "description": "Revenue drops 20% — stress test for downside resilience",
        "overrides": {"revenue_multiplier": 0.80},
    },
    "bull_case": {
        "label": "Bull Case (Revenue +30%)",
        "description": "Revenue grows 30% — expansion capacity test",
        "overrides": {
            "revenue_multiplier": 1.30,
            "marketing_spend_multiplier": 1.20,
            "team_cost_multiplier": 1.15,
        },
    },
}


def run_scenario(
    base_df: pd.DataFrame,
    overrides: dict,
    horizon_months: int = 6,
    scenario_label: str = "Custom Scenario",
) -> dict:
    """
    Re-run the full pipeline (Layers 2–5) with modified inputs.

    Override keys supported:
        revenue_multiplier: float          — scale historical revenue (simulates price/volume change)
        marketing_spend_multiplier: float  — scale marketing column
        team_cost_multiplier: float        — scale team_cost column
        variable_expenses_multiplier: float — scale variable_expenses
        fixed_expenses_multiplier: float   — scale fixed_expenses
        cash_reserves_override: float      — override cash reserves

    Returns:
        Structured dict with full scenario results and delta vs. baseline.
    """
    logger.info("Running scenario: '{}' | Overrides: {}", scenario_label, overrides)

    # ── Apply overrides to a copy of the DataFrame ─────────────────────────
    scenario_df = base_df.copy()

    if "revenue_multiplier" in overrides:
        scenario_df["revenue"] *= overrides["revenue_multiplier"]

    if "marketing_spend_multiplier" in overrides:
        scenario_df["marketing_spend"] *= overrides["marketing_spend_multiplier"]

    if "team_cost_multiplier" in overrides:
        scenario_df["team_cost"] *= overrides["team_cost_multiplier"]

    if "variable_expenses_multiplier" in overrides:
        scenario_df["variable_expenses"] *= overrides["variable_expenses_multiplier"]

    if "fixed_expenses_multiplier" in overrides:
        scenario_df["fixed_expenses"] *= overrides["fixed_expenses_multiplier"]

    if "cash_reserves_override" in overrides:
        scenario_df["cash_reserves"] = overrides["cash_reserves_override"]

    # ── Run the pipeline with modified data ─────────────────────────────────
    try:
        forecast = run_forecast(scenario_df, horizon_months=horizon_months)
        financials = compute_all_financials(forecast, scenario_df)
        optimization = run_optimization(
            financials=financials,
            avg_forecast_revenue=forecast["avg_forecast_revenue"],
        )
        decisions = generate_decisions(forecast, financials, optimization)

        return {
            "scenario_label": scenario_label,
            "overrides": overrides,
            "forecast": forecast,
            "financials": financials,
            "optimization": optimization,
            "decisions": decisions,
            "status": "success",
        }
    except Exception as e:
        logger.error("Scenario '{}' failed: {}", scenario_label, e)
        return {
            "scenario_label": scenario_label,
            "overrides": overrides,
            "status": "error",
            "error": str(e),
        }


def compare_scenarios(
    baseline: dict,
    scenario: dict,
) -> dict:
    """
    Compute delta between baseline and a scenario result.
    Returns a structured comparison with absolute and % differences.
    """
    if scenario.get("status") == "error":
        return {"error": scenario.get("error", "Scenario failed"), "delta": {}}

    def safe_delta(key, default=0):
        base_val = baseline.get("financials", {}).get(key, default)
        scen_val = scenario.get("financials", {}).get(key, default)
        delta = scen_val - base_val
        pct = (delta / base_val * 100) if base_val != 0 else 0
        return {"baseline": base_val, "scenario": scen_val, "delta": round(delta, 2), "delta_pct": round(pct, 1)}

    return {
        "scenario_label": scenario.get("scenario_label"),
        "overrides": scenario.get("overrides"),
        "avg_projected_cash_flow": safe_delta("avg_projected_cash_flow"),
        "avg_projected_margin_pct": safe_delta("avg_projected_margin_pct"),
        "avg_breakeven_probability": safe_delta("avg_breakeven_probability"),
        "latest_revenue": safe_delta("latest_revenue"),
        "risk_score_baseline": baseline.get("decisions", {}).get("risk", {}).get("composite_score"),
        "risk_score_scenario": scenario.get("decisions", {}).get("risk", {}).get("composite_score"),
        "risk_label_baseline": baseline.get("decisions", {}).get("risk", {}).get("risk_label"),
        "risk_label_scenario": scenario.get("decisions", {}).get("risk", {}).get("risk_label"),
    }


def run_all_template_scenarios(
    base_df: pd.DataFrame,
    horizon_months: int = 6,
) -> list[dict]:
    """
    Run all pre-defined scenario templates and return a list of comparison results.
    Useful for generating the dashboard's scenario overview tab.
    """
    # First, run baseline
    baseline = run_scenario(base_df, overrides={}, scenario_label="Baseline")

    results = []
    for key, template in SCENARIO_TEMPLATES.items():
        scenario = run_scenario(
            base_df=base_df,
            overrides=template["overrides"],
            horizon_months=horizon_months,
            scenario_label=template["label"],
        )
        comparison = compare_scenarios(baseline, scenario)
        comparison["description"] = template["description"]
        comparison["template_key"] = key
        results.append(comparison)

    logger.success("Ran {} scenario templates", len(results))
    return results
