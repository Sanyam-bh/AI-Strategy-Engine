"""
Layer 7: Scenario Simulation Engine
=====================================
Enables "what-if" analysis by re-running the full decision intelligence pipeline
(Layers 2–5) with modified inputs. Each scenario produces a complete set of
forecasts, financial metrics, and decisions that can be compared against the
baseline to quantify the impact of a business decision before committing resources.

Supported Override Levers
--------------------------
revenue_multiplier            : float  — scale historical revenue (price/volume change)
marketing_spend_multiplier    : float  — scale marketing budget
team_cost_multiplier          : float  — scale team cost (proxy for headcount)
variable_expenses_multiplier  : float  — scale variable expenses
fixed_expenses_multiplier     : float  — scale fixed overheads
cash_reserves_override        : float  — override cash reserves for runway calculation

Public API
----------
run_scenario(base_df, overrides, horizon_months=6, scenario_label="Custom") -> dict
    Re-runs Layers 2–5 with the given overrides applied to the base DataFrame.
    Returns the full scenario result dict (forecast, financials, decisions, status).

compare_scenarios(baseline, scenario) -> dict
    Computes delta between a baseline result and a scenario result.
    Returns absolute and percentage differences for key financial KPIs and
    risk score comparison.

run_all_template_scenarios(base_df, horizon_months=6) -> list[dict]
    Runs all pre-defined scenario templates and returns a list of comparison
    results. Useful for bulk scenario analysis or dashboard overview generation.

SCENARIO_TEMPLATES : dict
    Pre-built scenario library:
        "marketing_boost"   — Marketing +20% (ROI sensitivity test)
        "team_expansion"    — Team +25% cost (capacity scaling impact)
        "cost_cutting"      — Costs -20% (margin recovery test)
        "market_expansion"  — Revenue +30% with spend increase (growth stress test)
"""

from simulation.simulator import (
    run_scenario,
    compare_scenarios,
    run_all_template_scenarios,
    SCENARIO_TEMPLATES,
)

__all__ = [
    "run_scenario",
    "compare_scenarios",
    "run_all_template_scenarios",
    "SCENARIO_TEMPLATES",
]
