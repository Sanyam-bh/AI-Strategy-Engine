"""
Layer 3: Financial Modelling
==============================
Computes all financial health metrics from historical business data and
Layer 2 (Prophet) forecast outputs — cash flow, margins, burn rate,
runway, break-even probability, and service line margins.

Public API
----------
compute_all_financials(forecast_result, historical_df) -> dict
    Master function invoked by the API and dashboard. Returns the full
    financial snapshot used by the Decision Engine and Explanation layer.

Individual helpers (available for unit testing or standalone use):

compute_total_costs(team_cost, marketing_spend, fixed_expenses, variable_expenses) -> float
    Sum of all monthly operating costs.

compute_cash_flow(revenue, total_costs) -> float
    Net operational cash flow for a single month.

compute_growth_rate(revenue_series, window=3) -> dict
    3-month CMGR + trend label (accelerating / stable / decelerating).

compute_profit_margin(revenue, total_costs) -> float
    Net profit margin as a percentage (0–100).

compute_burn_rate(cash_flows) -> float
    Average monthly cash burn across negative cash-flow months.
    Returns 0 when the company is consistently cash-flow positive.

compute_runway(cash_reserves, burn_rate) -> float | None
    Months of runway at current burn. None = cash-flow positive (no burn).

compute_breakeven_probability(forecast_lower, forecast_upper, total_costs) -> float
    Monte Carlo-estimated probability (0–100 %) that the forecasted revenue
    will exceed total costs, using Prophet's 80 % CI as the distribution bounds.
"""

from financial.modeler import (
    compute_all_financials,
    compute_total_costs,
    compute_cash_flow,
    compute_growth_rate,
    compute_profit_margin,
    compute_burn_rate,
    compute_runway,
    compute_breakeven_probability,
)

__all__ = [
    "compute_all_financials",
    "compute_total_costs",
    "compute_cash_flow",
    "compute_growth_rate",
    "compute_profit_margin",
    "compute_burn_rate",
    "compute_runway",
    "compute_breakeven_probability",
]
