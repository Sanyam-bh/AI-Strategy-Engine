"""
Layer 3: Financial Modeling
==============================
Business Logic:
  - All formulas are derived from standard management accounting principles
  - Cash Flow is the operational definition: Revenue minus all operating costs
    (NOT EBITDA — we include all cash-out items for conservative modelling)
  - Burn Rate is computed as average NEGATIVE cash flow only (irrelevant when positive)
  - Runway is a critical survival metric for early-growth companies
  - Break-even probability is computed as a ratio: how many of the 80% CI scenarios
    exceed total costs — giving an executive a probabilistic view, not just a point estimate
  - Growth rate uses compound monthly growth rate (CMGR) for accuracy over multi-month windows
"""

import pandas as pd
import numpy as np
from loguru import logger
from typing import Optional


def compute_total_costs(
    team_cost: float,
    marketing_spend: float,
    fixed_expenses: float,
    variable_expenses: float,
) -> float:
    """
    Total monthly cash expenditure.
    Simple but explicit — separating into a function enforces consistent usage.
    """
    return team_cost + marketing_spend + fixed_expenses + variable_expenses


def compute_cash_flow(revenue: float, total_costs: float) -> float:
    """Net operational cash flow for the month."""
    return revenue - total_costs


def compute_growth_rate(revenue_series: pd.Series, window: int = 3) -> dict:
    """
    Compute growth metrics from a revenue time series.
    Uses Compound Monthly Growth Rate (CMGR) for the most recent 3-month window —
    more stable than a single month-over-month comparison which is noise-sensitive.

    Returns:
        mom_growth: Last month-over-month % change
        cmgr_3m: 3-month compound monthly growth rate
        trend: "accelerating" | "stable" | "decelerating"
    """
    rev = revenue_series.dropna()
    if len(rev) < 2:
        return {"mom_growth": 0.0, "cmgr_3m": 0.0, "trend": "insufficient_data"}

    mom = (rev.iloc[-1] - rev.iloc[-2]) / rev.iloc[-2] * 100

    # CMGR = (end/start)^(1/n) - 1
    cmgr_window = min(window, len(rev) - 1)
    cmgr = ((rev.iloc[-1] / rev.iloc[-(cmgr_window + 1)]) ** (1 / cmgr_window) - 1) * 100

    # Trend: compare most recent vs previous growth rates
    if len(rev) >= 4:
        recent_avg = rev.pct_change().tail(2).mean()
        prior_avg = rev.pct_change().iloc[-4:-2].mean()
        trend = "accelerating" if recent_avg > prior_avg * 1.05 else (
            "decelerating" if recent_avg < prior_avg * 0.95 else "stable"
        )
    else:
        trend = "stable"

    return {
        "mom_growth": round(mom, 2),
        "cmgr_3m": round(cmgr, 2),
        "trend": trend,
    }


def compute_profit_margin(revenue: float, total_costs: float) -> float:
    """Net profit margin as a percentage (0–100). Returns 0 if revenue is 0."""
    if revenue == 0:
        return 0.0
    return round(((revenue - total_costs) / revenue) * 100, 2)


def compute_burn_rate(cash_flows: list[float]) -> float:
    """
    Average monthly cash BURN (outflow exceeding income).
    Only considers negative cash flow months — positive months are not burns.
    Returns 0 if company is consistently cash-flow positive (good scenario).
    """
    negative_flows = [abs(cf) for cf in cash_flows if cf < 0]
    if not negative_flows:
        return 0.0
    return round(np.mean(negative_flows), 2)


def compute_runway(cash_reserves: float, burn_rate: float) -> Optional[float]:
    """
    Months of runway remaining at current burn rate.
    Returns None if burn_rate is 0 (company is cash-flow positive — no burn).
    Runway < 6 months is a critical risk flag.
    """
    if burn_rate <= 0:
        return None  # No burn = infinite runway
    return round(cash_reserves / burn_rate, 1)


def compute_breakeven_probability(
    forecast_lower: float,
    forecast_upper: float,
    total_costs: float,
) -> float:
    """
    Estimates probability that forecasted revenue will exceed total costs.
    Method: Monte Carlo approximation using the Prophet 80% CI as the distribution bounds.
    Assumption: Revenue within [lower, upper] is approximately normally distributed.

    Returns a probability 0–100 (%).
    """
    if total_costs <= 0:
        return 100.0  # No costs = certain profitability

    # Estimate mean and std from the 80% CI (z=1.28 for 80% CI)
    mean_rev = (forecast_lower + forecast_upper) / 2
    std_rev = (forecast_upper - forecast_lower) / (2 * 1.2816)

    if std_rev <= 0:
        return 100.0 if mean_rev > total_costs else 0.0

    # Simulate 10,000 revenue scenarios from a normal distribution
    np.random.seed(42)
    simulated_revenues = np.random.normal(mean_rev, std_rev, 10_000)
    probability = (simulated_revenues > total_costs).mean() * 100
    return round(probability, 1)


def compute_all_financials(
    forecast_result: dict,
    historical_df: pd.DataFrame,
) -> dict:
    """
    Master financial computation function invoked by the API and dashboard.
    Combines historical analysis with forward-looking projections.

    Returns a comprehensive financial snapshot used by the Decision Engine.
    """
    df = historical_df.copy()
    forecast_df = forecast_result["forecast"]

    # ── Historical financial metrics ─────────────────────────────────────────
    df["total_costs"] = (
        df["team_cost"] + df["marketing_spend"] +
        df["fixed_expenses"] + df["variable_expenses"]
    )
    df["cash_flow"] = df["revenue"] - df["total_costs"]
    df["profit_margin_pct"] = (df["cash_flow"] / df["revenue"]) * 100

    # Last known month's full cost structure (for forward projection baseline)
    latest = df.iloc[-1]
    latest_total_costs = float(latest["total_costs"])
    latest_cash_flow = float(latest["cash_flow"])
    avg_costs = float(df["total_costs"].mean())

    # Growth metrics
    growth = compute_growth_rate(df["revenue"])

    # Burn rate (historical)
    burn_rate = compute_burn_rate(df["cash_flow"].tolist())

    # Runway
    cash_reserves = float(df["cash_reserves"].iloc[-1]) if "cash_reserves" in df.columns else 0.0
    runway = compute_runway(cash_reserves, burn_rate)

    # ── Projected financial metrics (per forecast month) ────────────────────
    projected_rows = []
    
    # Base monthly cost growth rate (60% of revenue growth momentum)
    monthly_cost_growth_rate = (forecast_result["growth_momentum"] / 100) * 0.6
    
    for i, (_, row) in enumerate(forecast_df.iterrows(), start=1):
        rev_forecast = row["revenue_forecast"]
        
        # Compound formula: costs compound month-over-month
        # projected = present_value * (1 + rate)^n
        cost_inflation_factor = (1 + monthly_cost_growth_rate) ** i
        projected_costs = latest_total_costs * cost_inflation_factor
        
        projected_cf = rev_forecast - projected_costs
        projected_margin = compute_profit_margin(rev_forecast, projected_costs)
        breakeven_prob = compute_breakeven_probability(
            row["forecast_lower"], row["forecast_upper"], projected_costs
        )
        projected_rows.append({
            "month": row["month"],
            "revenue_forecast": round(rev_forecast, 2),
            "projected_costs": round(projected_costs, 2),
            "projected_cash_flow": round(projected_cf, 2),
            "projected_margin_pct": projected_margin,
            "breakeven_probability": breakeven_prob,
        })

    projected_df = pd.DataFrame(projected_rows)

    # ── Summary stats ────────────────────────────────────────────────────────
    avg_projected_cf = projected_df["projected_cash_flow"].mean()
    avg_projected_margin = projected_df["projected_margin_pct"].mean()
    avg_breakeven_prob = projected_df["breakeven_probability"].mean()

    logger.success(
        "Financials computed | Avg projected CF: ₹{:,.0f} | Avg margin: {:.1f}% | Break-even prob: {:.0f}%",
        avg_projected_cf,
        avg_projected_margin,
        avg_breakeven_prob,
    )

    return {
        # Historical
        "historical_avg_revenue": round(df["revenue"].mean(), 2),
        "historical_avg_margin_pct": round(df["profit_margin_pct"].mean(), 2),
        "historical_avg_cash_flow": round(df["cash_flow"].mean(), 2),
        "latest_revenue": round(float(latest["revenue"]), 2),
        "latest_total_costs": round(latest_total_costs, 2),
        "latest_cash_flow": round(latest_cash_flow, 2),
        "latest_profit_margin_pct": round(float(latest["profit_margin_pct"]), 2),

        # Growth
        "growth": growth,

        # Survival metrics
        "burn_rate": burn_rate,
        "cash_reserves": round(cash_reserves, 2),
        "runway_months": runway,

        # Projections
        "projected_df": projected_df,
        "avg_projected_cash_flow": round(avg_projected_cf, 2),
        "avg_projected_margin_pct": round(avg_projected_margin, 2),
        "avg_breakeven_probability": round(avg_breakeven_prob, 1),

        # Cost structure breakdown (latest month, used for decision engine)
        "cost_breakdown": {
            "team_cost": round(float(latest["team_cost"]), 2),
            "marketing_spend": round(float(latest["marketing_spend"]), 2),
            "fixed_expenses": round(float(latest["fixed_expenses"]), 2),
            "variable_expenses": round(float(latest["variable_expenses"]), 2),
        },

        # Service margin comparison
        "service_margins": {
            "service_a": round(float(df["service_a_margin"].mean()), 3),
            "service_b": round(float(df["service_b_margin"].mean()), 3),
            "service_c": round(float(df["service_c_margin"].mean()), 3),
        },
    }
