"""
Layer 4: Optimization Engine
================================
Why PuLP (Linear Programming)?
  - LP provides mathematically optimal resource allocation — not heuristic "best guesses"
  - Unlike ML models, LP solutions are auditable: every decision traces back to a constraint
  - PuLP integrates with CBC solver (open-source, no license cost)
  - Appropriate for the problem structure: linear cost-revenue relationships
    with bounded constraints (budget caps, team limits)

Optimization Problem Definition:
  OBJECTIVE: Maximize total projected profit over the forecast horizon
  DECISION VARIABLES:
    - x_marketing: marketing spend multiplier (0.5x to 2.0x current spend)
    - x_team: team cost multiplier (0.8x to 1.5x current team cost)
    - x_price: pricing multiplier applied to revenue (0.9x to 1.3x)
  CONSTRAINTS:
    - Total costs ≤ cost budget ceiling
    - Team capacity ≤ max headcount ceiling
    - Marketing spend ≤ marketing budget cap
    - Net margin ≥ minimum margin threshold (e.g., 25%)

Elasticity Model:
  Revenue = base_revenue × x_price × (1 - elasticity × (x_price - 1))
  Standard economic demand elasticity: −1.5 (service businesses typical range: −1.0 to −2.0)
  Source: Nagle & Müller "The Strategy and Tactics of Pricing" — service industry coefficients
"""

import pulp
import numpy as np
from loguru import logger
from typing import Optional


# ── Optimization bounds and business rules ────────────────────────────────────
MARKETING_MIN_MULTIPLIER = 0.50      # Cannot cut marketing below 50% of current
MARKETING_MAX_MULTIPLIER = 2.00      # Cannot scale marketing more than 2x without strategy refresh
TEAM_MIN_MULTIPLIER = 0.80           # Cannot cut team below 80% (retention risk)
TEAM_MAX_MULTIPLIER = 1.50           # 50% team growth threshold before hiring pipeline bottleneck
PRICE_MIN_MULTIPLIER = 0.90          # Never underprice by more than 10% (margin floor)
PRICE_MAX_MULTIPLIER = 1.30          # Max 30% price increase before client churn risk
MIN_MARGIN_THRESHOLD = 0.25          # 25% minimum net margin (business viability floor)
DEMAND_ELASTICITY = -1.5             # Price elasticity of demand for professional services


def simulate_pricing_elasticity(
    base_revenue: float,
    price_multiplier: float,
    elasticity: float = DEMAND_ELASTICITY,
) -> float:
    """
    Estimates revenue after a price change, accounting for client demand response.

    Formula: Revenue = P × Q
    Q adjusts via elasticity: ΔQ/Q = elasticity × ΔP/P
    Combined: Revenue_new = base × price_mult × (1 + elasticity × (price_mult - 1))

    Example: +10% price (price_mult=1.10) with elasticity=-1.5
      → volume drops by 15% → net revenue change = +10% × -15% ≈ -5.5% (loss)
    This shows why aggressive pricing without value justification destroys revenue.
    """
    quantity_change = 1 + elasticity * (price_multiplier - 1)
    quantity_change = max(quantity_change, 0.1)  # Demand cannot go negative
    adjusted_revenue = base_revenue * price_multiplier * quantity_change
    return round(adjusted_revenue, 2)


def model_hiring_capacity(
    current_team_cost: float,
    avg_revenue_per_head: float,
    target_revenue_increase: float,
    avg_salary: float = 75000,
) -> dict:
    """
    Estimates whether current team can absorb projected revenue growth,
    or if additional hiring is required.

    Logic:
      - If projected new revenue exceeds current team capacity by >20%, trigger a hire
      - Each hire costs avg_salary / 12 per month in additional team cost
      - ROI of hire = incremental revenue enabled / new hire cost

    Args:
        current_team_cost: Current monthly team cost ($)
        avg_revenue_per_head: Monthly revenue generated per FTE ($)
        target_revenue_increase: Projected incremental monthly revenue ($)
        avg_salary: Annual salary of a typical new hire ($, default $75K)

    Returns:
        Dict with hiring recommendation, ROI, and cost impact
    """
    # Implied current headcount from cost (rough approximation)
    implied_headcount = current_team_cost / (avg_salary / 12)
    current_capacity = implied_headcount * avg_revenue_per_head
    capacity_gap = target_revenue_increase - current_capacity * 0.20  # 20% spare capacity threshold

    if capacity_gap <= 0:
        return {
            "hire_needed": False,
            "additional_hires": 0,
            "additional_monthly_cost": 0.0,
            "hire_roi_multiple": None,
            "rationale": "Current team has sufficient capacity to absorb projected growth",
        }

    # Hires needed to close the gap
    monthly_hire_cost = avg_salary / 12
    revenue_per_hire = avg_revenue_per_head
    hires_needed = int(np.ceil(capacity_gap / revenue_per_hire))
    total_monthly_cost = hires_needed * monthly_hire_cost
    roi_multiple = round((hires_needed * revenue_per_hire) / total_monthly_cost, 2)

    return {
        "hire_needed": True,
        "additional_hires": hires_needed,
        "additional_monthly_cost": round(total_monthly_cost, 2),
        "hire_roi_multiple": roi_multiple,
        "rationale": (
            f"Team at ~{implied_headcount:.0f} FTEs. "
            f"Projected growth requires {hires_needed} additional hire(s). "
            f"Expected ROI: {roi_multiple:.1f}x monthly cost in new revenue."
        ),
    }


def run_optimization(
    financials: dict,
    avg_forecast_revenue: float,
    marketing_budget_cap: Optional[float] = None,
    team_budget_cap: Optional[float] = None,
    min_margin: float = MIN_MARGIN_THRESHOLD,
) -> dict:
    """
    Run PuLP linear programming optimization across marketing, team, and pricing levers.

    Returns the optimal allocation multipliers and projected maximized profit.
    """
    base_revenue = financials["latest_revenue"]
    cb = financials["cost_breakdown"]
    base_marketing = cb["marketing_spend"]
    base_team = cb["team_cost"]
    base_fixed = cb["fixed_expenses"]
    base_variable = cb["variable_expenses"]

    # Budget caps default to 2× current spend if not specified
    if marketing_budget_cap is None:
        marketing_budget_cap = base_marketing * MARKETING_MAX_MULTIPLIER
    if team_budget_cap is None:
        team_budget_cap = base_team * TEAM_MAX_MULTIPLIER

    # ── Define LP problem ────────────────────────────────────────────────────
    prob = pulp.LpProblem("Maximize_Monthly_Profit", pulp.LpMaximize)

    # ── Decision variables ───────────────────────────────────────────────────
    x_marketing = pulp.LpVariable("marketing_multiplier", MARKETING_MIN_MULTIPLIER, MARKETING_MAX_MULTIPLIER)
    x_team = pulp.LpVariable("team_multiplier", TEAM_MIN_MULTIPLIER, TEAM_MAX_MULTIPLIER)
    x_price = pulp.LpVariable("price_multiplier", PRICE_MIN_MULTIPLIER, PRICE_MAX_MULTIPLIER)

    # ── Revenue model (linearized elasticity approximation) ──────────────────
    # Full elasticity model is non-linear; we linearize around the operating point.
    # At x_price=1.0: revenue = base_revenue (no change)
    # Slope of revenue w.r.t. x_price = base_revenue × (1 + elasticity) = base × (1 - 1.5) = -0.5 × base
    # This means each 1-unit increase in x_price multiplier changes revenue by this slope
    # Valid approximation within ±20% of current price
    revenue_slope = base_revenue * (1 + DEMAND_ELASTICITY)  # = -0.5 × base_revenue
    revenue_intercept = base_revenue - revenue_slope  # Makes revenue = base when x_price = 1
    projected_revenue = revenue_intercept + revenue_slope * x_price

    # ── Cost model ───────────────────────────────────────────────────────────
    projected_marketing = base_marketing * x_marketing
    projected_team = base_team * x_team
    projected_total_costs = projected_marketing + projected_team + base_fixed + base_variable

    # ── Objective: Maximize Profit ───────────────────────────────────────────
    profit = projected_revenue - projected_total_costs
    prob += profit, "Maximize_Profit"

    # ── Constraints ──────────────────────────────────────────────────────────
    # 1. Marketing spend cap
    prob += projected_marketing <= marketing_budget_cap, "Marketing_Budget_Cap"

    # 2. Team cost cap
    prob += projected_team <= team_budget_cap, "Team_Budget_Cap"

    # 3. Minimum margin constraint
    # margin = profit / revenue ≥ min_margin  ⟹  profit ≥ min_margin × revenue
    # ⟹  (1 - min_margin) × revenue ≥ costs
    # Linearized: (1 - min_margin) × projected_revenue ≥ projected_total_costs
    prob += (1 - min_margin) * projected_revenue >= projected_total_costs, "Min_Margin_Constraint"

    # ── Solve ────────────────────────────────────────────────────────────────
    # Force threads=1 to ensure the CBC solver is 100% deterministic (multi-threading causes float jitter)
    status = prob.solve(pulp.PULP_CBC_CMD(msg=0, threads=1))
    solve_status = pulp.LpStatus[status]

    if solve_status != "Optimal":
        logger.warning("LP optimization did not find optimal solution: {}", solve_status)
        # Fallback: return current state as "optimal" to avoid blocking the pipeline
        return {
            "status": "fallback",
            "optimal_marketing_multiplier": 1.0,
            "optimal_team_multiplier": 1.0,
            "optimal_price_multiplier": 1.0,
            "optimal_marketing_spend": base_marketing,
            "optimal_team_cost": base_team,
            "optimal_projected_profit": financials["latest_cash_flow"],
            "elasticity_used": DEMAND_ELASTICITY,
            "message": f"LP solver status: {solve_status} — using current allocation as baseline",
        }

    # ── Extract results ───────────────────────────────────────────────────────
    opt_marketing_mult = pulp.value(x_marketing)
    opt_team_mult = pulp.value(x_team)
    opt_price_mult = pulp.value(x_price)
    opt_profit = pulp.value(prob.objective)

    # Revenue with elasticity applied (full non-linear formula for reporting)
    opt_revenue = simulate_pricing_elasticity(avg_forecast_revenue, opt_price_mult)
    opt_marketing = base_marketing * opt_marketing_mult
    opt_team = base_team * opt_team_mult

    # Run hiring model based on projected revenue increase
    revenue_increase = opt_revenue - base_revenue
    hiring = model_hiring_capacity(
        current_team_cost=base_team,
        avg_revenue_per_head=base_revenue / max((base_team / (75000 / 12)), 1),
        target_revenue_increase=max(revenue_increase, 0),
    )

    logger.success(
        "LP Optimization complete | Price mult: {:.2f}x | Marketing mult: {:.2f}x | Profit: ${:,.0f}",
        opt_price_mult, opt_marketing_mult, opt_profit,
    )

    return {
        "status": "optimal",
        "optimal_marketing_multiplier": round(opt_marketing_mult, 3),
        "optimal_team_multiplier": round(opt_team_mult, 3),
        "optimal_price_multiplier": round(opt_price_mult, 3),
        "optimal_marketing_spend": round(opt_marketing, 2),
        "optimal_team_cost": round(opt_team, 2),
        "optimal_projected_revenue": round(opt_revenue, 2),
        "optimal_projected_profit": round(opt_profit, 2),
        "elasticity_used": DEMAND_ELASTICITY,
        "hiring_model": hiring,
        "message": "LP solver found globally optimal allocation",
    }
