"""
Layer 4: Optimization Engine
==============================
PuLP linear programming (LP) optimizer that finds the mathematically optimal
allocation of marketing spend, team headcount, and pricing multiplier to
maximize projected profit subject to business viability constraints.

Why LP instead of heuristics?
  LP guarantees a globally optimal solution within the defined constraint set.
  Heuristic rule-of-thumb allocations (e.g., "spend 10% of revenue on marketing")
  leave measurable profit on the table, especially when cost structures shift.

Public API
----------
run_optimization(financials, avg_forecast_revenue, ...) -> dict
    Master LP optimization function. Returns:
        optimal_price_multiplier     : float  — recommended price adjustment factor
        optimal_marketing_multiplier : float  — recommended marketing scale factor
        optimal_marketing_spend      : float  — absolute monthly marketing spend ($)
        optimal_projected_revenue    : float  — revenue at optimal settings ($)
        lp_status                    : str    — "Optimal" | "Infeasible" | "Unbounded"
        hiring_model                 : dict   — from model_hiring_capacity()

simulate_pricing_elasticity(base_revenue, price_multiplier, elasticity) -> float
    Revenue estimate after a price change, accounting for demand elasticity.
    Uses the standard arc-elasticity formula:
        ΔQ/Q = elasticity × ΔP/P    (elasticity = -1.5 for professional services)

model_hiring_capacity(current_team_cost, avg_revenue_per_head, ...) -> dict
    Determines whether current team can absorb projected growth, or if additional
    hires are warranted. Returns hire recommendation, ROI multiple, and cost impact.

Optimization Bounds (configurable)
-----------------------------------
MARKETING_MIN_MULTIPLIER = 0.50   cannot cut marketing below 50% of current
MARKETING_MAX_MULTIPLIER = 2.00   marketing cannot exceed 2× current spend
PRICE_MIN_MULTIPLIER     = 0.85   minimum price floor (-15%)
PRICE_MAX_MULTIPLIER     = 1.20   maximum price ceiling (+20%)
MIN_MARGIN_THRESHOLD     = 0.25   25% net margin — business viability floor
DEMAND_ELASTICITY        = -1.5   price elasticity for professional services
"""

from optimization.optimizer import (
    run_optimization,
    simulate_pricing_elasticity,
    model_hiring_capacity,
    MARKETING_MIN_MULTIPLIER,
    MARKETING_MAX_MULTIPLIER,
    PRICE_MIN_MULTIPLIER,
    PRICE_MAX_MULTIPLIER,
    MIN_MARGIN_THRESHOLD,
    DEMAND_ELASTICITY,
)

__all__ = [
    "run_optimization",
    "simulate_pricing_elasticity",
    "model_hiring_capacity",
    "MARKETING_MIN_MULTIPLIER",
    "MARKETING_MAX_MULTIPLIER",
    "PRICE_MIN_MULTIPLIER",
    "PRICE_MAX_MULTIPLIER",
    "MIN_MARGIN_THRESHOLD",
    "DEMAND_ELASTICITY",
]
