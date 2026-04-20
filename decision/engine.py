"""
Layer 5: Decision Engine
==========================
Business Logic:
  The Decision Engine is the synthesis layer — it converts numeric outputs from
  Layers 2, 3, and 4 into human-interpretable strategic directives.

  Risk Score Methodology (0–100, composite weighted index):
  ┌─────────────────────────────────────┬────────┐
  │ Dimension                           │ Weight │
  ├─────────────────────────────────────┼────────┤
  │ Runway risk (cash survival)         │  25%   │
  │ Profit margin health                │  20%   │
  │ Revenue forecast uncertainty (MAPE) │  20%   │
  │ Growth trend direction              │  15%   │
  │ Break-even probability (inverted)   │  20%   │
  └─────────────────────────────────────┴────────┘
  Score 0 = No risk (thriving business)
  Score 100 = Maximum risk (imminent failure)

  Decisions are rule-based but data-driven — each rule references a specific
  financial threshold with a business rationale comment.
"""

import numpy as np
from loguru import logger
from typing import Optional


# ── Risk score thresholds ─────────────────────────────────────────────────────
RISK_CRITICAL = 70     # >70: Immediate corrective action required
RISK_HIGH = 50         # 50–70: Significant monitoring and mitigation
RISK_MODERATE = 30     # 30–50: Normal caution advised
RISK_LOW = 0           # <30: Healthy operating range


def compute_risk_score(
    financials: dict,
    forecast_result: dict,
    optimization_result: dict,
) -> dict:
    """
    Compute a 0–100 composite risk score from 5 weighted dimensions.
    Lower = better (like a health score inverted from a risk perspective).

    Returns the overall score and a dimension breakdown for transparency.
    """
    score_components = {}

    # ── Dimension 1: Runway Risk (25%) ───────────────────────────────────────
    # Continuous scale: 0 months = 100 risk, 24 months = 15 risk
    # If CF positive, risk is 0-15 modeled inversely to profit margin
    margin = financials.get("avg_projected_margin_pct", financials.get("historical_avg_margin_pct", 20))
    runway = financials.get("runway_months")
    
    if runway is None:
        runway_score = max(0.0, 15.0 - (margin * 0.3))
    else:
        runway_score = max(15.0, min(100.0, 100.0 - (runway / 24.0) * 85.0))
    score_components["runway_risk"] = {"score": runway_score, "weight": 0.25, "value": runway}

    # ── Dimension 2: Profit Margin Health (20%) ──────────────────────────────
    # Continuous scale: 60% margin = 0 risk, 0% margin = 100 risk
    margin_score = max(0.0, min(100.0, 100.0 - (margin / 60.0) * 100.0))
    score_components["margin_risk"] = {"score": margin_score, "weight": 0.20, "value": margin}

    # ── Dimension 3: Forecast Uncertainty (20%) ──────────────────────────────
    # Continuous scale: 0% MAPE = 0 risk, 30% MAPE = 100 risk
    mape = forecast_result.get("mape", 0.10)
    mape_score = max(0.0, min(100.0, (mape / 0.30) * 100.0))
    score_components["forecast_uncertainty"] = {"score": mape_score, "weight": 0.20, "value": round(mape * 100, 1)}

    # ── Dimension 4: Growth Trend (15%) ──────────────────────────────────────
    # Continuous scale: 20% CMGR = 0 risk, 0% CMGR = 60 risk, -15% CMGR = 100 risk
    growth = financials.get("growth", {})
    cmgr = growth.get("cmgr_3m", 0)
    
    # Base growth score continuous
    growth_score = max(0.0, min(100.0, 60.0 - (cmgr / 20.0) * 60.0))
    
    # Penalize if trend is explicitly decelerating
    if growth.get("trend") == "decelerating":
        growth_score = min(100.0, growth_score + 20.0)
        
    score_components["growth_risk"] = {"score": round(growth_score, 1), "weight": 0.15, "value": cmgr}

    # ── Dimension 5: Break-even Probability (20%) ─────────────────────────────
    # Continuous inversion: 100% prob = 0 risk, 0% prob = 100 risk
    breakeven_prob = financials.get("avg_breakeven_probability", 75)
    breakeven_score = max(0.0, 100.0 - breakeven_prob)
    score_components["breakeven_risk"] = {"score": breakeven_score, "weight": 0.20, "value": breakeven_prob}

    # ── Composite score (weighted sum) ────────────────────────────────────────
    composite = sum(comp["score"] * comp["weight"] for comp in score_components.values())
    composite = int(round(min(100.0, max(0.0, composite)), 0))

    risk_label = (
        "CRITICAL" if composite >= RISK_CRITICAL else
        "HIGH" if composite >= RISK_HIGH else
        "MODERATE" if composite >= RISK_MODERATE else
        "LOW"
    )

    logger.info("Risk Score: {} ({}) | Components: {}", composite, risk_label,
                {k: v["score"] for k, v in score_components.items()})

    return {
        "composite_score": composite,
        "risk_label": risk_label,
        "components": score_components,
    }


def generate_decisions(
    forecast_result: dict,
    financials: dict,
    optimization_result: dict,
) -> dict:
    """
    Generate all strategic decisions based on forecasted and optimized financial state.

    Decision logic is documented per decision for executive auditability.
    Returns a structured decisions dict consumed by both the FastAPI layer and
    the LLM Explanation layer.
    """
    opt = optimization_result
    growth = financials.get("growth", {})
    cmgr = growth.get("cmgr_3m", 0)
    margin = financials.get("avg_projected_margin_pct", 25)
    runway = financials.get("runway_months")
    breakeven_prob = financials.get("avg_breakeven_probability", 75)
    price_mult = opt.get("optimal_price_multiplier", 1.0)
    service_margins = financials.get("service_margins", {})

    # ── 1. Pricing Decision ───────────────────────────────────────────────────
    # Rule: If LP says increase price AND margin is healthy AND break-even >70%
    #       → INCREASE. If margin is stressed OR break-even <50% → MAINTAIN.
    if price_mult > 1.05 and margin > 20 and breakeven_prob > 65:
        pricing_action = "INCREASE"
        pricing_pct = round((price_mult - 1) * 100, 1)
        pricing_rationale = (
            f"Optimization indicates a {pricing_pct}% price increase is profitable. "
            f"At {margin:.1f}% margin and {breakeven_prob:.0f}% break-even probability, "
            f"pricing power exists without significant demand erosion."
        )
    elif price_mult < 0.97 or margin < 15:
        pricing_action = "DECREASE"
        pricing_pct = round((1 - price_mult) * 100, 1)
        pricing_rationale = (
            f"Margin compression to {margin:.1f}% warrants promotional pricing "
            f"to accelerate volume and improve cash flow velocity."
        )
    else:
        pricing_action = "MAINTAIN"
        pricing_pct = 0.0
        pricing_rationale = (
            "Current pricing is within the optimal range. "
            "No meaningful gain from adjustment given current elasticity and margin profile."
        )

    # ── 2. Hiring Decision ────────────────────────────────────────────────────
    # Rule: Hire NOW if growth >5% CMGR and runway >9 months and break-even >70%
    #       DELAY if growth 2–5% or break-even 50–70%
    #       SCALE BACK if growth negative or runway <6 months
    hiring_model = opt.get("hiring_model", {})
    hire_needed = hiring_model.get("hire_needed", False)

    if (cmgr > 5 and (runway is None or runway > 9) and breakeven_prob > 70) and hire_needed:
        hiring_suggestion = "HIRE NOW"
        hiring_rationale = (
            f"Revenue CMGR of {cmgr:.1f}% signals capacity pressure with "
            f"{hiring_model.get('additional_hires', 1)} hire(s) recommended. "
            f"ROI of {hiring_model.get('hire_roi_multiple', 'N/A')}x ensures payback within months."
        )
    elif cmgr < 0 or (runway is not None and runway < 6):
        hiring_suggestion = "SCALE BACK / FREEZE"
        hiring_rationale = (
            f"Negative growth ({cmgr:.1f}% CMGR) or limited runway "
            f"({runway if runway else 'N/A'} months) mandates a hiring freeze. "
            f"Protect cash reserves."
        )
    else:
        hiring_suggestion = "DELAY"
        hiring_rationale = (
            f"Growth at {cmgr:.1f}% CMGR does not yet justify hiring overhead. "
            f"Reassess when CMGR sustains >5% for 2+ consecutive months."
        )

    # ── 3. Service Expansion Decision ─────────────────────────────────────────
    # Identify highest-margin service and recommend expansion
    best_service = max(service_margins, key=service_margins.get) if service_margins else "service_a"
    best_margin = service_margins.get(best_service, 0.5)
    worst_service = min(service_margins, key=service_margins.get) if service_margins else "service_c"
    worst_margin = service_margins.get(worst_service, 0.3)
    service_label_map = {"service_a": "Service A", "service_b": "Service B", "service_c": "Service C"}

    service_expansion = {
        "expand": service_label_map.get(best_service, best_service),
        "expand_margin_pct": round(best_margin * 100, 1),
        "deprioritize": service_label_map.get(worst_service, worst_service),
        "deprioritize_margin_pct": round(worst_margin * 100, 1),
        "rationale": (
            f"{service_label_map.get(best_service, best_service)} carries a "
            f"{best_margin*100:.1f}% margin vs. {worst_margin*100:.1f}% for "
            f"{service_label_map.get(worst_service, worst_service)}. "
            f"Sales resource reallocation toward {service_label_map.get(best_service, best_service)} "
            f"improves blended margin without adding capacity."
        ),
    }

    # ── 4. Cost Optimization Strategy ────────────────────────────────────────
    cb = financials.get("cost_breakdown", {})
    total = sum(cb.values())
    cost_pcts = {k: round(v / total * 100, 1) for k, v in cb.items()} if total > 0 else {}
    highest_cost_bucket = max(cost_pcts, key=cost_pcts.get) if cost_pcts else "team_cost"
    cost_label = {
        "team_cost": "Team / Payroll",
        "marketing_spend": "Marketing Spend",
        "fixed_expenses": "Fixed Overheads",
        "variable_expenses": "Variable Costs",
    }
    
    focus_label = cost_label.get(highest_cost_bucket, highest_cost_bucket)
    focus_pct = cost_pcts.get(highest_cost_bucket, 0)
    
    if highest_cost_bucket == "team_cost":
        action = "Increase Rev/Employee"
        rationale = (
            f"Team / Payroll represents {focus_pct:.1f}% of total operating costs. "
            f"Rather than risky payroll cuts, increasing team utilization or "
            f"revenue per employee is the most protective lever for margin growth."
        )
    else:
        action = f"Reduce {focus_label}"
        margin_impact = round(cb.get(highest_cost_bucket, 0) * 0.10 / max(financials.get('latest_revenue', 1), 1) * 100, 1)
        rationale = (
            f"{focus_label} represents {focus_pct:.1f}% of total operating costs. "
            f"A 10% reduction here would improve monthly margin by {margin_impact:.1f} pp."
        )

    cost_optimization = {
        "action": action,
        "focus_area": focus_label,
        "share_of_total_pct": focus_pct,
        "cost_breakdown_pct": cost_pcts,
        "rationale": rationale,
    }

    # ── 5. Marketing Reallocation ─────────────────────────────────────────────
    mkt_mult = opt.get("optimal_marketing_multiplier", 1.0)
    mkt_direction = "increase" if mkt_mult > 1.05 else ("decrease" if mkt_mult < 0.95 else "maintain")
    marketing_plan = {
        "action": mkt_direction.upper(),
        "optimal_multiplier": mkt_mult,
        "optimal_spend": opt.get("optimal_marketing_spend", cb.get("marketing_spend", 0)),
        "rationale": (
            f"LP optimization recommends {mkt_direction}ing marketing spend to "
            f"₹{opt.get('optimal_marketing_spend', 0):,.0f}/month ({mkt_mult:.2f}× current). "
            f"Projected impact: drives revenue toward ₹{opt.get('optimal_projected_revenue', 0):,.0f}."
        ),
    }

    # ── Compute Risk Score ────────────────────────────────────────────────────
    risk = compute_risk_score(financials, forecast_result, optimization_result)

    logger.success("Decision Engine complete | Risk: {} | Hiring: {} | Pricing: {}",
                   risk["risk_label"], hiring_suggestion, pricing_action)

    return {
        "pricing": {
            "action": pricing_action,
            "change_pct": pricing_pct,
            "rationale": pricing_rationale,
        },
        "hiring": {
            "suggestion": hiring_suggestion,
            "rationale": hiring_rationale,
            "model": hiring_model,
        },
        "service_expansion": service_expansion,
        "cost_optimization": cost_optimization,
        "marketing": marketing_plan,
        "risk": risk,
    }
