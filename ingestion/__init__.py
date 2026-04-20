"""
Layer 1: Data Ingestion & Validation
=====================================
Entry point for all business data entering the pipeline. Enforces schema
compliance, validates financial logic, and prepares a clean, sorted DataFrame
for downstream layers.

Required CSV Columns
---------------------
  month              : date string (YYYY-MM-DD or YYYY-MM)
  revenue            : float — monthly gross revenue ($)
  cac                : float — customer acquisition cost ($)
  team_cost          : float — total monthly payroll ($)
  marketing_spend    : float — total monthly marketing spend ($)
  fixed_expenses     : float — fixed monthly overheads ($)
  variable_expenses  : float — variable monthly operating costs ($)
  lead_conversion_rate : float — 0.0–1.0
  sales_cycle_days   : int   — average days from lead to close
  service_a_margin   : float — 0.0–1.0
  service_b_margin   : float — 0.0–1.0
  service_c_margin   : float — 0.0–1.0

Optional Columns
-----------------
  cash_reserves      : float — current cash balance ($) — used for runway calc

Validation Rules
-----------------
  • Minimum 12 months of history required (raises ValueError if not met)
  • All numeric fields must be non-negative
  • Rate/margin columns must be in [0.0, 1.0]
  • Revenue must be > 0 (zero-revenue months raise a warning)

Public API
----------
load_data(source) -> pd.DataFrame
    Accepts a file path (str / Path) or a pre-built DataFrame.
    Returns a clean DataFrame sorted chronologically by month.

validate_data(df) -> dict
    Runs all data quality checks. Raises ValueError for blocking issues;
    logs warnings for soft issues.
    Returns: {"status": "ok"|"warning"|"error", "issues": [...], "rows": int, "months": int}

get_feature_summary(df) -> dict
    Computes descriptive statistics for dashboard KPI cards:
    avg_monthly_revenue, revenue_growth_trend, avg_monthly_costs, etc.
"""

from ingestion.loader import (
    load_data,
    validate_data,
    get_feature_summary,
    REQUIRED_COLUMNS,
    OPTIONAL_COLUMNS,
    NON_NEGATIVE_COLS,
    RATE_COLS,
)

__all__ = [
    "load_data",
    "validate_data",
    "get_feature_summary",
    "REQUIRED_COLUMNS",
    "OPTIONAL_COLUMNS",
    "NON_NEGATIVE_COLS",
    "RATE_COLS",
]
