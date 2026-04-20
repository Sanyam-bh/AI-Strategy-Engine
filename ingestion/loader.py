"""
Layer 1: Data Ingestion & Validation
=====================================
Business Logic:
  - Enforces a minimum 12-month history (statistical significance for forecasting)
  - Validates all financial fields for non-negativity and logical consistency
  - Flags data quality issues as warnings rather than hard failures where possible
    so analysts can make an informed decision about proceeding
  - Returns a clean, standardised DataFrame with proper dtypes
"""

import pandas as pd
import numpy as np
from pathlib import Path
from loguru import logger
from typing import Union


# ── Minimum data quality thresholds ──────────────────────────────────────────
MIN_MONTHS = 12          # Minimum historical months required for reliable forecast
MAX_MISSING_PCT = 0.10   # Max 10% missing values allowed per column
OUTLIER_IQR_FACTOR = 3.0 # Revenue outlier fence = median ± 3×IQR


REQUIRED_COLUMNS = [
    "month", "revenue", "cac", "team_cost", "marketing_spend",
    "fixed_expenses", "variable_expenses", "lead_conversion_rate",
    "sales_cycle_days", "service_a_margin", "service_b_margin",
    "service_c_margin",
]

OPTIONAL_COLUMNS = ["cash_reserves"]

NON_NEGATIVE_COLS = [
    "revenue", "cac", "team_cost", "marketing_spend",
    "fixed_expenses", "variable_expenses", "sales_cycle_days",
]

RATE_COLS = ["lead_conversion_rate", "service_a_margin", "service_b_margin", "service_c_margin"]


def load_data(source: Union[str, Path, pd.DataFrame]) -> pd.DataFrame:
    """
    Load business metrics from a CSV file path or a pre-built DataFrame.
    Returns a clean DataFrame sorted chronologically by month.
    """
    if isinstance(source, pd.DataFrame):
        df = source.copy()
        logger.info("Data loaded from in-memory DataFrame ({} rows)", len(df))
    else:
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Data file not found: {path}")
        df = pd.read_csv(path)
        logger.info("Data loaded from '{}' ({} rows)", path.name, len(df))

    # Normalise column names — strip whitespace, lowercase
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

    # Parse the month column as a proper datetime
    df["month"] = pd.to_datetime(df["month"])
    df = df.sort_values("month").reset_index(drop=True)

    return df


def validate_data(df: pd.DataFrame) -> dict:
    """
    Run all data quality checks and return a validation report.
    Raises ValueError for blocking issues; logs warnings for soft issues.

    Returns:
        report (dict): {
            "status": "ok" | "warning" | "error",
            "issues": [list of issue descriptions],
            "rows": int,
            "months": int,
        }
    """
    issues = []
    status = "ok"

    # ── 1. Required columns ─────────────────────────────────────────────────
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    # ── 2. Minimum month coverage ────────────────────────────────────────────
    n_months = len(df)
    if n_months < MIN_MONTHS:
        raise ValueError(
            f"Only {n_months} months of data provided. "
            f"Minimum {MIN_MONTHS} required for reliable forecasting."
        )

    # ── 3. Missing values ───────────────────────────────────────────────────
    for col in REQUIRED_COLUMNS:
        missing_pct = df[col].isna().mean()
        if missing_pct > 0:
            if missing_pct > MAX_MISSING_PCT:
                issues.append(f"BLOCKING: '{col}' has {missing_pct:.1%} missing values (limit: {MAX_MISSING_PCT:.0%})")
                status = "error"
            else:
                issues.append(f"WARNING: '{col}' has {missing_pct:.1%} missing values — will interpolate")
                status = "warning"
                df[col] = df[col].interpolate(method="linear")

    if status == "error":
        raise ValueError("Data quality errors found:\n  " + "\n  ".join(issues))

    # ── 4. Non-negativity checks ────────────────────────────────────────────
    for col in NON_NEGATIVE_COLS:
        neg_count = (df[col] < 0).sum()
        if neg_count > 0:
            issues.append(f"WARNING: '{col}' has {neg_count} negative values — floored to 0")
            status = "warning"
            df[col] = df[col].clip(lower=0)

    # ── 5. Rate columns must be 0–1 ─────────────────────────────────────────
    for col in RATE_COLS:
        out_of_range = ((df[col] < 0) | (df[col] > 1)).sum()
        if out_of_range > 0:
            issues.append(f"WARNING: '{col}' has {out_of_range} values outside [0,1] — clipped")
            status = "warning"
            df[col] = df[col].clip(0, 1)

    # ── 6. Revenue outlier detection (IQR method) ────────────────────────────
    Q1, Q3 = df["revenue"].quantile([0.25, 0.75])
    IQR = Q3 - Q1
    lower_fence = Q1 - OUTLIER_IQR_FACTOR * IQR
    upper_fence = Q3 + OUTLIER_IQR_FACTOR * IQR
    outliers = df[(df["revenue"] < lower_fence) | (df["revenue"] > upper_fence)]
    if not outliers.empty:
        months = outliers["month"].dt.strftime("%Y-%m").tolist()
        issues.append(f"WARNING: Revenue outliers detected in months: {months}")
        if status == "ok":
            status = "warning"

    # ── 7. Validate costs don't consistently exceed revenue ─────────────────
    df["_total_costs"] = (
        df["team_cost"] + df["marketing_spend"] +
        df["fixed_expenses"] + df["variable_expenses"]
    )
    loss_months = (df["_total_costs"] > df["revenue"]).sum()
    if loss_months > n_months * 0.5:
        issues.append(
            f"WARNING: Costs exceeded revenue in {loss_months}/{n_months} months. "
            "Company may be in a loss position — burn rate analysis critical."
        )
        if status == "ok":
            status = "warning"
    df.drop(columns=["_total_costs"], inplace=True)

    # ── 8. Add optional cash_reserves column if missing ─────────────────────
    if "cash_reserves" not in df.columns:
        df["cash_reserves"] = 0.0
        issues.append("INFO: 'cash_reserves' not found — defaulted to 0 (runway analysis unavailable)")

    report = {"status": status, "issues": issues, "rows": len(df), "months": n_months}

    if issues:
        for issue in issues:
            logger.warning(issue) if "WARNING" in issue or "BLOCKING" in issue else logger.info(issue)
    else:
        logger.success("Data validation passed with no issues ({} months)", n_months)

    return report


def get_feature_summary(df: pd.DataFrame) -> dict:
    """
    Returns descriptive statistics for the dashboard header KPI cards.
    Computes derived fields (total costs, cash flow, profit margin) on the fly.
    """
    df = df.copy()
    df["total_costs"] = (
        df["team_cost"] + df["marketing_spend"] +
        df["fixed_expenses"] + df["variable_expenses"]
    )
    df["cash_flow"] = df["revenue"] - df["total_costs"]
    df["profit_margin"] = df["cash_flow"] / df["revenue"]

    return {
        "total_months": len(df),
        "date_range": f"{df['month'].min().strftime('%b %Y')} → {df['month'].max().strftime('%b %Y')}",
        "avg_monthly_revenue": round(df["revenue"].mean(), 2),
        "revenue_growth_trend": round(
            ((df["revenue"].iloc[-1] - df["revenue"].iloc[0]) / df["revenue"].iloc[0]) * 100, 2
        ),
        "avg_profit_margin": round(df["profit_margin"].mean() * 100, 2),
        "avg_monthly_cash_flow": round(df["cash_flow"].mean(), 2),
        "avg_cac": round(df["cac"].mean(), 2),
        "avg_conversion_rate": round(df["lead_conversion_rate"].mean() * 100, 2),
        "best_service_margin": max(
            df["service_a_margin"].mean(),
            df["service_b_margin"].mean(),
            df["service_c_margin"].mean(),
        ),
        "best_service": ["Service A", "Service B", "Service C"][
            np.argmax([
                df["service_a_margin"].mean(),
                df["service_b_margin"].mean(),
                df["service_c_margin"].mean(),
            ])
        ],
    }
