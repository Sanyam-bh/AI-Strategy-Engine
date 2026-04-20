"""
Layer 2: Revenue Forecasting
==============================
Time-series revenue forecasting using Facebook Prophet. Automatically selects
additive or multiplicative seasonality based on data history length, evaluates
accuracy with a holdout MAPE, and returns confidence-interval-bounded projections.

Model Selection Logic
---------------------
  n_months >= 24 → multiplicative seasonality (captures proportional growth swings)
  n_months <  24 → additive seasonality     (safer for limited data — less overfitting)

Public API
----------
run_forecast(df, horizon_months=6, confidence_interval=0.80) -> dict
    Main entry point. Accepts a validated DataFrame with 'month' and 'revenue'
    columns and returns:
        forecast          : DataFrame — ds, yhat, yhat_lower, yhat_upper
        mape              : float     — holdout MAPE (3-month window)
        mape_pct          : float     — MAPE as a percentage
        model_name        : str       — "Prophet"
        seasonality_mode  : str       — "additive" | "multiplicative"
        horizon_months    : int
        last_known_revenue: float
        growth_momentum   : float     — avg % change over last 3 months
        avg_forecast_revenue : float
        forecast_upper_avg   : float
        forecast_lower_avg   : float

evaluate_forecast_accuracy(actual, predicted) -> dict
    Standalone accuracy evaluation returning MAPE, MAE, and a letter grade.
    Useful for model benchmarking or A/B comparison.

Configuration Constants
-----------------------
FORECAST_HORIZON_DEFAULT = 6      months
HOLDOUT_MONTHS           = 3      months reserved for MAPE evaluation
MAPE_WARNING_THRESHOLD   = 0.15   triggers a data-quality warning if exceeded
CONFIDENCE_INTERVAL      = 0.80   Prophet uncertainty interval width
"""

from forecasting.prophet_model import (
    run_forecast,
    evaluate_forecast_accuracy,
    FORECAST_HORIZON_DEFAULT,
    HOLDOUT_MONTHS,
    MAPE_WARNING_THRESHOLD,
    CONFIDENCE_INTERVAL,
)

__all__ = [
    "run_forecast",
    "evaluate_forecast_accuracy",
    "FORECAST_HORIZON_DEFAULT",
    "HOLDOUT_MONTHS",
    "MAPE_WARNING_THRESHOLD",
    "CONFIDENCE_INTERVAL",
]
