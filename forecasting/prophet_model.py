"""
Layer 2: Revenue Forecasting
==============================
Why Prophet?
  - Facebook Prophet handles business time-series natively: trend + seasonality + holidays
  - Robust to missing values and outliers (common in small business data)
  - Produces interpretable confidence intervals — critical for executive communication
  - Trains in seconds on 12-24 months of data (no GPU needed)
  - Changepoint detection automatically identifies inflection points (e.g., post-COVID recovery)

Why NOT ARIMA here?
  - ARIMA requires stationarity transformation (differencing) which obscures trend narrative
  - ARIMA has no built-in seasonality decomposition without SARIMA tuning

Why NOT LSTM here?
  - LSTM needs 24+ months for meaningful training (limited in early-stage companies)
  - Black-box architecture conflicts with regulation-ready explainability requirements
  - LSTM is flagged as a future upgrade path once data volume grows

Model Selection Logic:
  If n_months >= 24: use Prophet with multiplicative seasonality
  If n_months >= 12: use Prophet with additive seasonality (default — safer for small datasets)
"""

import sys as _sys
if r"C:\pylibs" not in _sys.path:
    _sys.path.insert(0, r"C:\pylibs")

import pandas as pd
import numpy as np
from prophet import Prophet
from sklearn.metrics import mean_absolute_percentage_error
from loguru import logger
from typing import Optional


# ── Forecast configuration ────────────────────────────────────────────────────
FORECAST_HORIZON_DEFAULT = 6      # Months ahead to forecast
HOLDOUT_MONTHS = 3                # Last N months used for MAPE evaluation
MAPE_WARNING_THRESHOLD = 0.15     # >15% MAPE triggers a data quality warning
CONFIDENCE_INTERVAL = 0.80        # Prophet uncertainty interval width


def run_forecast(
    df: pd.DataFrame,
    horizon_months: int = FORECAST_HORIZON_DEFAULT,
    confidence_interval: float = CONFIDENCE_INTERVAL,
) -> dict:
    """
    Run Prophet revenue forecast and return structured results.

    Args:
        df: Validated business metrics DataFrame (requires 'month', 'revenue' columns)
        horizon_months: Number of future months to forecast (3–6 recommended)
        confidence_interval: Width of the uncertainty band (0.80 = 80% CI)

    Returns:
        {
            "forecast": DataFrame with ds, yhat, yhat_lower, yhat_upper columns,
            "mape": float (on holdout period),
            "model_name": str,
            "seasonality_mode": str,
            "horizon_months": int,
            "last_known_revenue": float,
            "growth_momentum": float (% change last 3 months),
        }
    """
    n_months = len(df)
    logger.info("Starting revenue forecast | {} months of history | {} month horizon", n_months, horizon_months)

    # ── Prepare Prophet input (requires columns: ds, y) ────────────────────
    prophet_df = pd.DataFrame({
        "ds": df["month"],
        "y": df["revenue"],
    })

    # ── Model selection ─────────────────────────────────────────────────────
    # Always use ADDITIVE seasonality for service-business revenue.
    # Multiplicative mode multiplies trend × seasonal factor — on growing
    # revenue this compounds exponentially and produces wildly inflated forecasts.
    # Additive mode adds seasonal swings as a fixed offset, which is correct
    # for businesses where seasonality doesn't scale with revenue magnitude.
    seasonality_mode = "additive"
    logger.info("Using ADDITIVE seasonality ({} months of history)", n_months)

    # ── Single-train, true out-of-sample evaluation ──────────────────────────
    # Strategy: Train Prophet ONCE on the first (n - HOLDOUT) months only.
    # Then predict (HOLDOUT + horizon) months forward in one shot:
    #   - First HOLDOUT months → compare to actual → real out-of-sample MAPE
    #   - Last horizon months  → the forward forecast delivered to the dashboard
    #
    # This avoids the previous in-sample bug (MAPE=0%) where the model trained
    # on all 12 months and predicted those same months back, getting a trivially
    # perfect score. It also avoids the original double-training overhead.
    train_df = prophet_df.iloc[:-HOLDOUT_MONTHS]
    holdout_actual = prophet_df["y"].values[-HOLDOUT_MONTHS:]

    model = Prophet(
        interval_width=confidence_interval,
        seasonality_mode=seasonality_mode,
        yearly_seasonality="auto",       # Only fit annual cycle when data supports it
        weekly_seasonality=False,        # Monthly data — weekly patterns irrelevant
        daily_seasonality=False,
        changepoint_prior_scale=0.03,    # Conservative: prevents trend over-extrapolation
        seasonality_prior_scale=5.0,     # Conservative: dampens seasonal amplitude
    )
    model.fit(train_df)

    # Predict HOLDOUT + horizon months in a single forward pass
    future = model.make_future_dataframe(periods=HOLDOUT_MONTHS + horizon_months, freq="MS")
    forecast = model.predict(future)

    # True out-of-sample MAPE: first HOLDOUT predictions vs actual holdout months
    predicted_window = forecast.tail(HOLDOUT_MONTHS + horizon_months)
    holdout_pred = predicted_window.head(HOLDOUT_MONTHS)["yhat"].values
    mape = mean_absolute_percentage_error(holdout_actual, holdout_pred)

    logger.info("Out-of-sample MAPE: {:.1%} (target < {:.0%})", mape, MAPE_WARNING_THRESHOLD)
    if mape > MAPE_WARNING_THRESHOLD:
        logger.warning(
            "MAPE {:.1%} exceeds {:.0%} threshold. "
            "Consider enriching data with more months or seasonal markers.",
            mape, MAPE_WARNING_THRESHOLD
        )

    # Forward forecast: the last horizon_months from the same prediction run
    future_forecast = predicted_window.tail(horizon_months)[["ds", "yhat", "yhat_lower", "yhat_upper"]].copy()
    future_forecast.columns = ["month", "revenue_forecast", "forecast_lower", "forecast_upper"]
    # ── Sanity clamp ──────────────────────────────────────────────────────────
    # If any forecast value exceeds 3× the historical maximum, the model has
    # extrapolated into fantasy territory. Cap to a realistic ceiling.
    max_historical_revenue = df["revenue"].max()
    ceiling = max_historical_revenue * 3.0
    future_forecast["revenue_forecast"] = future_forecast["revenue_forecast"].clip(upper=ceiling)
    future_forecast["forecast_upper"]   = future_forecast["forecast_upper"].clip(upper=ceiling)
    future_forecast["forecast_lower"]   = future_forecast["forecast_lower"].clip(lower=0, upper=ceiling)

    # ── Growth momentum: avg % change over last 3 months ───────────────────
    recent_growth = df["revenue"].pct_change().tail(3).mean()

    logger.success(
        "Forecast complete | Next {} months | Avg forecast: ${:,.0f}",
        horizon_months,
        future_forecast["revenue_forecast"].mean(),
    )

    return {
        "forecast": future_forecast,
        "mape": round(mape, 4),
        "mape_pct": round(mape * 100, 2),
        "model_name": "Prophet",
        "seasonality_mode": seasonality_mode,
        "horizon_months": horizon_months,
        "last_known_revenue": round(df["revenue"].iloc[-1], 2),
        "growth_momentum": round(recent_growth * 100, 2),
        "avg_forecast_revenue": round(future_forecast["revenue_forecast"].mean(), 2),
        "forecast_upper_avg": round(future_forecast["forecast_upper"].mean(), 2),
        "forecast_lower_avg": round(future_forecast["forecast_lower"].mean(), 2),
    }


def evaluate_forecast_accuracy(actual: pd.Series, predicted: pd.Series) -> dict:
    """
    Compute forecast accuracy metrics for model benchmarking.
    Returns MAPE and MAE to give both relative and absolute error context.
    """
    actual = np.array(actual)
    predicted = np.array(predicted)
    mape = mean_absolute_percentage_error(actual, predicted)
    mae = np.mean(np.abs(actual - predicted))
    return {
        "mape": round(mape, 4),
        "mape_pct": round(mape * 100, 2),
        "mae": round(mae, 2),
        "accuracy_grade": (
            "Excellent" if mape < 0.05 else
            "Good" if mape < 0.10 else
            "Acceptable" if mape < 0.15 else
            "Poor — review data quality"
        ),
    }
