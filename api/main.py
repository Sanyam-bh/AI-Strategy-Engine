"""
FastAPI REST Layer — AI Business Strategy Engine
=================================================
Provides 7 endpoints exposing the full decision intelligence pipeline.
All endpoints share a single in-memory state (loaded data, cached results)
so the pipeline runs once and responses are fast for subsequent calls.

Set DATA_PATH environment variable to override the default dummy data path.
"""

import os
from pathlib import Path
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger

from ingestion.loader import load_data, validate_data, get_feature_summary
from forecasting.prophet_model import run_forecast
from financial.modeler import compute_all_financials
from optimization.optimizer import run_optimization
from decision.engine import generate_decisions
from explanation.explainer import generate_full_report, build_executive_prompt
from simulation.simulator import run_scenario, compare_scenarios, SCENARIO_TEMPLATES
from api.schemas import ScenarioRequest, ForecastRequest, OptimizationRequest

# ── Global pipeline state (in-memory cache) ───────────────────────────────────
_state: dict = {}

DEFAULT_DATA_PATH = Path(__file__).parent.parent / "data" / "dummy_data.csv"


def _run_full_pipeline(df: pd.DataFrame, horizon: int = 6):
    """Run the complete 5-layer pipeline and cache results."""
    validate_data(df)
    forecast = run_forecast(df, horizon_months=horizon)
    financials = compute_all_financials(forecast, df)
    optimization = run_optimization(
        financials=financials,
        avg_forecast_revenue=forecast["avg_forecast_revenue"],
    )
    decisions = generate_decisions(forecast, financials, optimization)
    return forecast, financials, optimization, decisions


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load default dataset on startup so endpoints are ready immediately."""
    data_path = os.getenv("DATA_PATH", str(DEFAULT_DATA_PATH))
    try:
        df = load_data(data_path)
        forecast, financials, optimization, decisions = _run_full_pipeline(df)
        _state.update({
            "df": df,
            "forecast": forecast,
            "financials": financials,
            "optimization": optimization,
            "decisions": decisions,
        })
        logger.success("Pipeline loaded on startup | {} months of data", len(df))
    except Exception as e:
        logger.warning("Startup pipeline failed: {} — endpoints will require /ingest first", e)
    yield


app = FastAPI(
    title="AI Business Strategy Engine",
    description=(
        "Multi-layer decision intelligence system for service-based companies. "
        "Forecasts revenue, models cash flow, optimizes business levers, and "
        "generates executive-grade strategic narratives."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _require_pipeline():
    """Guard: raise 400 if pipeline hasn't been run yet."""
    if "df" not in _state:
        raise HTTPException(
            status_code=400,
            detail="No data loaded. POST to /ingest first or ensure data/dummy_data.csv exists.",
        )


# ── Endpoints ──────────────────────────────────────────────────────────────────

@app.post("/ingest", summary="Upload & validate business data CSV")
async def ingest(file: UploadFile = File(...)):
    """
    Upload a CSV file matching the required schema.
    Validates the data and runs the full pipeline.
    Returns the validation report and feature summary.
    """
    try:
        import io
        contents = await file.read()
        df = pd.read_csv(io.StringIO(contents.decode("utf-8")))
        df = load_data(df)
        report = validate_data(df)
        summary = get_feature_summary(df)

        forecast, financials, optimization, decisions = _run_full_pipeline(df)
        _state.update({
            "df": df,
            "forecast": forecast,
            "financials": financials,
            "optimization": optimization,
            "decisions": decisions,
        })

        return {
            "status": "success",
            "validation": report,
            "feature_summary": summary,
            "message": f"Pipeline loaded with {len(df)} months of data",
        }
    except Exception as e:
        raise HTTPException(status_code=422, detail=str(e))


@app.get("/forecast", summary="Get revenue forecast")
def get_forecast(horizon_months: int = 6):
    """
    Returns Prophet revenue forecast for the next N months with confidence bands.
    Includes MAPE, growth momentum, and model metadata.
    """
    _require_pipeline()
    forecast = _state["forecast"]
    return {
        "mape": forecast["mape"],
        "mape_pct": forecast["mape_pct"],
        "model": forecast["model_name"],
        "seasonality_mode": forecast["seasonality_mode"],
        "horizon_months": forecast["horizon_months"],
        "last_known_revenue": forecast["last_known_revenue"],
        "growth_momentum_pct": forecast["growth_momentum"],
        "avg_forecast_revenue": forecast["avg_forecast_revenue"],
        "forecast_upper_avg": forecast["forecast_upper_avg"],
        "forecast_lower_avg": forecast["forecast_lower_avg"],
        "forecast_table": __import__("json").loads(forecast["forecast"].to_json(orient="records", date_format="iso")),
    }


@app.get("/financials", summary="Get comprehensive financial metrics")
def get_financials():
    """
    Returns historical and projected financial metrics:
    cash flow, margins, burn rate, runway, break-even probability.
    """
    _require_pipeline()
    f = _state["financials"]
    return {
        "historical": {
            "avg_monthly_revenue": f["historical_avg_revenue"],
            "avg_margin_pct": f["historical_avg_margin_pct"],
            "avg_cash_flow": f["historical_avg_cash_flow"],
        },
        "latest": {
            "revenue": f["latest_revenue"],
            "total_costs": f["latest_total_costs"],
            "cash_flow": f["latest_cash_flow"],
            "profit_margin_pct": f["latest_profit_margin_pct"],
        },
        "growth": f["growth"],
        "survival": {
            "burn_rate": f["burn_rate"],
            "cash_reserves": f["cash_reserves"],
            "runway_months": f["runway_months"],
        },
        "projections": {
            "avg_projected_cash_flow": f["avg_projected_cash_flow"],
            "avg_projected_margin_pct": f["avg_projected_margin_pct"],
            "avg_breakeven_probability": f["avg_breakeven_probability"],
            "projected_table": __import__("json").loads(f["projected_df"].to_json(orient="records", date_format="iso")),
        },
        "cost_breakdown": f["cost_breakdown"],
        "service_margins": f["service_margins"],
    }


@app.get("/optimize", summary="Get LP optimization results")
def get_optimization():
    """
    Returns PuLP linear programming optimization output:
    optimal price multiplier, marketing spend, and hiring model.
    """
    _require_pipeline()
    opt = _state["optimization"]
    # Exclude hiring_model from top-level to keep response clean
    return {k: v for k, v in opt.items() if k not in ("hiring_model",)} | {
        "hiring_model": opt.get("hiring_model", {}),
    }


@app.get("/decisions", summary="Get full strategic decision output")
def get_decisions():
    """
    Returns the complete decision engine output:
    pricing, hiring, service expansion, cost optimization, marketing, and risk score.
    """
    _require_pipeline()
    return _state["decisions"]


@app.get("/explain", summary="Get AI-generated executive narrative")
def get_explanation(provider: str = "template"):
    """
    Generates an executive narrative from the pipeline outputs.
    Set ?provider=openai or ?provider=gemini to use an LLM (requires API key env var).
    Defaults to the rule-based template engine.
    """
    _require_pipeline()
    report = generate_full_report(
        decisions=_state["decisions"],
        financials=_state["financials"],
        forecast_result=_state["forecast"],
        llm_provider=provider if provider != "template" else None,
    )
    return report


@app.post("/simulate", summary="Run a scenario with custom overrides")
def simulate(request: ScenarioRequest):
    """
    Re-runs the pipeline with modified inputs to simulate a business decision.
    Returns delta comparison vs. current baseline.
    """
    _require_pipeline()
    overrides = {k: v for k, v in request.model_dump().items()
                 if k not in ("scenario_label", "horizon_months") and v is not None
                 and (isinstance(v, float) and v != 1.0 or k == "cash_reserves_override")}

    scenario = run_scenario(
        base_df=_state["df"],
        overrides=overrides,
        horizon_months=request.horizon_months,
        scenario_label=request.scenario_label,
    )

    # Build baseline-equivalent dict for delta comparison
    baseline_like = {
        "financials": _state["financials"],
        "decisions": _state["decisions"],
    }
    comparison = compare_scenarios(baseline_like, scenario)

    return {
        "scenario_label": request.scenario_label,
        "overrides_applied": overrides,
        "delta_vs_baseline": comparison,
        "full_scenario_decisions": scenario.get("decisions", {}),
        "full_scenario_financials": {
            k: v for k, v in scenario.get("financials", {}).items()
            if k != "projected_df"
        },
    }


@app.get("/health", summary="Health check")
def health():
    return {
        "status": "ok",
        "pipeline_loaded": "df" in _state,
        "data_months": len(_state["df"]) if "df" in _state else 0,
    }
