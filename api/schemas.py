"""
Pydantic schemas for FastAPI request/response validation.
Keeps the API layer clean and auto-generates OpenAPI docs.
"""

from pydantic import BaseModel, Field
from typing import Optional


class ScenarioRequest(BaseModel):
    """Request body for the /simulate endpoint."""
    revenue_multiplier: Optional[float] = Field(
        default=1.0,
        ge=0.5, le=2.0,
        description="Scale historical revenue (e.g. 1.10 = +10%)",
    )
    marketing_spend_multiplier: Optional[float] = Field(
        default=1.0,
        ge=0.2, le=3.0,
        description="Scale marketing budget",
    )
    team_cost_multiplier: Optional[float] = Field(
        default=1.0,
        ge=0.5, le=2.0,
        description="Scale team cost (proxy for headcount)",
    )
    variable_expenses_multiplier: Optional[float] = Field(
        default=1.0,
        ge=0.1, le=2.0,
        description="Scale variable expenses",
    )
    fixed_expenses_multiplier: Optional[float] = Field(
        default=1.0,
        ge=0.5, le=2.0,
        description="Scale fixed expenses",
    )
    cash_reserves_override: Optional[float] = Field(
        default=None,
        ge=0,
        description="Override cash reserves ($) for runway calculation",
    )
    scenario_label: str = Field(
        default="Custom Scenario",
        description="Human-readable name for this scenario",
    )
    horizon_months: int = Field(
        default=6,
        ge=3, le=12,
        description="Number of months to forecast ahead",
    )


class IngestRequest(BaseModel):
    """Request body for the /ingest endpoint (inline JSON data)."""
    data: list[dict] = Field(
        description="List of monthly records matching the required schema"
    )


class ForecastRequest(BaseModel):
    """Optional parameters for the /forecast endpoint."""
    horizon_months: int = Field(default=6, ge=3, le=12)


class OptimizationRequest(BaseModel):
    """Optional parameters for the /optimize endpoint."""
    marketing_budget_cap: Optional[float] = Field(default=None, ge=0)
    team_budget_cap: Optional[float] = Field(default=None, ge=0)
    min_margin: float = Field(default=0.25, ge=0.0, le=0.8)
