# System Architecture — AI Business Strategy Engine

## Overview

The engine is a **7-layer decision intelligence pipeline** that converts raw business metrics into executive-grade strategic decisions. Each layer is independently testable and loosely coupled.

## System Architecture Diagram

```mermaid
flowchart TD
    subgraph Input["📥 Data Input"]
        CSV["Monthly Business Data CSV\n(revenue, costs, marketing, team, services)"]
    end

    subgraph L1["Layer 1 — Ingestion & Validation"]
        Loader["ingestion/loader.py\nload_data · validate_data · get_feature_summary\nEnforces 12-month minimum, null imputation,\noutlier detection (IQR), non-negativity checks"]
    end

    subgraph L2["Layer 2 — Revenue Forecasting"]
        Prophet["forecasting/prophet_model.py\nFacebook Prophet: trend + seasonality + CI\nHorizon: 3–6 months | Holdout MAPE evaluation\nOutputs: forecast_df, mape, growth_momentum"]
    end

    subgraph L3["Layer 3 — Financial Modeling"]
        Modeler["financial/modeler.py\nCash Flow · Burn Rate · Runway\nBreak-even probability (Monte Carlo, 10K sims)\nProjected margin per forecast month"]
    end

    subgraph L4["Layer 4 — Optimization"]
        Optimizer["optimization/optimizer.py\nPuLP linear programming\nObjective: Maximize profit\nDecision vars: price × marketing × team\nConstraints: margin ≥ 20%, budget caps"]
    end

    subgraph L5["Layer 5 — Decision Engine"]
        Engine["decision/engine.py\n5 strategic decisions: Pricing · Hiring\nService Expansion · Cost Optimization · Marketing\nComposite Risk Score (5 weighted dimensions, 0–100)"]
    end

    subgraph L6["Layer 6 — Explanation"]
        Explainer["explanation/explainer.py\nMcKinsey-style executive narrative\nRule-based MVP + OpenAI/Gemini upgrade path\nOutputs 5-section board-ready briefing"]
    end

    subgraph L7["Layer 7 — Simulation"]
        Simulator["simulation/simulator.py\n6 pre-built scenario templates\nCustom override support (price/marketing/team)\nDelta comparison: baseline vs scenario"]
    end

    subgraph Outputs["📤 Outputs"]
        API["FastAPI REST\napi/main.py\n7 endpoints: /ingest · /forecast · /financials\n/optimize · /decisions · /explain · /simulate"]
        Dashboard["Streamlit Dashboard\ndashboard/app.py\n5 tabs: Forecast · Financials · Decisions\nScenarios · Executive Report"]
    end

    CSV --> L1 --> L2 --> L3 --> L4 --> L5 --> L6
    L5 --> L7
    L3 --> L7
    L2 --> L7
    L5 --> Outputs
    L6 --> Outputs
    L7 --> Outputs
```

## Data Flow

```
CSV / Upload
     │
     ▼
[L1] validate_data()         → validated DataFrame
     │
     ▼
[L2] run_forecast()          → {forecast_df, mape, growth_momentum, CIs}
     │
     ▼
[L3] compute_all_financials() → {cash_flow, burn_rate, runway, margins, projected_df}
     │
     ▼
[L4] run_optimization()      → {optimal_price_mult, marketing_spend, hiring_model}
     │
     ▼
[L5] generate_decisions()    → {pricing, hiring, services, cost_opt, marketing, risk}
     │
     ├──▶ [L6] generate_full_report() → executive_narrative (str)
     │
     └──▶ [L7] run_scenario(overrides) → delta_comparison
```

## Tech Stack

| Layer | Technology | Rationale |
|---|---|---|
| Forecasting | Facebook Prophet | Interpretable, handles missing data, seasonality-aware |
| Financial | Pandas + NumPy | In-memory DataFrames matching accounting conventions |
| Optimization | PuLP + CBC | Open-source LP solver, auditable constraints |
| API | FastAPI + Pydantic | Async, auto-OpenAPI docs, strict type validation |
| Dashboard | Streamlit + Plotly | Rapid analytics UI with interactive charts |
| Logging | Loguru | Structured logs with success/warning levels |
| LLM (optional) | OpenAI GPT-4o / Gemini Pro | Plug-in narrative upgrade, no-key MVP mode |

## Key Design Decisions

1. **Prophet over ARIMA/LSTM**: Interpretability is critical for executive communication. Prophet's seasonality decomposition directly maps to business explanations (Q4 surge, January dip). ARIMA requires stationarity transformations that obscure trend narrative. LSTM needs 24+ months.

2. **LP over ML for Optimization**: Linear programming produces globally optimal solutions that are fully auditable. Every decision variable and constraint is business-readable. ML models would be black boxes inappropriate for resource allocation.

3. **Monte Carlo Break-even Probability**: Rather than point-estimate break-even, we use 10,000 revenue simulations from the Prophet 80% CI to give executives a probabilistic view. This is standard in venture finance and management consulting.

4. **Rule-based LLM fallback**: The template engine ensures the system works without any API key for demos, client pitches, and regulated environments where external API calls are restricted.

5. **Stateless simulation layer**: The scenario simulator is a pure function — no global state mutation. This allows the Streamlit slider callbacks and API `/simulate` endpoint to share the same logic without coupling.
