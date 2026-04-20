# 🧠 AI Business Strategy Engine

> **Autonomous Decision Intelligence for Service-Based Companies**
>
> A 7-layer system that forecasts revenue, models financial health, optimizes business levers,
> and generates executive-grade strategic narratives — no spreadsheets required.

---

## Features

| Layer | Module | Capability |
|---|---|---|
| 1 | `ingestion/loader.py` | Data validation — null imputation, outlier detection, schema enforcement |
| 2 | `forecasting/prophet_model.py` | Prophet revenue forecast (3–12 months) with 80% CI + MAPE evaluation |
| 3 | `financial/modeler.py` | Cash flow, burn rate, runway, break-even probability (Monte Carlo) |
| 4 | `optimization/optimizer.py` | PuLP linear programming — optimal pricing, marketing spend, hiring timing |
| 5 | `decision/engine.py` | 5 strategic decisions + composite risk score (0–100, 5 weighted dimensions) |
| 6 | `explanation/explainer.py` | Executive narrative (rule-based MVP + OpenAI/Gemini upgrade) |
| 7 | `simulation/simulator.py` | What-if scenario analysis with delta comparison vs. baseline |
| API | `api/main.py` | FastAPI — 7 REST endpoints, auto OpenAPI docs |
| Dashboard | `dashboard/app.py` | Streamlit — 5-tab dark UI with interactive Plotly charts |

---

## Quick Start

### 1. Install Dependencies

```bash
cd "C:\Antigravity projects\ai-strategy-engine"
pip install -r requirements.txt
```

### 2. Run End-to-End Pipeline Test

```bash
python -c "
from ingestion.loader import load_data, validate_data
from forecasting.prophet_model import run_forecast
from financial.modeler import compute_all_financials
from optimization.optimizer import run_optimization
from decision.engine import generate_decisions
from explanation.explainer import build_executive_prompt

df = load_data('data/dummy_data.csv')
validate_data(df)
forecast = run_forecast(df)
print('MAPE:', forecast['mape_pct'], '%')
financials = compute_all_financials(forecast, df)
opts = run_optimization(financials, avg_forecast_revenue=forecast['avg_forecast_revenue'])
decisions = generate_decisions(forecast, financials, opts)
prompt = build_executive_prompt(decisions, financials, forecast)
print(prompt[:300])
print('Pipeline OK')
"
```

### 3. Launch Streamlit Dashboard

```bash
python -m streamlit run dashboard/app.py
```

Navigate to **http://localhost:8501** — you will be prompted to upload your CSV data to start the engine.

### 4. Start FastAPI Server

```bash
uvicorn api.main:app --reload --port 8000
```

- API docs: **http://localhost:8000/docs**
- Full decisions: **http://localhost:8000/decisions**
- Executive narrative: **http://localhost:8000/explain**

---

## Data Schema

Your CSV must contain these columns (see `data/schema.md` for full spec):

| Column | Type | Description |
|---|---|---|
| `month` | date | YYYY-MM-01 format |
| `revenue` | float | Monthly revenue ($) |
| `cac` | float | Client acquisition cost |
| `team_cost` | float | Salaries + benefits |
| `marketing_spend` | float | Paid media + events |
| `fixed_expenses` | float | Rent, software, tools |
| `variable_expenses` | float | COGS, commissions |
| `lead_conversion_rate` | float | 0–1 |
| `sales_cycle_days` | int | Average close time |
| `service_a_margin` | float | 0–1 gross margin |
| `service_b_margin` | float | 0–1 gross margin |
| `service_c_margin` | float | 0–1 gross margin |
| `cash_reserves` | float | Optional. Enables runway calc |

**Minimum**: 12 months of data required.

---

## LLM Integration (Optional)

Set environment variables before running:

```bash
# For OpenAI GPT-4o
set OPENAI_API_KEY=sk-...

# For Google Gemini Pro
set GEMINI_API_KEY=AIza...
```

Without a key, the system uses the built-in **rule-based template engine** — fully functional for demos.

---

## Project Structure

```
ai-strategy-engine/
├── data/               # Dummy dataset + schema docs
├── ingestion/          # Layer 1: Data validation
├── forecasting/        # Layer 2: Prophet forecasting
├── financial/          # Layer 3: Financial modeling
├── optimization/       # Layer 4: LP optimization
├── decision/           # Layer 5: Decision engine
├── explanation/        # Layer 6: Executive narrative
├── simulation/         # Layer 7: Scenario simulator
├── api/                # FastAPI REST layer
├── dashboard/          # Streamlit dashboard
├── docs/               # Architecture + presentation
└── requirements.txt
```

---

## Architecture

See [`docs/architecture.md`](docs/architecture.md) for the full system diagram and design decisions.

---

## Success Criteria

- ✅ MAPE < 15% on dummy dataset holdout
- ✅ All 5 decision fields populated (no None values)
- ✅ FastAPI `/decisions` returns HTTP 200 with full JSON
- ✅ Streamlit dashboard loads without error
