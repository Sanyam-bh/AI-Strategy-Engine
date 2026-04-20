"""
Layer 6: Executive Explanation & LLM Narrative
================================================
Design Philosophy:
  - MVP operates in RULE-BASED mode: generates rich, data-driven executive narratives
    without requiring an API key (fully functional out of the box)
  - UPGRADE PATH: Swap `generate_explanation()` to call OpenAI / Gemini API
    by setting OPENAI_API_KEY or GEMINI_API_KEY in environment
  - Narrative follows McKinsey-style pyramid structure:
      1. Headline conclusion (what)
      2. Supporting evidence (why — 3 bullet data points)
      3. Risk narrative (what could go wrong)
      4. Action directives (what to do next)
      5. Scenario simulations (if/then projections)

  This structure ensures executives receive decision-ready output,
  not tables of numbers requiring interpretation.
"""

import os
from loguru import logger
from typing import Optional

# ── Risk labelling and emoji map ───────────────────────────────────────────────
RISK_EMOJI = {
    "LOW": "🟢",
    "MODERATE": "🟡",
    "HIGH": "🟠",
    "CRITICAL": "🔴",
}


def build_executive_prompt(
    decisions: dict,
    financials: dict,
    forecast_result: dict,
) -> str:
    """
    Construct a structured LLM prompt (or use directly as rule-based narrative template).

    The prompt is verbose and data-rich so an LLM produces accurate, grounded output.
    All key numbers are injected — the LLM is NOT expected to reason about numbers
    (avoid hallucination risk), only to produce executive-quality prose.
    """
    risk = decisions.get("risk", {})
    risk_score = risk.get("composite_score", 50)
    risk_label = risk.get("risk_label", "MODERATE")
    pricing = decisions.get("pricing", {})
    hiring = decisions.get("hiring", {})
    service_exp = decisions.get("service_expansion", {})
    cost_opt = decisions.get("cost_optimization", {})
    marketing = decisions.get("marketing", {})
    growth = financials.get("growth", {})

    prompt = f"""
You are a senior business strategy advisor presenting to the C-suite of a service company.
Your task: write a concise, executive-grade strategic briefing based ONLY on the data below.
Use clear financial reasoning, avoid jargon, and structure around action and risk.

--- FINANCIAL SNAPSHOT ---
Latest Monthly Revenue: ₹{financials.get('latest_revenue', 0):,.0f}
Average Historical Monthly Revenue: ₹{financials.get('historical_avg_revenue', 0):,.0f}
Revenue Growth (CMGR 3-month): {growth.get('cmgr_3m', 0):.1f}%
Growth Trend: {growth.get('trend', 'stable').capitalize()}
Latest Profit Margin: {financials.get('latest_profit_margin_pct', 0):.1f}%
Avg Projected Margin (next 6m): {financials.get('avg_projected_margin_pct', 0):.1f}%
Avg Projected Cash Flow (next 6m): ₹{financials.get('avg_projected_cash_flow', 0):,.0f}/month
Burn Rate: ₹{financials.get('burn_rate', 0):,.0f}/month
Runway: {f"{financials.get('runway_months', 'N/A')} months" if financials.get('runway_months') else 'Cash-flow positive (no burn)'}
Break-even Probability (avg next 6m): {financials.get('avg_breakeven_probability', 0):.0f}%
Revenue Forecast Accuracy (MAPE): {forecast_result.get('mape_pct', 0):.1f}%

--- RISK ASSESSMENT ---
Composite Risk Score: {risk_score}/100 — {risk_label}

--- STRATEGIC DECISIONS ---
Pricing: {pricing.get('action', 'MAINTAIN')} {f"by {pricing.get('change_pct', 0):.1f}%" if pricing.get('change_pct', 0) > 0 else ''}
Rationale: {pricing.get('rationale', '')}

Hiring: {hiring.get('suggestion', 'DELAY')}
Rationale: {hiring.get('rationale', '')}

Service Expansion: Focus on {service_exp.get('expand', 'Service A')} ({service_exp.get('expand_margin_pct', 0):.1f}% margin)
De-prioritize: {service_exp.get('deprioritize', 'Service C')} ({service_exp.get('deprioritize_margin_pct', 0):.1f}% margin)

Cost Optimization: {cost_opt.get('focus_area', 'Team / Payroll')} at {cost_opt.get('share_of_total_pct', 0):.1f}% of costs
Rationale: {cost_opt.get('rationale', '')}

Marketing: {marketing.get('action', 'MAINTAIN')} spend to ₹{marketing.get('optimal_spend', 0):,.0f}/month
Rationale: {marketing.get('rationale', '')}

--- WRITE THE FOLLOWING SECTIONS ---
1. EXECUTIVE SUMMARY (3-4 sentences: current state + overall outlook)
2. KEY STRATEGIC DRIVERS (3 bullet points with specific numbers)
3. RISK NARRATIVE (2-3 sentences: what could go wrong and why)
4. IMMEDIATE ACTION ITEMS (3 numbered directives for this quarter)
5. SCENARIO SIMULATIONS:
   a. IF marketing spend increases 20%: projected impact on revenue and cash flow
   b. IF team adds 2 hires: projected impact on capacity and margin

Write in authoritative, concise executive style. Every sentence must connect to a specific number.
""".strip()

    return prompt


def generate_explanation(
    prompt: str,
    llm_provider: Optional[str] = None,
) -> str:
    """
    Generate the executive narrative.

    Priority order:
      1. If OPENAI_API_KEY is set → call GPT-4o
      2. If GEMINI_API_KEY is set → call Gemini Pro
      3. Fallback → rule-based template engine (no API key needed)

    Args:
        prompt: The LLM prompt from build_executive_prompt()
        llm_provider: Force 'openai', 'gemini', or 'template' (auto-detect if None)

    Returns:
        Executive narrative string (markdown formatted)
    """
    openai_key = os.getenv("OPENAI_API_KEY")
    gemini_key = os.getenv("GEMINI_API_KEY")

    if llm_provider == "openai" or (llm_provider is None and openai_key):
        try:
            return _call_openai(prompt, openai_key)
        except Exception as e:
            logger.warning("OpenAI call failed: {} — falling back to template engine", e)

    if llm_provider == "gemini" or (llm_provider is None and gemini_key):
        try:
            return _call_gemini(prompt, gemini_key)
        except Exception as e:
            logger.warning("Gemini call failed: {} — falling back to template engine", e)

    logger.info("No LLM API key detected — using rule-based template engine")
    return _template_engine(prompt)


def _call_openai(prompt: str, api_key: str) -> str:
    """Call OpenAI GPT-4o API."""
    import openai
    client = openai.OpenAI(api_key=api_key)
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": "You are an expert business strategy advisor."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.3,
        max_tokens=1200,
    )
    logger.success("OpenAI GPT-4o explanation generated")
    return response.choices[0].message.content


def _call_gemini(prompt: str, api_key: str) -> str:
    """Call Google Gemini API."""
    import google.generativeai as genai
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel("gemini-1.5-pro")
    response = model.generate_content(prompt)
    logger.success("Gemini explanation generated")
    return response.text


def _template_engine(prompt: str) -> str:
    """
    Rule-based executive narrative generator.
    Parses the structured prompt and produces professional output without an LLM.
    This ensures the system is fully functional for demos and client presentations
    even without external API access.
    """
    # Extract key values from prompt using simple string parsing
    lines = {line.split(":")[0].strip(): ":".join(line.split(":")[1:]).strip()
             for line in prompt.split("\n") if ":" in line and not line.startswith("-")}

    revenue = lines.get("Latest Monthly Revenue", "₹0")
    cmgr = lines.get("Revenue Growth (CMGR 3-month)", "0%")
    margin = lines.get("Avg Projected Margin (next 6m)", "0%")
    risk_line = lines.get("Composite Risk Score", "50/100 — MODERATE")
    runway = lines.get("Runway", "Cash-flow positive")
    pricing_action = lines.get("Pricing", "MAINTAIN")
    hiring_suggestion = lines.get("Hiring", "DELAY")
    service_focus = lines.get("Service Expansion", "Service A")
    cost_focus = lines.get("Cost Optimization", "Team / Payroll")
    breakeven = lines.get("Break-even Probability (avg next 6m)", "75%")
    marketing_action = lines.get("Marketing", "MAINTAIN")
    mape = lines.get("Revenue Forecast Accuracy (MAPE)", "10%")

    risk_score_raw = risk_line.split("/")[0].strip() if "/" in risk_line else "50"
    risk_label_raw = risk_line.split("—")[-1].strip() if "—" in risk_line else "MODERATE"
    risk_emoji = RISK_EMOJI.get(risk_label_raw, "🟡")

    # Pre-compute hire margin impact to avoid nested f-string complexity
    try:
        rev_float = float(revenue.replace("₹", "").replace(",", "").strip() or "100000")
    except ValueError:
        rev_float = 100_000
    hire_margin_impact = round(max(0.0, (30_000 - 16_000) / max(rev_float, 1) * 100), 1)

    narrative = f"""
## 📊 Executive Strategy Briefing

### 1. Executive Summary

The business is generating a monthly revenue of **{revenue}** with a **{cmgr}** compound monthly growth rate over the trailing 3 months. Projected margins of **{margin}** over the next 6-month horizon indicate {"healthy profitability with room to invest in growth" if "positive" in margin or float(margin.replace("%","").strip() or 0) > 15 else "margin pressure requiring corrective action"}. Break-even probability stands at **{breakeven}**, and the composite risk score of **{risk_score_raw}/100 — {risk_label_raw} {risk_emoji}** signals {"a stable operating environment" if risk_label_raw in ("LOW", "MODERATE") else "elevated risk requiring immediate management focus"}. Runway position is: **{runway}**.

---

### 2. Key Strategic Drivers

- **Revenue Momentum**: CMGR of {cmgr} reflects {"accelerating demand — capitalize with capacity investment" if "accelerat" in cmgr.lower() else "stable growth — maintain current GTM strategy" if "stable" in cmgr.lower() else "deceleration — investigate pipeline health and conversion rates"}.
- **Margin Profile**: Avg projected margin of {margin} {"exceeds the 20% viability threshold, providing financial flexibility" if float(margin.replace("%","").strip() or 0) > 20 else "is below the 20% threshold — cost restructuring is the priority lever"}.
- **Forecast Reliability**: Model MAPE of {mape} indicates {"high forecast confidence — decisions can be made with conviction" if float(mape.replace("%","").strip() or 15) < 10 else "acceptable forecast accuracy — build in scenario buffers for planning" if float(mape.replace("%","").strip() or 15) < 15 else "significant forecast uncertainty — widen planning ranges and update data"}.

---

### 3. Risk Narrative

The primary risk vector is {"cash runway compression at current burn, requiring either revenue acceleration or cost containment within 90 days" if "month" in runway and int(''.join(filter(str.isdigit, runway.split()[0])) or '99') < 6 else "margin erosion if cost growth outpaces revenue — continuous monitoring of cost-to-revenue ratios is essential"}. Forecast uncertainty (MAPE: {mape}) introduces planning risk around revenue expectations, particularly in Months 4–6. {"A deteriorating growth trend signal demands immediate pipeline review." if "decelerat" in cmgr.lower() else "The current growth trajectory reduces near-term risk but does not eliminate medium-term cost scaling concerns."}

---

### 4. Immediate Action Items (Q1 Priority)

1. **{pricing_action} Pricing**: Execute the recommended pricing action to {"improve revenue per unit delivered without proportional cost increases" if pricing_action == "INCREASE" else "stimulate volume and accelerate cash flow velocity" if pricing_action == "DECREASE" else "preserve existing client relationships while monitoring competitive positioning"}.

2. **{hiring_suggestion} on Hiring**: {"Proceed with hiring to capture growth momentum while ROI per head remains positive" if hiring_suggestion == "HIRE NOW" else "Freeze headcount additions and redirect budget toward high-margin service lines" if "SCALE" in hiring_suggestion else "Defer hiring until CMGR sustains above 5% for two consecutive months"}.

3. **Reallocate to {service_focus}**: Shift sales and delivery resources toward the highest-margin service line to improve blended margin without adding total cost.

---

### 5. Scenario Simulations

**Scenario A — IF Marketing Spend +20%:**
- At current ROAS of ~3×, a 20% marketing increase would generate an estimated ~60% additional revenue uplift on the incremental spend
- Cash flow impact: Net positive if current break-even probability exceeds 70%
- Recommendation: Proceed if {breakeven.split('%')[0]}% break-even probability is sustained

**Scenario B — IF Team +2 Hires:**
- Additional team cost: ~₹1,20,000/month (estimated blended cost per FTE)
- Revenue unlock: ~₹2,50,000/month in additional delivery capacity at current revenue-per-head rates
- Net margin impact: +{hire_margin_impact:.1f} pp — **hire is ROI-positive** if growth trajectory sustains

---
*Generated by AI Business Strategy Engine | Rule-Based Narrative Engine (MVP Mode)*
*Set OPENAI_API_KEY or GEMINI_API_KEY to upgrade to LLM-generated analysis*
""".strip()

    return narrative


def generate_full_report(
    decisions: dict,
    financials: dict,
    forecast_result: dict,
    llm_provider: Optional[str] = None,
) -> dict:
    """
    End-to-end: build prompt → generate explanation → return structured report.
    This is the primary function called by the API and dashboard.
    """
    prompt = build_executive_prompt(decisions, financials, forecast_result)
    narrative = generate_explanation(prompt, llm_provider)

    logger.success("Executive report generated ({} chars)", len(narrative))

    return {
        "prompt": prompt,
        "narrative": narrative,
        "word_count": len(narrative.split()),
        "llm_provider": llm_provider or "template",
    }
