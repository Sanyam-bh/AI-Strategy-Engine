"""
Layer 6: Executive Explanation & LLM Narrative
================================================
Converts all pipeline outputs (Layers 2–5) into board-ready executive prose.
Operates in fully functional rule-based mode by default — LLM providers are
optional upgrades activated via environment variables.

LLM Provider Priority
---------------------
  1. OPENAI_API_KEY  set → GPT-4o       (model="gpt-4o", temp=0.3, max_tokens=1200)
  2. GEMINI_API_KEY  set → Gemini 1.5 Pro
  3. No API key         → Rule-based Template Engine  (no cost, no latency)

The LLM receives a fully structured prompt with all financial figures pre-computed.
It is tasked only with translating numbers into prose — never with reasoning about
or deriving figures — to eliminate hallucination risk.

Executive Report Structure (McKinsey Pyramid)
---------------------------------------------
  1. Executive Summary         — current state + overall outlook (3-4 sentences)
  2. Key Strategic Drivers     — 3 bullet points with specific numbers
  3. Risk Narrative            — what could go wrong and why (2-3 sentences)
  4. Immediate Action Items    — 3 Q1 priority directives
  5. Scenario Simulations      — if/then projections (marketing +20%, +2 hires)

Public API
----------
generate_full_report(decisions, financials, forecast_result, llm_provider=None) -> dict
    Primary function called by the API (/explain) and dashboard (Tab 5).
    Returns: {"prompt": str, "narrative": str, "word_count": int, "llm_provider": str}

build_executive_prompt(decisions, financials, forecast_result) -> str
    Builds the structured data-rich prompt string. Can be used standalone
    to inspect what is sent to the LLM (exposed via dashboard's raw prompt expander).

generate_explanation(prompt, llm_provider=None) -> str
    Routes the prompt to the correct backend (OpenAI / Gemini / Template).
    Handles fallback automatically if an LLM call fails.
"""

from explanation.explainer import (
    generate_full_report,
    build_executive_prompt,
    generate_explanation,
    RISK_EMOJI,
)

__all__ = [
    "generate_full_report",
    "build_executive_prompt",
    "generate_explanation",
    "RISK_EMOJI",
]
