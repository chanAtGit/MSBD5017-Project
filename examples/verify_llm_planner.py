"""Strict acceptance test for real LangGraph + real LLM tool planning.

Supports either:
- DeepSeek official API: DEEPSEEK_API_KEY (+ optional DEEPSEEK_MODEL, default deepseek-flash)
- OpenRouter: OPENROUTER_API_KEY + OPENROUTER_MODEL

Optional LLM_PROVIDER=deepseek|openrouter can force one provider.
The test fails if the graph falls back to rule-based planning.
"""
from __future__ import annotations

import os
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv
load_dotenv(ROOT / ".env")

try:
    import langgraph  # noqa: F401
except ImportError:
    print("[FAIL] LangGraph is not installed in this Python environment.")
    print("Run: python3 -m pip install 'langgraph==0.2.76'")
    raise SystemExit(2)

import numpy as np
import pandas as pd

from agent.runner import resolve_tool_planner, run_agent
from agent.tools import DisabledBlockchainSubmitter, ToolRegistry
from crypto_quant.onchain import OnchainBundle

planner, planner_warning = resolve_tool_planner(force_rule=False)
if planner is None:
    print("[FAIL] No real LLM planner is configured.")
    print(planner_warning or "")
    print("Use either:")
    print("  DEEPSEEK_API_KEY=...  (optional DEEPSEEK_MODEL=deepseek-flash)")
    print("or:")
    print("  OPENROUTER_API_KEY=... and OPENROUTER_MODEL=...")
    raise SystemExit(3)

provider = getattr(planner, "provider_name", planner.__class__.__name__)
model = getattr(planner, "model", "unknown")


class DemoMarketProvider:
    def fetch_market_data(self, asset: str, prediction_timestamp=None):
        rng = np.random.default_rng(5017)
        dates = pd.date_range("2025-01-01", periods=365, freq="D")
        returns = rng.normal(0.0004, 0.018, len(dates))
        prices = 100 * np.exp(np.cumsum(returns))
        volumes = np.exp(rng.normal(18.0, 0.25, len(dates)))
        caps = prices * 19_000_000
        frame = pd.DataFrame(
            {"prices": prices, "total_volumes": volumes, "market_caps": caps},
            index=dates,
        )
        frame.attrs["market_source"] = "synthetic_llm_planner_acceptance"
        return frame


class DemoOnchainProvider:
    def __init__(self):
        self.calls = 0

    def fetch_onchain_data(self, asset: str, prediction_timestamp=None):
        self.calls += 1
        return OnchainBundle(notes=["acceptance test: no on-chain values supplied"])


def make_tools(onchain):
    return ToolRegistry(
        market_provider=DemoMarketProvider(),
        onchain_provider=onchain,
        blockchain_submitter=DisabledBlockchainSubmitter("acceptance test only"),
    )


def run_case(name: str, request: str, required: set[str], forbidden: set[str]):
    onchain = DemoOnchainProvider()
    state = run_agent(
        "bitcoin",
        make_tools(onchain),
        user_request=request,
        allow_onchain=True,
        tool_planner=planner,
    )
    selected = state.get("selected_tools") or []
    warnings = [str(w) for w in state.get("warnings", [])]
    assert state.get("planner_mode") == "llm", (
        f"{name}: expected planner_mode='llm', got {state.get('planner_mode')}; warnings={warnings}"
    )
    assert not any("LLM tool planner failed" in w for w in warnings), f"{name}: LLM planner fell back: {warnings}"
    assert required.issubset(selected), f"{name}: missing required tools {sorted(required - set(selected))}; got {selected}"
    assert not (forbidden & set(selected)), f"{name}: selected forbidden tools {sorted(forbidden & set(selected))}; got {selected}"
    print(f"[PASS] {name}")
    print(f"       request: {request}")
    print(f"       selected: {selected}")
    print(f"       goal: {state.get('goal_type')}; planner: {state.get('planner_mode')}; provider: {provider}")
    return selected


try:
    lg_version = version("langgraph")
except PackageNotFoundError:
    lg_version = "installed"
print(f"LangGraph version: {lg_version}")
print(f"LLM provider: {provider}")
print(f"LLM model: {model}")
print("Execution engine: real LangGraph StateGraph + real LLM planner (fallback forbidden)\n")

plans = []
plans.append(run_case(
    "market snapshot",
    "What is the current BTC price?",
    {"fetch_market_data", "summarize_market"},
    {"fetch_onchain_data", "run_quant", "interpret", "create_audit", "submit_audit"},
))
plans.append(run_case(
    "market-only quant research",
    "Run a market-only baseline forecast for BTC.",
    {"fetch_market_data", "validate_data", "run_quant", "interpret", "create_audit"},
    {"fetch_onchain_data", "submit_audit"},
))
plans.append(run_case(
    "on-chain snapshot",
    "Summarize on-chain data for BTC. Do not run a forecast.",
    {"fetch_onchain_data", "summarize_onchain"},
    {"run_quant", "interpret", "create_audit", "submit_audit"},
))
plans.append(run_case(
    "enhanced research",
    "Analyze BTC with on-chain data and forecast returns.",
    {"fetch_market_data", "fetch_onchain_data", "validate_data", "run_quant", "interpret", "create_audit"},
    {"submit_audit"},
))

assert len({tuple(p) for p in plans}) >= 3, "LLM planner did not produce meaningfully different tool paths."
print("\n[PASS] LANGGRAPH_LLM_PLANNER_ACCEPTED")
print(f"Different requests were routed through different tool paths by the real {provider} LLM planner.")
