"""Strict acceptance test for real LangGraph + real iterative LLM replanning.

This test fails if:
- LangGraph is unavailable,
- no real DeepSeek/OpenRouter planner is configured,
- the planner falls back to rules,
- the LLM is not called again after tool results,
- the expected semantic tool path is not completed.
"""
from __future__ import annotations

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
    raise SystemExit(3)

provider = getattr(planner, "provider_name", planner.__class__.__name__)
model = getattr(planner, "model", "unknown")


class DemoMarketProvider:
    def fetch_market_data(self, asset: str, prediction_timestamp=None):
        rng = np.random.default_rng(5017)
        dates = pd.date_range("2025-01-01", periods=365, freq="D")
        prices = 100 * np.exp(np.cumsum(rng.normal(0.0004, 0.018, len(dates))))
        frame = pd.DataFrame(
            {
                "prices": prices,
                "total_volumes": np.exp(rng.normal(18.0, 0.25, len(dates))),
                "market_caps": prices * 19_000_000,
            },
            index=dates,
        )
        frame.attrs["market_source"] = "synthetic_iterative_acceptance"
        return frame


class DemoOnchainProvider:
    def fetch_onchain_data(self, asset: str, prediction_timestamp=None):
        return OnchainBundle(notes=["acceptance test: no on-chain values supplied"])


def make_tools():
    return ToolRegistry(
        market_provider=DemoMarketProvider(),
        onchain_provider=DemoOnchainProvider(),
        blockchain_submitter=DisabledBlockchainSubmitter("acceptance test only"),
    )


def run_case(name: str, request: str, required: set[str], forbidden: set[str]):
    state = run_agent(
        "bitcoin",
        make_tools(),
        user_request=request,
        allow_onchain=True,
        tool_planner=planner,
    )
    selected = state.get("selected_tools") or []
    completed = state.get("completed_steps") or []
    warnings = [str(w) for w in state.get("warnings", [])]
    history = state.get("planner_history") or []

    assert state.get("planner_strategy") == "iterative_replanning", (
        f"{name}: expected iterative_replanning, got {state.get('planner_strategy')}"
    )
    assert state.get("planner_mode") == "llm", (
        f"{name}: expected final planner_mode='llm', got {state.get('planner_mode')}; warnings={warnings}"
    )
    assert not any("LLM iterative planner failed" in w for w in warnings), f"{name}: LLM planner fell back: {warnings}"
    assert required.issubset(completed), f"{name}: missing required completed tools {sorted(required - set(completed))}; got {completed}"
    assert not (forbidden & set(selected)), f"{name}: selected forbidden tools {sorted(forbidden & set(selected))}; got {selected}"
    assert int(state.get("planner_calls", 0)) >= len(completed) + 1, (
        f"{name}: planner was not called again after every tool result: calls={state.get('planner_calls')}, completed={completed}"
    )
    assert len(history) == state.get("planner_calls"), f"{name}: planner_history does not match planner_calls"
    assert history[0].get("after_tool") is None, f"{name}: first planner call should be before any tool"
    if len(history) > 1:
        assert any(item.get("after_tool") for item in history[1:]), f"{name}: later planner calls did not observe prior tools"

    print(f"[PASS] {name}")
    print(f"       selected: {selected}")
    print(f"       completed: {completed}")
    print(f"       planner calls: {state.get('planner_calls')}")
    for item in history:
        print(f"       call #{item['call']}: after={item.get('after_tool') or 'START'} -> {item.get('next_action')}")
    return state


try:
    lg_version = version("langgraph")
except PackageNotFoundError:
    lg_version = "installed"
print(f"LangGraph version: {lg_version}")
print(f"LLM provider: {provider}")
print(f"LLM model: {model}")
print("Execution engine: real StateGraph + observe -> LLM re-plan -> tool loop (fallback forbidden)\n")

run_case(
    "market snapshot loop",
    "What is the current BTC price?",
    {"fetch_market_data", "summarize_market"},
    {"fetch_onchain_data", "run_quant", "interpret", "create_audit", "submit_audit"},
)
run_case(
    "enhanced research loop",
    "Analyze BTC with on-chain data and forecast returns.",
    {"fetch_market_data", "fetch_onchain_data", "validate_data", "run_quant", "interpret", "create_audit"},
    {"submit_audit"},
)

print("\n[PASS] ITERATIVE_REPLANNING_LOOP_ACCEPTED")
print(f"The real {provider} planner was called again after tool results and selected the next action from updated state.")
