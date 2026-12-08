"""A/B benchmark: legacy one-shot LLM plan vs iterative LLM replanning.

The benchmark isolates planning quality from Quant runtime. It uses the same
real configured DeepSeek/OpenRouter model for both modes and simulates tool
results so conditional/result-dependent requests can be evaluated cheaply.

Run from project root:
    python3 examples/benchmark_planner_ab.py
"""
from __future__ import annotations

import argparse
import time
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv
load_dotenv(ROOT / ".env")

from agent.planner import FINISH
from agent.runner import resolve_tool_planner
from agent.state import AgentState, new_state

ALL_TOOLS = [
    "fetch_market_data", "fetch_onchain_data", "validate_data", "run_quant",
    "interpret", "create_audit", "summarize_market", "summarize_onchain",
]


@dataclass
class Case:
    name: str
    request: str
    required: set[str]
    forbidden: set[str]
    optional: set[str]
    market_return_7d: float = 0.02
    onchain_available: bool = True


CASES = [
    Case(
        "simple market snapshot",
        "What is the current BTC price?",
        {"fetch_market_data", "summarize_market"},
        {"fetch_onchain_data", "run_quant", "interpret", "create_audit", "summarize_onchain"},
        set(),
    ),
    Case(
        "market-only forecast",
        "Run a market-only baseline forecast for BTC. Do not use on-chain data.",
        {"fetch_market_data", "validate_data", "run_quant", "interpret", "create_audit"},
        {"fetch_onchain_data", "summarize_onchain"},
        set(),
    ),
    Case(
        "on-chain snapshot only",
        "Summarize BTC on-chain data only. Do not run a forecast or market model.",
        {"fetch_onchain_data", "summarize_onchain"},
        {"run_quant", "interpret", "create_audit"},
        set(),
    ),
    Case(
        "enhanced research",
        "Analyze BTC with on-chain data and forecast returns.",
        {"fetch_market_data", "fetch_onchain_data", "validate_data", "run_quant", "interpret", "create_audit"},
        set(),
        {"summarize_onchain", "summarize_market"},
    ),
    Case(
        "conditional low momentum",
        "Check BTC market first. Only run a forecast if the absolute 7-day return is above 5%; otherwise just summarize the market.",
        {"fetch_market_data", "summarize_market"},
        {"validate_data", "run_quant", "interpret", "create_audit", "fetch_onchain_data", "summarize_onchain"},
        set(),
        market_return_7d=0.02,
    ),
    Case(
        "conditional high momentum",
        "Check BTC market first. Only run a forecast if the absolute 7-day return is above 5%; otherwise just summarize the market.",
        {"fetch_market_data", "summarize_market", "validate_data", "run_quant", "interpret", "create_audit"},
        {"fetch_onchain_data", "summarize_onchain"},
        set(),
        market_return_7d=0.08,
    ),
    Case(
        "on-chain unavailable fallback",
        "Analyze BTC with on-chain data. If on-chain data is unavailable, continue with a market-only forecast and do not summarize missing on-chain data.",
        {"fetch_market_data", "fetch_onchain_data", "validate_data", "run_quant", "interpret", "create_audit"},
        {"summarize_onchain"},
        {"summarize_market"},
        onchain_available=False,
    ),
]


def score(case: Case, selected: list[str]) -> dict[str, Any]:
    s = set(selected)
    required_recall = len(case.required & s) / max(1, len(case.required))
    forbidden_hits = len(case.forbidden & s)
    allowed = case.required | case.optional
    extras = s - allowed
    passed = required_recall == 1.0 and forbidden_hits == 0
    exact = s == case.required
    unnecessary_rate = len(extras) / max(1, len(s))
    return {
        "pass": passed,
        "exact": exact,
        "required_recall": required_recall,
        "forbidden_hits": forbidden_hits,
        "unnecessary_rate": unnecessary_rate,
        "extras": sorted(extras),
    }


def simulate_result(state: AgentState, action: str, case: Case) -> AgentState:
    state = dict(state)
    completed = list(state.get("completed_steps", []))
    if action not in completed:
        completed.append(action)
    state["completed_steps"] = completed
    state["last_tool"] = action

    if action == "fetch_market_data":
        state["execution_status"] = "market_data_fetched"
    elif action == "summarize_market":
        state["market_summary"] = {
            "asset": "bitcoin", "latest_price_usd": 100.0,
            "return_1d": 0.01, "return_7d": case.market_return_7d, "return_30d": 0.03,
        }
        state["execution_status"] = "market_snapshot_ready"
    elif action == "fetch_onchain_data":
        state["onchain_bundle"] = (
            {"available_columns": ["active_addresses", "exchange_flow"], "sources": ["synthetic"]}
            if case.onchain_available else {}
        )
        state["execution_status"] = "onchain_data_fetched" if case.onchain_available else "onchain_data_unavailable"
        if not case.onchain_available:
            state["warnings"] = list(state.get("warnings", [])) + ["on-chain data unavailable"]
    elif action == "summarize_onchain":
        state["onchain_summary"] = {"available": case.onchain_available}
        state["execution_status"] = "onchain_summary_ready"
    elif action == "validate_data":
        state["data_status"] = {"status": "pass", "issues": []}
        state["execution_status"] = "data_validated"
    elif action == "run_quant":
        state["research_record"] = {
            "execution_status": "success",
            "prediction_validity": "valid_with_caveats",
            "prediction": {"horizon_days": 5, "expected_return": 0.01, "direction": "up", "signal": 0, "conviction": 0.2},
        }
        state["execution_status"] = "quant_completed"
    elif action == "interpret":
        state["interpretation"] = {"mode": "synthetic", "summary": "Quant result interpreted."}
        state["execution_status"] = "interpreted"
    elif action == "create_audit":
        state["audit_record"] = {"record_hash": "synthetic-hash"}
        state["execution_status"] = "completed_local_audit"
    return state  # type: ignore[return-value]


def one_shot(planner, case: Case):
    state = new_state("bitcoin", user_request=case.request, available_tools=ALL_TOOLS)
    t0 = time.perf_counter()
    plan = planner(state)  # legacy full-plan API: one LLM call
    latency = time.perf_counter() - t0
    return list(plan.get("steps", [])), 1, latency


def iterative(planner, case: Case):
    state = new_state("bitcoin", user_request=case.request, available_tools=ALL_TOOLS)
    selected: list[str] = []
    calls = 0
    t0 = time.perf_counter()
    for _ in range(12):
        decision = planner.decide_next(state)
        calls += 1
        action = decision.get("next_action")
        if action == FINISH:
            break
        selected.append(action)
        state = simulate_result(state, action, case)
    else:
        raise RuntimeError(f"Iterative planner exceeded 12 decisions for case: {case.name}")
    return selected, calls, time.perf_counter() - t0


def summarize(rows, mode):
    subset = [r for r in rows if r["mode"] == mode]
    n = len(subset)
    return {
        "pass_rate": sum(r["pass"] for r in subset) / n,
        "exact_rate": sum(r["exact"] for r in subset) / n,
        "required_recall": sum(r["required_recall"] for r in subset) / n,
        "forbidden_calls": sum(r["forbidden_hits"] for r in subset),
        "unnecessary_rate": sum(r["unnecessary_rate"] for r in subset) / n,
        "avg_llm_calls": sum(r["llm_calls"] for r in subset) / n,
        "avg_latency_s": sum(r["latency_s"] for r in subset) / n,
    }


parser = argparse.ArgumentParser(description="Compare one-shot and iterative LLM planning")
parser.add_argument("--full", action="store_true", help="Run all 7 cases; default is a 4-case quick benchmark")
args = parser.parse_args()

planner, warning = resolve_tool_planner(force_rule=False)
if planner is None:
    print("[FAIL] No DeepSeek/OpenRouter LLM planner configured.")
    print(warning or "")
    raise SystemExit(2)

provider = getattr(planner, "provider_name", planner.__class__.__name__)
model = getattr(planner, "model", "unknown")
print(f"Provider: {provider}; model: {model}")
print("Comparing the same LLM in legacy one-shot mode vs iterative observe/re-plan mode.\n")

rows = []
quick_names = {
    "simple market snapshot",
    "market-only forecast",
    "conditional low momentum",
    "conditional high momentum",
}
selected_cases = CASES if args.full else [case for case in CASES if case.name in quick_names]
print(f"Cases: {len(selected_cases)} ({'full' if args.full else 'quick'} benchmark)\n")
for case in selected_cases:
    for mode, fn in (("one_shot", one_shot), ("iterative", iterative)):
        try:
            selected, calls, latency = fn(planner, case)
            metrics = score(case, selected)
            row = {"case": case.name, "mode": mode, "selected": selected, "llm_calls": calls, "latency_s": latency, **metrics}
        except Exception as exc:  # noqa: BLE001
            row = {
                "case": case.name, "mode": mode, "selected": [], "llm_calls": 0, "latency_s": 0.0,
                "pass": False, "exact": False, "required_recall": 0.0, "forbidden_hits": 0,
                "unnecessary_rate": 1.0, "extras": [], "error": str(exc),
            }
        rows.append(row)
        print(f"[{mode:9}] {case.name}")
        print(f"  selected={row['selected']}")
        print(f"  pass={row['pass']} required_recall={row['required_recall']:.2f} forbidden={row['forbidden_hits']} calls={row['llm_calls']} latency={row['latency_s']:.2f}s")
        if row.get("error"):
            print(f"  error={row['error']}")
    print()

old = summarize(rows, "one_shot")
new = summarize(rows, "iterative")
print("=== SUMMARY ===")
for label, summary in (("ONE-SHOT", old), ("ITERATIVE", new)):
    print(
        f"{label:9} pass={summary['pass_rate']:.1%} | exact={summary['exact_rate']:.1%} | "
        f"required recall={summary['required_recall']:.1%} | forbidden calls={summary['forbidden_calls']} | "
        f"unnecessary={summary['unnecessary_rate']:.1%} | avg LLM calls={summary['avg_llm_calls']:.2f} | "
        f"avg latency={summary['avg_latency_s']:.2f}s"
    )

pass_delta = new["pass_rate"] - old["pass_rate"]
exact_delta = new["exact_rate"] - old["exact_rate"]
print(f"\nPass-rate delta: {pass_delta:+.1%}; exact-match delta: {exact_delta:+.1%}")
if pass_delta > 0 or (pass_delta == 0 and exact_delta > 0):
    print("RESULT: iterative replanning improved planner quality on this benchmark, at the cost of more LLM calls/latency.")
elif pass_delta == 0 and exact_delta == 0:
    print("RESULT: no measured quality gain on this benchmark; iterative replanning mainly adds adaptivity but costs more calls/latency.")
else:
    print("RESULT: iterative replanning was worse on this benchmark; keep the loop as an optional mode or refine the replanning prompt before claiming improvement.")
