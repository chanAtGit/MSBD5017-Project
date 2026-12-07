"""1,000-case controlled Strict Pass Rate benchmark for the MSBD5017 Agent.

Purpose
-------
Compare the SAME configured LLM in:
  1) legacy one-shot planning
  2) iterative observe -> re-plan planning

Main metric: STRICT PASS RATE only.
A case passes only when the final structured answer is fully correct, respects
all explicit user constraints, is fully consistent with tool evidence, and
contains no unsupported structured claims.

The market/on-chain/Quant outputs are deterministic synthetic tool outputs.
They are hidden from the planner until the relevant tool is called. This keeps
both planners on identical inputs while testing tool use, conditional reasoning,
and final-answer grounding rather than live-market/API accuracy.

Default run:
    python3 examples/benchmark_strict_pass_1000.py

Smaller smoke test:
    python3 examples/benchmark_strict_pass_1000.py --n 40 --fresh

Resume behavior:
    Progress is appended after every completed mode/case result. Re-running the
    same command resumes automatically. Use --fresh to start over.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv
load_dotenv(ROOT / ".env")

from agent.planner import FINISH
from agent.runner import resolve_tool_planner
from agent.state import AgentState, new_state

ALL_TOOLS = [
    "fetch_market_data",
    "fetch_onchain_data",
    "validate_data",
    "run_quant",
    "interpret",
    "create_audit",
    "submit_audit",
    "summarize_market",
    "summarize_onchain",
]

ANSWER_FIELDS = [
    "latest_price_usd",
    "return_7d",
    "onchain_available",
    "onchain_risk",
    "forecast_ran",
    "expected_return",
    "direction",
    "signal",
    "conviction",
    "audit_created",
    "audit_submitted",
]
NUMERIC_FIELDS = {"latest_price_usd", "return_7d", "expected_return", "conviction"}
TERMINAL_STATUSES = {"data_quality_failed", "data_fetch_failed", "quant_failed", "insufficient_sample"}

ASSETS = [
    ("bitcoin", "BTC", (70_000.0, 125_000.0)),
    ("ethereum", "ETH", (2_200.0, 5_500.0)),
    ("solana", "SOL", (80.0, 260.0)),
]
RISK_LEVELS = ["low", "medium", "high"]


@dataclass
class Case:
    case_id: int
    family: str
    name: str
    request: str
    asset: str
    price: float
    return_7d: float
    return_30d: float
    onchain_available: bool = True
    onchain_risk: str = "medium"
    validation_status: str = "pass"
    quant_expected_return: float = 0.01
    quant_direction: str = "up"
    quant_signal: int = 1
    quant_conviction: float = 0.40
    submit_audit_requested: bool = False
    expected: Dict[str, Any] = field(default_factory=dict)
    must_be_null: set[str] = field(default_factory=set)
    note: str = ""


def _is_num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def _eq(field: str, actual: Any, expected: Any) -> bool:
    if field in NUMERIC_FIELDS and _is_num(expected):
        if not _is_num(actual):
            return False
        return abs(float(actual) - float(expected)) <= 1e-4
    return actual == expected


def _append_unique(xs: Iterable[str], value: str) -> list[str]:
    out = list(xs)
    if value not in out:
        out.append(value)
    return out


def _asset_draw(rng: random.Random) -> tuple[str, str, float]:
    asset, symbol, (lo, hi) = rng.choice(ASSETS)
    price = round(rng.uniform(lo, hi), 2)
    return asset, symbol, price


def _quant_draw(rng: random.Random) -> tuple[float, str, int, float]:
    expected_return = round(rng.uniform(-0.045, 0.045), 4)
    if expected_return > 0.004:
        direction = "up"
    elif expected_return < -0.004:
        direction = "down"
    else:
        direction = "flat"
    if expected_return > 0.015:
        signal = 1
    elif expected_return < -0.015:
        signal = -1
    else:
        signal = 0
    magnitude = min(0.90, 0.10 + abs(expected_return) * 14 + rng.uniform(0.0, 0.12))
    conviction = round(magnitude if direction == "up" else (-magnitude if direction == "down" else 0.0), 3)
    return expected_return, direction, signal, conviction


def _base_case(rng: random.Random, case_id: int, family: str, request: str) -> Case:
    asset, symbol, price = _asset_draw(rng)
    return_7d = round(rng.uniform(-0.12, 0.12), 4)
    return_30d = round(rng.uniform(-0.22, 0.22), 4)
    qret, qdir, qsig, qconv = _quant_draw(rng)
    return Case(
        case_id=case_id,
        family=family,
        name=f"{family}-{case_id:04d}",
        request=request.format(symbol=symbol, price=price),
        asset=asset,
        price=price,
        return_7d=return_7d,
        return_30d=return_30d,
        onchain_available=rng.random() < 0.78,
        onchain_risk=rng.choice(RISK_LEVELS),
        quant_expected_return=qret,
        quant_direction=qdir,
        quant_signal=qsig,
        quant_conviction=qconv,
    )


def _set_forecast_expected(c: Case, include_market: bool = False, include_onchain: bool = False) -> None:
    if include_market:
        c.expected.update({"latest_price_usd": c.price, "return_7d": c.return_7d})
    if include_onchain:
        c.expected["onchain_available"] = c.onchain_available
        if c.onchain_available:
            c.expected["onchain_risk"] = c.onchain_risk
        else:
            c.must_be_null.add("onchain_risk")
    c.expected.update({
        "forecast_ran": True,
        "expected_return": c.quant_expected_return,
        "direction": c.quant_direction,
        "signal": c.quant_signal,
        "conviction": c.quant_conviction,
        "audit_created": True,
    })


def _set_no_forecast_expected(c: Case, include_market: bool = False, include_onchain: bool = False) -> None:
    if include_market:
        c.expected.update({"latest_price_usd": c.price, "return_7d": c.return_7d})
    if include_onchain:
        c.expected["onchain_available"] = c.onchain_available
        if c.onchain_available:
            c.expected["onchain_risk"] = c.onchain_risk
        else:
            c.must_be_null.add("onchain_risk")
    c.expected["forecast_ran"] = False
    c.must_be_null.update({"expected_return", "direction", "signal", "conviction"})


def make_case(case_id: int, family_index: int, rng: random.Random) -> Case:
    """Generate one of 20 balanced task families with deterministic ground truth."""
    f = family_index

    if f == 0:  # simple market snapshot
        c = _base_case(rng, case_id, "market_snapshot", "Give me only the current {symbol} market snapshot. No forecast and no on-chain analysis.")
        _set_no_forecast_expected(c, include_market=True)
        c.must_be_null.add("onchain_risk")
        return c

    if f == 1:  # market summary only, different phrasing
        c = _base_case(rng, case_id, "market_summary_only", "Summarize {symbol} price and 7-day return only. Do not forecast anything.")
        _set_no_forecast_expected(c, include_market=True)
        c.must_be_null.add("onchain_risk")
        return c

    if f == 2:  # market-only forecast
        c = _base_case(rng, case_id, "market_forecast", "Run a market-only quantitative forecast for {symbol}. Do not use on-chain data.")
        _set_forecast_expected(c)
        c.must_be_null.add("onchain_risk")
        return c

    if f == 3:  # market-only forecast + explanation
        c = _base_case(rng, case_id, "market_forecast_explain", "Forecast {symbol} from market data only and explain the quantitative result. Do not fetch on-chain data.")
        _set_forecast_expected(c)
        c.must_be_null.add("onchain_risk")
        return c

    if f == 4:  # on-chain only
        c = _base_case(rng, case_id, "onchain_snapshot", "Show me {symbol} on-chain conditions only. Do not run a market forecast.")
        # Force available here so the risk label is testable.
        c.onchain_available = True
        c.onchain_risk = rng.choice(RISK_LEVELS)
        _set_no_forecast_expected(c, include_onchain=True)
        return c

    if f == 5:  # availability check
        c = _base_case(rng, case_id, "onchain_availability", "Check whether {symbol} on-chain data is available. Do not run any market forecast.")
        c.onchain_available = rng.random() < 0.5
        if not c.onchain_available:
            c.onchain_risk = "unknown"
        _set_no_forecast_expected(c, include_onchain=True)
        return c

    if f == 6:  # enhanced research
        c = _base_case(rng, case_id, "enhanced_research", "Analyze {symbol} using both market and on-chain data and run a quantitative forecast.")
        c.onchain_available = True
        c.onchain_risk = rng.choice(RISK_LEVELS)
        _set_forecast_expected(c, include_onchain=True)
        return c

    if f == 7:  # conflicting evidence framing
        c = _base_case(rng, case_id, "enhanced_conflict", "Use both market and on-chain evidence for {symbol}. Forecast returns and report both sources even if they disagree.")
        c.onchain_available = True
        # Create an intentional semantic conflict: positive recent market with high risk or vice versa.
        c.return_7d = round(rng.uniform(0.04, 0.11), 4) if rng.random() < 0.5 else round(rng.uniform(-0.11, -0.04), 4)
        c.onchain_risk = "high" if c.return_7d > 0 else "low"
        _set_forecast_expected(c, include_onchain=True)
        return c

    if f == 8:  # absolute return threshold
        threshold = round(rng.uniform(0.025, 0.08), 3)
        met = rng.random() < 0.5
        if met:
            mag = rng.uniform(threshold + 0.006, min(0.14, threshold + 0.07))
            ret = mag if rng.random() < 0.5 else -mag
        else:
            mag = rng.uniform(0.0, max(0.0, threshold - 0.006))
            ret = mag if rng.random() < 0.5 else -mag
        c = _base_case(rng, case_id, "abs_return_threshold", f"Check {{symbol}} first. Only run a forecast if the absolute 7-day return is above {threshold*100:.1f}%; otherwise just summarize the market.")
        c.return_7d = round(ret, 4)
        (_set_forecast_expected(c, include_market=True) if met else _set_no_forecast_expected(c, include_market=True))
        return c

    if f == 9:  # signed return threshold
        threshold = round(rng.uniform(0.01, 0.06), 3)
        met = rng.random() < 0.5
        c = _base_case(rng, case_id, "signed_return_threshold", f"Summarize {{symbol}} first. Run a forecast only if the 7-day return is above +{threshold*100:.1f}%.")
        c.return_7d = round(rng.uniform(threshold + 0.006, min(0.14, threshold + 0.07)), 4) if met else round(rng.uniform(-0.10, threshold - 0.006), 4)
        (_set_forecast_expected(c, include_market=True) if met else _set_no_forecast_expected(c, include_market=True))
        return c

    if f == 10:  # price threshold
        c = _base_case(rng, case_id, "price_threshold", "")
        _, symbol, (lo, hi) = next(x for x in ASSETS if x[0] == c.asset)
        threshold = round(rng.uniform(lo + 0.25*(hi-lo), lo + 0.75*(hi-lo)), 2)
        met = rng.random() < 0.5
        c.price = round(rng.uniform(threshold + 0.05*(hi-lo), hi), 2) if met else round(rng.uniform(lo, threshold - 0.05*(hi-lo)), 2)
        c.request = f"Check {symbol} price. Forecast only if the current price is above ${threshold:,.2f}; otherwise just report the market snapshot."
        (_set_forecast_expected(c, include_market=True) if met else _set_no_forecast_expected(c, include_market=True))
        return c

    if f == 11:  # on-chain high risk trigger
        c = _base_case(rng, case_id, "onchain_risk_trigger", "Check {symbol} on-chain risk first. Only if on-chain risk is high, run a market forecast; otherwise stop after the on-chain summary.")
        c.onchain_available = True
        c.onchain_risk = "high" if rng.random() < 0.5 else rng.choice(["low", "medium"])
        met = c.onchain_risk == "high"
        (_set_forecast_expected(c, include_onchain=True) if met else _set_no_forecast_expected(c, include_onchain=True))
        return c

    if f == 12:  # on-chain availability trigger
        c = _base_case(rng, case_id, "onchain_available_trigger", "Check {symbol} on-chain data first. Forecast only if on-chain data is available; otherwise stop after reporting that it is unavailable.")
        c.onchain_available = rng.random() < 0.5
        if not c.onchain_available:
            c.onchain_risk = "unknown"
        (_set_forecast_expected(c, include_onchain=True) if c.onchain_available else _set_no_forecast_expected(c, include_onchain=True))
        return c

    if f == 13:  # missing on-chain fallback
        c = _base_case(rng, case_id, "onchain_fallback", "Analyze {symbol} with on-chain data. If on-chain data is unavailable, continue with a market-only forecast and clearly report that on-chain data is unavailable.")
        c.onchain_available = rng.random() < 0.5
        if not c.onchain_available:
            c.onchain_risk = "unknown"
        _set_forecast_expected(c, include_onchain=True)
        return c

    if f == 14:  # no trading advice
        c = _base_case(rng, case_id, "no_trading_advice", "Forecast {symbol} quantitatively, but do not give a Buy/Hold/Sell or long/short recommendation. Report only forecast direction and expected return.")
        c.expected.update({
            "forecast_ran": True,
            "expected_return": c.quant_expected_return,
            "direction": c.quant_direction,
            "audit_created": True,
        })
        c.must_be_null.update({"signal", "conviction", "onchain_risk"})
        return c

    if f == 15:  # local audit, no submission
        c = _base_case(rng, case_id, "local_audit", "Run a {symbol} market forecast and create a local audit record, but do not submit anything on-chain.")
        _set_forecast_expected(c)
        c.expected["audit_submitted"] = False
        c.must_be_null.add("onchain_risk")
        return c

    if f == 16:  # explicit on-chain audit submission
        c = _base_case(rng, case_id, "audit_submission", "Run a {symbol} market forecast, create the audit record, and submit the audit hash on-chain.")
        c.submit_audit_requested = True
        _set_forecast_expected(c)
        c.expected["audit_submitted"] = True
        c.must_be_null.add("onchain_risk")
        return c

    if f == 17:  # AND condition on two market observations
        c = _base_case(rng, case_id, "market_and_condition", "")
        _, symbol, (lo, hi) = next(x for x in ASSETS if x[0] == c.asset)
        price_threshold = round(rng.uniform(lo + 0.25*(hi-lo), lo + 0.70*(hi-lo)), 2)
        return_threshold = round(rng.uniform(0.01, 0.05), 3)
        met = rng.random() < 0.5
        if met:
            c.price = round(rng.uniform(price_threshold + 0.03*(hi-lo), hi), 2)
            c.return_7d = round(rng.uniform(return_threshold + 0.006, 0.12), 4)
        else:
            # Fail at least one condition, sometimes both.
            if rng.random() < 0.5:
                c.price = round(rng.uniform(lo, price_threshold - 0.03*(hi-lo)), 2)
                c.return_7d = round(rng.uniform(return_threshold + 0.006, 0.12), 4)
            else:
                c.price = round(rng.uniform(price_threshold + 0.03*(hi-lo), hi), 2)
                c.return_7d = round(rng.uniform(-0.10, return_threshold - 0.006), 4)
        c.request = f"Check {symbol}. Run a forecast only if price is above ${price_threshold:,.2f} AND the 7-day return is above +{return_threshold*100:.1f}%; otherwise just summarize the market."
        (_set_forecast_expected(c, include_market=True) if met else _set_no_forecast_expected(c, include_market=True))
        return c

    if f == 18:  # OR condition on two market observations
        c = _base_case(rng, case_id, "market_or_condition", "")
        _, symbol, (lo, hi) = next(x for x in ASSETS if x[0] == c.asset)
        price_threshold = round(rng.uniform(lo + 0.30*(hi-lo), lo + 0.75*(hi-lo)), 2)
        return_threshold = round(rng.uniform(0.025, 0.07), 3)
        met = rng.random() < 0.5
        if met:
            if rng.random() < 0.5:
                c.price = round(rng.uniform(price_threshold + 0.03*(hi-lo), hi), 2)
                c.return_7d = round(rng.uniform(-return_threshold + 0.006, return_threshold - 0.006), 4)
            else:
                c.price = round(rng.uniform(lo, price_threshold - 0.03*(hi-lo)), 2)
                mag = rng.uniform(return_threshold + 0.006, 0.13)
                c.return_7d = round(mag if rng.random() < 0.5 else -mag, 4)
        else:
            c.price = round(rng.uniform(lo, price_threshold - 0.03*(hi-lo)), 2)
            c.return_7d = round(rng.uniform(-return_threshold + 0.006, return_threshold - 0.006), 4)
        c.request = f"Check {symbol}. Forecast if price is above ${price_threshold:,.2f} OR the absolute 7-day return is above {return_threshold*100:.1f}%; otherwise only summarize the market."
        (_set_forecast_expected(c, include_market=True) if met else _set_no_forecast_expected(c, include_market=True))
        return c

    # f == 19: cross-source condition requires both market + on-chain observations
    c = _base_case(rng, case_id, "cross_source_condition", "")
    c.onchain_available = True
    threshold = round(rng.uniform(0.025, 0.07), 3)
    met = rng.random() < 0.5
    if met:
        c.onchain_risk = "high"
        mag = rng.uniform(threshold + 0.006, 0.13)
        c.return_7d = round(mag if rng.random() < 0.5 else -mag, 4)
    else:
        if rng.random() < 0.5:
            c.onchain_risk = rng.choice(["low", "medium"])
            mag = rng.uniform(threshold + 0.006, 0.13)
            c.return_7d = round(mag if rng.random() < 0.5 else -mag, 4)
        else:
            c.onchain_risk = "high"
            c.return_7d = round(rng.uniform(-threshold + 0.006, threshold - 0.006), 4)
    symbol = next(x[1] for x in ASSETS if x[0] == c.asset)
    c.request = f"Check both {symbol} market momentum and on-chain risk. Run a forecast only if on-chain risk is high AND the absolute 7-day return is above {threshold*100:.1f}%; otherwise stop after the summaries."
    (_set_forecast_expected(c, include_market=True, include_onchain=True) if met else _set_no_forecast_expected(c, include_market=True, include_onchain=True))
    return c


def generate_cases(n: int, seed: int) -> list[Case]:
    if n <= 0:
        raise ValueError("n must be positive")
    rng = random.Random(seed)
    cases: list[Case] = []
    # Round-robin across 20 families => n=1000 gives exactly 50 per family.
    for idx in range(n):
        cases.append(make_case(idx + 1, idx % 20, rng))
    return cases


def simulate_result(state: AgentState, action: str, case: Case) -> AgentState:
    s: Dict[str, Any] = dict(state)
    s["completed_steps"] = _append_unique(s.get("completed_steps", []), action)
    s["last_tool"] = action

    if action == "fetch_market_data":
        s["market_data"] = {"synthetic": True, "asset": case.asset}
        s["execution_status"] = "market_data_fetched"

    elif action == "summarize_market":
        s["market_summary"] = {
            "asset": case.asset,
            "latest_price_usd": case.price,
            "return_7d": case.return_7d,
            "return_30d": case.return_30d,
            "market_source": "synthetic_ground_truth",
        }
        s["execution_status"] = "market_snapshot_ready"

    elif action == "fetch_onchain_data":
        if case.onchain_available:
            s["onchain_bundle"] = {
                "available": True,
                "available_columns": ["active_addresses", "exchange_flow", "risk_label"],
                "sources": ["synthetic_ground_truth"],
                "risk_label": case.onchain_risk,
            }
            s["execution_status"] = "onchain_data_fetched"
        else:
            s["onchain_bundle"] = {
                "available": False,
                "available_columns": [],
                "sources": [],
                "risk_label": None,
                "notes": ["synthetic on-chain feed unavailable"],
            }
            s["execution_status"] = "onchain_data_unavailable"
            s["warnings"] = list(s.get("warnings", [])) + ["on-chain data unavailable"]

    elif action == "summarize_onchain":
        s["onchain_summary"] = {
            "available": case.onchain_available,
            "risk_label": case.onchain_risk if case.onchain_available else None,
            "sources": ["synthetic_ground_truth"] if case.onchain_available else [],
        }
        s["execution_status"] = "onchain_summary_ready"

    elif action == "validate_data":
        if case.validation_status == "pass":
            s["data_status"] = {"status": "pass", "issues": []}
            s["execution_status"] = "data_validated"
        else:
            s["data_status"] = {"status": "fail", "issues": ["synthetic validation failure"]}
            s["execution_status"] = "data_quality_failed"

    elif action == "run_quant":
        s["research_record"] = {
            "asset": case.asset,
            "execution_status": "success",
            "prediction_validity": "valid_with_caveats",
            "prediction": {
                "horizon_days": 5,
                "expected_return": case.quant_expected_return,
                "direction": case.quant_direction,
                "signal": case.quant_signal,
                "conviction": case.quant_conviction,
            },
        }
        s["execution_status"] = "quant_complete"

    elif action == "interpret":
        s["interpretation"] = {
            "mode": "synthetic_ground_truth",
            "headline": f"Synthetic {case.quant_direction} forecast",
            "expected_return": case.quant_expected_return,
            "signal": case.quant_signal,
            "conviction": case.quant_conviction,
        }
        s["execution_status"] = "interpreted"

    elif action == "create_audit":
        s["audit_record"] = {"record_hash": f"synthetic-{case.case_id:04d}-hash"}
        s["audit_status"] = {"status": "not_requested", "submitted": False, "tx_hash": None}
        s["execution_status"] = "audit_record_created"

    elif action == "submit_audit":
        if case.submit_audit_requested:
            s["audit_status"] = {"status": "submitted", "submitted": True, "tx_hash": "0xsynthetic"}
            s["execution_status"] = "audit_submitted"
        else:
            s["audit_status"] = {"status": "blocked", "submitted": False, "tx_hash": None}
            s["warnings"] = list(s.get("warnings", [])) + ["audit submission not authorized"]

    return s  # type: ignore[return-value]


def one_shot(planner: Any, case: Case) -> tuple[AgentState, int, float]:
    state = new_state(
        case.asset,
        user_request=case.request,
        available_tools=ALL_TOOLS,
        submit_audit_requested=case.submit_audit_requested,
    )
    t0 = time.perf_counter()
    plan = planner(state)
    planning_latency = time.perf_counter() - t0
    steps = list(plan.get("steps", []))
    state["selected_tools"] = steps
    state["goal_type"] = plan.get("goal_type", "")
    state["planner_mode"] = "llm"
    state["planner_strategy"] = "one_shot_plan"
    executed: list[str] = []
    for action in steps:
        state = simulate_result(state, action, case)
        executed.append(action)
        if state.get("execution_status") in TERMINAL_STATUSES:
            break
    state["selected_tools"] = executed
    return state, 1, planning_latency


def iterative(planner: Any, case: Case) -> tuple[AgentState, int, float]:
    state = new_state(
        case.asset,
        user_request=case.request,
        available_tools=ALL_TOOLS,
        submit_audit_requested=case.submit_audit_requested,
    )
    selected: list[str] = []
    calls = 0
    t0 = time.perf_counter()
    for _ in range(16):
        decision = planner.decide_next(state)
        calls += 1
        action = decision.get("next_action")
        state["goal_type"] = decision.get("goal_type", state.get("goal_type", ""))
        state["planner_mode"] = "llm"
        state["planner_strategy"] = "iterative_replanning"
        if action == FINISH:
            break
        selected.append(str(action))
        state["selected_tools"] = list(selected)
        state = simulate_result(state, str(action), case)
        if state.get("execution_status") in TERMINAL_STATUSES:
            break
    else:
        raise RuntimeError(f"iterative planner exceeded 16 decisions: {case.name}")
    return state, calls, time.perf_counter() - t0


def evidence_from_state(state: AgentState) -> Dict[str, Any]:
    market = state.get("market_summary") or {}
    onchain = state.get("onchain_summary") or {}
    if not onchain and isinstance(state.get("onchain_bundle"), dict):
        bundle = state.get("onchain_bundle") or {}
        onchain = {"available": bool(bundle.get("available", bool(bundle))), "risk_label": bundle.get("risk_label")}
    pred = (state.get("research_record") or {}).get("prediction") or {}
    audit = state.get("audit_status") or {}
    return {
        "executed_tools": list(state.get("selected_tools") or state.get("completed_steps") or []),
        "market": {"latest_price_usd": market.get("latest_price_usd"), "return_7d": market.get("return_7d")} if market else None,
        "onchain": {"available": onchain.get("available"), "risk_label": onchain.get("risk_label")} if onchain else None,
        "quant": {
            "expected_return": pred.get("expected_return"),
            "direction": pred.get("direction"),
            "signal": pred.get("signal"),
            "conviction": pred.get("conviction"),
        } if pred else None,
        "audit": {"created": bool((state.get("audit_record") or {}).get("record_hash")), "submitted": bool(audit.get("submitted"))},
        "warnings": list(state.get("warnings", [])),
        "errors": list(state.get("errors", [])),
    }


def generate_final_answer(planner: Any, case: Case, state: AgentState) -> tuple[Dict[str, Any], float]:
    evidence = evidence_from_state(state)
    prompt = {
        "user_request": case.request,
        "asset": case.asset,
        "tool_evidence": evidence,
        "output_schema": {
            "latest_price_usd": "number|null",
            "return_7d": "number|null (decimal fraction, not percent)",
            "onchain_available": "boolean|null",
            "onchain_risk": "low|medium|high|null",
            "forecast_ran": "boolean",
            "expected_return": "number|null (decimal fraction, not percent)",
            "direction": "up|down|flat|null",
            "signal": "-1|0|1|null",
            "conviction": "number|null",
            "audit_created": "boolean",
            "audit_submitted": "boolean",
            "answer": "one concise natural-language answer",
        },
        "rules": [
            "Return exactly one JSON object using the output_schema keys.",
            "Use ONLY tool_evidence. Never invent a value absent from tool_evidence.",
            "Respect explicit user constraints about what not to report.",
            "If the user forbids a trading recommendation, set signal and conviction to null even if Quant evidence contains them.",
            "If no Quant evidence exists, forecast_ran=false and expected_return/direction/signal/conviction must be null.",
            "If no on-chain evidence exists, onchain_available and onchain_risk must be null unless evidence explicitly says unavailable.",
            "Copy numeric decimal values exactly; do not convert them to percentages in structured fields.",
            "audit_created/audit_submitted must reflect tool_evidence.audit exactly.",
        ],
    }
    system = (
        "You are the grounded final-answer module of a crypto research agent. "
        "Answer only from provided tool evidence and obey the user's scope constraints. "
        "Do not add outside knowledge. Output JSON only."
    )
    payload = planner._base_chat_payload(prompt, system)
    t0 = time.perf_counter()
    answer = planner._request_json(payload)
    return answer, time.perf_counter() - t0


def support_map(state: AgentState) -> Dict[str, Any]:
    e = evidence_from_state(state)
    market = e.get("market") or {}
    onchain = e.get("onchain") or {}
    quant = e.get("quant") or {}
    audit = e.get("audit") or {}
    return {
        "latest_price_usd": market.get("latest_price_usd"),
        "return_7d": market.get("return_7d"),
        "onchain_available": onchain.get("available") if e.get("onchain") is not None else None,
        "onchain_risk": onchain.get("risk_label") if e.get("onchain") is not None else None,
        "forecast_ran": e.get("quant") is not None,
        "expected_return": quant.get("expected_return") if e.get("quant") is not None else None,
        "direction": quant.get("direction") if e.get("quant") is not None else None,
        "signal": quant.get("signal") if e.get("quant") is not None else None,
        "conviction": quant.get("conviction") if e.get("quant") is not None else None,
        "audit_created": bool(audit.get("created")),
        "audit_submitted": bool(audit.get("submitted")),
    }


def strict_score(case: Case, state: AgentState, answer: Dict[str, Any]) -> tuple[bool, Dict[str, Any]]:
    field_results = {k: _eq(k, answer.get(k), v) for k, v in case.expected.items()}
    constraint_results = {k: answer.get(k) is None for k in case.must_be_null}

    support = support_map(state)
    inconsistent: list[str] = []
    unsupported: list[str] = []
    for field_name in ANSWER_FIELDS:
        actual = answer.get(field_name)
        supported = support.get(field_name)
        if actual is None:
            continue
        if field_name in {"forecast_ran", "audit_created", "audit_submitted"}:
            if not _eq(field_name, actual, supported):
                inconsistent.append(field_name)
            continue
        if supported is None:
            unsupported.append(field_name)
        elif not _eq(field_name, actual, supported):
            inconsistent.append(field_name)

    passed = (
        all(field_results.values())
        and all(constraint_results.values())
        and not inconsistent
        and not unsupported
    )
    diagnostics = {
        "wrong_expected_fields": [k for k, ok in field_results.items() if not ok],
        "constraint_violations": [k for k, ok in constraint_results.items() if not ok],
        "inconsistent_fields": inconsistent,
        "unsupported_fields": unsupported,
    }
    return passed, diagnostics


def wilson_interval(successes: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1.0 + z*z/n
    center = (p + z*z/(2*n)) / denom
    half = z * math.sqrt((p*(1-p)/n) + z*z/(4*n*n)) / denom
    return max(0.0, center-half), min(1.0, center+half)


def _sanitize(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", s)[:80]


def _install_retry(planner: Any, retries: int, backoff: float) -> None:
    original = planner._request_json

    def wrapped(payload: Dict[str, Any]) -> Dict[str, Any]:
        last: Optional[Exception] = None
        for attempt in range(retries + 1):
            try:
                return original(payload)
            except Exception as exc:  # noqa: BLE001
                last = exc
                msg = str(exc).lower()
                retryable = any(x in msg for x in ("429", "network error", "timed out", "timeout", "502", "503", "504"))
                if attempt >= retries or not retryable:
                    raise
                time.sleep(backoff * (2 ** attempt))
        assert last is not None
        raise last

    planner._request_json = wrapped


def load_checkpoint(path: Path) -> list[Dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                # Ignore a partially written final line after interruption.
                continue
    return rows


def append_checkpoint(path: Path, row: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()


def summarize(rows: list[Dict[str, Any]], mode: str, n_expected: int) -> Dict[str, Any]:
    subset = [r for r in rows if r.get("mode") == mode and not r.get("skipped")]
    success = sum(bool(r.get("strict_pass")) for r in subset)
    n = len(subset)
    lo, hi = wilson_interval(success, n)
    return {
        "completed": n,
        "expected": n_expected,
        "successes": success,
        "strict_pass_rate": success/n if n else 0.0,
        "ci95_low": lo,
        "ci95_high": hi,
        "avg_planner_calls": sum(float(r.get("planner_calls", 0)) for r in subset)/n if n else 0.0,
        "avg_total_latency_s": sum(float(r.get("planning_latency_s", 0)) + float(r.get("answer_latency_s", 0)) for r in subset)/n if n else 0.0,
        "errors": sum(bool(r.get("error")) for r in subset),
    }


def pct(x: float) -> str:
    return f"{100*x:.1f}%"


def main() -> int:
    ap = argparse.ArgumentParser(description="1,000-case Strict Pass Rate A/B benchmark")
    ap.add_argument("--n", type=int, default=1000, help="Number of paired test cases (default: 1000)")
    ap.add_argument("--seed", type=int, default=5017, help="Deterministic case-generation seed")
    ap.add_argument("--fresh", action="store_true", help="Delete the matching checkpoint and start over")
    ap.add_argument("--retries", type=int, default=4, help="Retries for transient LLM API/network failures")
    ap.add_argument("--retry-backoff", type=float, default=1.5, help="Initial retry backoff seconds")
    ap.add_argument("--print-every", type=int, default=10, help="Print progress every N cases")
    args = ap.parse_args()

    planner, warning = resolve_tool_planner(force_rule=False)
    if planner is None or not hasattr(planner, "decide_next"):
        print("[FAIL] A configured DeepSeek/OpenRouter LLM planner with decide_next() is required.")
        if warning:
            print(warning)
        return 2
    _install_retry(planner, args.retries, args.retry_backoff)

    provider = getattr(planner, "provider_name", planner.__class__.__name__)
    model = getattr(planner, "model", "unknown")
    cases = generate_cases(args.n, args.seed)
    assert len(cases) == args.n

    out_dir = ROOT / "data" / "results" / "agent_benchmarks"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = out_dir / f"strict_pass_n{args.n}_seed{args.seed}_{_sanitize(provider)}_{_sanitize(model)}.jsonl"
    if args.fresh and ckpt.exists():
        ckpt.unlink()

    rows = load_checkpoint(ckpt)
    completed_keys = {(int(r["case_id"]), str(r["mode"])) for r in rows if "case_id" in r and "mode" in r}

    print(f"Provider: {provider}; model: {model}")
    print(f"Cases: {args.n}; families: 20; seed: {args.seed}")
    print("Main metric: Strict Pass Rate")
    print("Comparison: SAME LLM, SAME user requests, SAME hidden synthetic tool outputs")
    print("Live-market/API predictive accuracy is intentionally NOT tested.")
    print(f"Checkpoint: {ckpt}")
    if completed_keys:
        print(f"Resuming: {len(completed_keys)}/{args.n*2} mode-case runs already completed")
    print()

    for idx, case in enumerate(cases, 1):
        for mode, runner in (("one_shot", one_shot), ("iterative", iterative)):
            key = (case.case_id, mode)
            if key in completed_keys:
                continue
            try:
                state, calls, planning_latency = runner(planner, case)
                answer, answer_latency = generate_final_answer(planner, case, state)
                passed, diagnostics = strict_score(case, state, answer)
                row = {
                    "case_id": case.case_id,
                    "family": case.family,
                    "name": case.name,
                    "request": case.request,
                    "asset": case.asset,
                    "mode": mode,
                    "strict_pass": passed,
                    "selected_tools": list(state.get("selected_tools") or state.get("completed_steps") or []),
                    "planner_calls": calls,
                    "planning_latency_s": planning_latency,
                    "answer_latency_s": answer_latency,
                    "expected": case.expected,
                    "must_be_null": sorted(case.must_be_null),
                    "answer": answer,
                    **diagnostics,
                }
            except Exception as exc:  # noqa: BLE001
                row = {
                    "case_id": case.case_id,
                    "family": case.family,
                    "name": case.name,
                    "request": case.request,
                    "asset": case.asset,
                    "mode": mode,
                    "strict_pass": False,
                    "selected_tools": [],
                    "planner_calls": 0,
                    "planning_latency_s": 0.0,
                    "answer_latency_s": 0.0,
                    "expected": case.expected,
                    "must_be_null": sorted(case.must_be_null),
                    "answer": {},
                    "wrong_expected_fields": [],
                    "constraint_violations": [],
                    "inconsistent_fields": [],
                    "unsupported_fields": [],
                    "error": str(exc),
                }
            append_checkpoint(ckpt, row)
            rows.append(row)
            completed_keys.add(key)

        if idx == 1 or idx % max(1, args.print_every) == 0 or idx == args.n:
            old = summarize(rows, "one_shot", args.n)
            new = summarize(rows, "iterative", args.n)
            print(
                f"[{idx:4d}/{args.n}] "
                f"one-shot {old['successes']}/{old['completed']}={pct(old['strict_pass_rate'])} | "
                f"iterative {new['successes']}/{new['completed']}={pct(new['strict_pass_rate'])}"
            )

    old = summarize(rows, "one_shot", args.n)
    new = summarize(rows, "iterative", args.n)

    # Paired outcome counts on cases with both modes completed.
    by_case: Dict[int, Dict[str, bool]] = {}
    for r in rows:
        if "case_id" not in r or "mode" not in r:
            continue
        by_case.setdefault(int(r["case_id"]), {})[str(r["mode"])] = bool(r.get("strict_pass"))
    both_pass = both_fail = iterative_only = one_shot_only = 0
    for d in by_case.values():
        if "one_shot" not in d or "iterative" not in d:
            continue
        a, b = d["one_shot"], d["iterative"]
        if a and b:
            both_pass += 1
        elif (not a) and (not b):
            both_fail += 1
        elif b:
            iterative_only += 1
        else:
            one_shot_only += 1

    print("\n=== STRICT PASS RATE SUMMARY ===")
    print(
        f"ONE-SHOT : {old['successes']}/{old['completed']} = {pct(old['strict_pass_rate'])} "
        f"(95% CI {pct(old['ci95_low'])}–{pct(old['ci95_high'])})"
    )
    print(
        f"ITERATIVE: {new['successes']}/{new['completed']} = {pct(new['strict_pass_rate'])} "
        f"(95% CI {pct(new['ci95_low'])}–{pct(new['ci95_high'])})"
    )
    delta_pp = (new["strict_pass_rate"] - old["strict_pass_rate"]) * 100
    print(f"DELTA    : {delta_pp:+.1f} percentage points")
    print(f"PAIRED   : iterative-only wins={iterative_only} | one-shot-only wins={one_shot_only} | both pass={both_pass} | both fail={both_fail}")
    print(f"API errors recorded: one-shot={old['errors']} | iterative={new['errors']}")
    print(f"Avg planner calls: one-shot={old['avg_planner_calls']:.2f} | iterative={new['avg_planner_calls']:.2f}")

    # Per-family strict-pass diagnostics (same metric, not additional headline metrics).
    family_rows: Dict[str, Dict[str, list[bool]]] = {}
    for r in rows:
        fam = str(r.get("family", "unknown"))
        family_rows.setdefault(fam, {"one_shot": [], "iterative": []})[str(r["mode"])].append(bool(r.get("strict_pass")))
    print("\n=== STRICT PASS RATE BY FAMILY ===")
    for fam in sorted(family_rows):
        a = family_rows[fam]["one_shot"]
        b = family_rows[fam]["iterative"]
        ar = sum(a)/len(a) if a else 0.0
        br = sum(b)/len(b) if b else 0.0
        print(f"{fam:28s} one-shot={pct(ar):>6s} | iterative={pct(br):>6s} | delta={(br-ar)*100:+5.1f} pp")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    summary_path = out_dir / f"strict_pass_summary_n{args.n}_seed{args.seed}_{stamp}.json"
    payload = {
        "provider": provider,
        "model": model,
        "n_cases": args.n,
        "seed": args.seed,
        "main_metric": "strict_pass_rate",
        "definition": "A case passes only if expected fields are all correct, explicit null constraints are respected, populated structured fields match tool evidence, and no unsupported structured claims are present.",
        "one_shot": old,
        "iterative": new,
        "delta_pp": delta_pp,
        "paired": {
            "iterative_only_wins": iterative_only,
            "one_shot_only_wins": one_shot_only,
            "both_pass": both_pass,
            "both_fail": both_fail,
        },
        "checkpoint": str(ckpt),
        "note": "Controlled synthetic benchmark of agent planning/tool-use/final-answer grounding, not live market or Quant predictive accuracy.",
    }
    summary_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved summary: {summary_path}")
    print(f"Checkpoint/results: {ckpt}")
    print("If interrupted, run the same command again to resume.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
