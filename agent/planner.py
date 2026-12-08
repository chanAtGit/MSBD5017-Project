"""Goal-driven planning for the LangGraph crypto research agent.

There are two planning modes:

1. deterministic/rule-based planning: a complete safe workflow is selected once;
2. LLM iterative replanning: after every tool result the LLM sees the updated
   state and selects exactly one next tool (or FINISH).

All LLM decisions are constrained by an allow-list, dependency checks, explicit
blockchain authorization, duplicate-call guards, and a hard planning-step cap.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .state import AgentState


TOOL_DESCRIPTIONS: Dict[str, str] = {
    "fetch_market_data": "Fetch historical/current daily market data for the requested crypto asset.",
    "fetch_onchain_data": "Fetch available on-chain/DEX observations; missing data is reported, never fabricated.",
    "validate_data": "Validate market data quality before quantitative modeling.",
    "run_quant": "Run the deterministic Quant research workflow, including walk-forward evaluation and a 5-day forecast.",
    "interpret": "Explain an existing Quant result; never recompute numerical outputs.",
    "create_audit": "Create a canonical research audit record and SHA-256 hash locally.",
    "submit_audit": "Submit the audit hash to a configured EVM testnet contract. This is only allowed when explicitly requested.",
    "summarize_market": "Summarize fetched market data (latest price, date, and available 1/7/30-day returns).",
    "summarize_onchain": "Summarize available on-chain data coverage, columns, sources, and caveats.",
}

FINISH = "FINISH"

TERMINAL_FAILURES = {
    "data_fetch_failed",
    "data_quality_failed",
    "quant_failed",
    "insufficient_sample",
    "interpretation_failed",
    "audit_record_failed",
}


def _contains(text: str, phrases: tuple[str, ...]) -> bool:
    return any(p in text for p in phrases)


def deterministic_tool_plan(state: AgentState) -> Dict[str, Any]:
    """Choose a minimal complete workflow from the user's stated goal."""
    request = str(state.get("user_request") or "").strip().lower()
    available = set(state.get("available_tools") or TOOL_DESCRIPTIONS.keys())
    submit_requested = bool(state.get("submit_audit_requested"))

    research_terms = (
        "analy", "research", "forecast", "predict", "prediction", "quant",
        "signal", "conviction", "backtest", "研究", "分析", "预测", "量化", "回测", "信号",
    )
    price_terms = (
        "price", "quote", "latest price", "market price", "价格", "现价", "报价", "当前价格",
    )
    onchain_terms = ("onchain", "on-chain", "on chain", "链上", "dex", "whale", "stablecoin", "exchange flow")
    baseline_terms = ("baseline", "market-only", "market only", "no onchain", "no on-chain", "仅市场", "纯市场", "不需要链上")
    data_terms = ("market data", "fetch data", "get data", "行情数据", "市场数据")

    is_research = _contains(request, research_terms)
    is_price_only = _contains(request, price_terms) and not is_research
    is_onchain_only = _contains(request, onchain_terms) and not is_research and not is_price_only
    is_baseline = _contains(request, baseline_terms)
    is_data_only = _contains(request, data_terms) and not is_research

    if is_price_only or is_data_only:
        goal = "market_snapshot"
        steps = ["fetch_market_data", "summarize_market"]
        reason = "The request asks for market information, not a quantitative forecast."
    elif is_onchain_only:
        goal = "onchain_snapshot"
        steps = ["fetch_onchain_data", "summarize_onchain"]
        reason = "The request is specifically about on-chain coverage."
    elif is_baseline:
        goal = "baseline_research"
        steps = ["fetch_market_data", "validate_data", "run_quant", "interpret", "create_audit"]
        reason = "The request explicitly asks for a market-only baseline."
    elif is_research and _contains(request, onchain_terms):
        goal = "enhanced_research"
        steps = ["fetch_market_data", "fetch_onchain_data", "validate_data", "run_quant", "interpret", "create_audit"]
        reason = "The request asks for quantitative research with on-chain evidence."
    elif is_research:
        goal = "quant_research"
        steps = ["fetch_market_data", "validate_data", "run_quant", "interpret", "create_audit"]
        reason = "The request asks for a quantitative forecast/research result."
    else:
        goal = "full_research"
        steps = ["fetch_market_data", "fetch_onchain_data", "validate_data", "run_quant", "interpret", "create_audit"]
        reason = "No narrower goal was supplied; use the comprehensive research workflow."

    if submit_requested:
        steps.append("submit_audit")
        reason += " Real testnet submission was explicitly enabled."

    steps = [step for step in steps if step in available]
    return {"goal_type": goal, "steps": steps, "reason": reason, "mode": "rule_based"}


def deterministic_next_action(state: AgentState) -> Dict[str, Any]:
    """Safe fallback for one next action, derived from the deterministic plan."""
    plan = deterministic_tool_plan(state)
    completed = set(state.get("completed_steps", []))
    action = next((step for step in plan["steps"] if step not in completed), FINISH)
    return {
        "goal_type": plan["goal_type"],
        "next_action": action,
        "reason": f"Rule fallback: {plan['reason']}",
        "mode": "rule_based",
    }


def validate_tool_plan(proposal: Dict[str, Any], state: AgentState) -> Dict[str, Any]:
    """Validate a legacy LLM-proposed full plan against safe dependencies."""
    available = set(state.get("available_tools") or TOOL_DESCRIPTIONS.keys())
    submit_requested = bool(state.get("submit_audit_requested"))
    raw_steps = proposal.get("steps", [])
    if not isinstance(raw_steps, list):
        raise ValueError("Planner 'steps' must be a JSON array")

    steps: List[str] = []
    for item in raw_steps:
        if not isinstance(item, str):
            continue
        action = item.strip()
        if action not in TOOL_DESCRIPTIONS or action not in available:
            continue
        if action == "submit_audit" and not submit_requested:
            continue
        if action not in steps:
            steps.append(action)

    if "summarize_market" in steps and "fetch_market_data" not in steps:
        steps.insert(steps.index("summarize_market"), "fetch_market_data")
    if "summarize_onchain" in steps and "fetch_onchain_data" not in steps:
        steps.insert(steps.index("summarize_onchain"), "fetch_onchain_data")
    if "validate_data" in steps and "fetch_market_data" not in steps:
        steps.insert(steps.index("validate_data"), "fetch_market_data")
    if "run_quant" in steps:
        if "fetch_market_data" not in steps:
            steps.insert(0, "fetch_market_data")
        if "validate_data" not in steps:
            steps.insert(steps.index("run_quant"), "validate_data")
    if "interpret" in steps and "run_quant" not in steps:
        steps.remove("interpret")
    if "create_audit" in steps and "run_quant" not in steps:
        steps.remove("create_audit")
    if "submit_audit" in steps and "create_audit" not in steps:
        steps.remove("submit_audit")

    order = [
        "fetch_market_data", "fetch_onchain_data", "validate_data", "run_quant",
        "interpret", "create_audit", "submit_audit", "summarize_market", "summarize_onchain",
    ]
    steps = sorted(steps, key=order.index)
    if not steps:
        raise ValueError("Planner did not select any valid tools")

    return {
        "goal_type": str(proposal.get("goal_type") or "llm_planned_research"),
        "steps": steps,
        "reason": str(proposal.get("reason") or "LLM selected tools from the allow-listed catalog."),
        "mode": "llm",
    }


def _dependency_safe_action(action: str, state: AgentState) -> tuple[str, Optional[str]]:
    """Return a dependency-safe next action and an optional correction reason."""
    completed = set(state.get("completed_steps", []))
    available = set(state.get("available_tools") or TOOL_DESCRIPTIONS.keys())

    def choose(name: str, why: str) -> tuple[str, str]:
        if name in available and name not in completed:
            return name, why
        return FINISH, why

    if action == "summarize_market" and "fetch_market_data" not in completed:
        return choose("fetch_market_data", "summarize_market requires market data first")
    if action == "summarize_onchain" and "fetch_onchain_data" not in completed:
        return choose("fetch_onchain_data", "summarize_onchain requires on-chain retrieval first")
    if action == "validate_data" and "fetch_market_data" not in completed:
        return choose("fetch_market_data", "validate_data requires market data first")
    if action == "run_quant":
        if "fetch_market_data" not in completed:
            return choose("fetch_market_data", "run_quant requires market data first")
        if "validate_data" not in completed:
            return choose("validate_data", "run_quant requires validation first")
    if action == "interpret" and "run_quant" not in completed:
        if "fetch_market_data" not in completed:
            return choose("fetch_market_data", "interpret requires a Quant result")
        if "validate_data" not in completed:
            return choose("validate_data", "interpret requires a Quant result")
        return choose("run_quant", "interpret requires a Quant result")
    if action == "create_audit" and "run_quant" not in completed:
        if "fetch_market_data" not in completed:
            return choose("fetch_market_data", "create_audit requires a Quant result")
        if "validate_data" not in completed:
            return choose("validate_data", "create_audit requires a Quant result")
        return choose("run_quant", "create_audit requires a Quant result")
    if action == "submit_audit":
        if not state.get("submit_audit_requested"):
            return FINISH, "submit_audit was not explicitly authorized"
        if "create_audit" not in completed:
            if "run_quant" not in completed:
                if "fetch_market_data" not in completed:
                    return choose("fetch_market_data", "submit_audit requires an audit record")
                if "validate_data" not in completed:
                    return choose("validate_data", "submit_audit requires an audit record")
                return choose("run_quant", "submit_audit requires an audit record")
            return choose("create_audit", "submit_audit requires an audit record")
    return action, None




def _finish_guard(state: AgentState) -> tuple[bool, Optional[str], Optional[str]]:
    """Decide whether FINISH is safe for the current request.

    Standard snapshot/research requests must reach a minimal completion state.
    Explicitly conditional requests (``if``, ``only if``, ``unless`` / Chinese
    equivalents) may legitimately stop after an observation without running Quant.
    """
    request = str(state.get("user_request") or "").lower()
    completed = set(state.get("completed_steps", []))
    conditional = _contains(request, ("if ", "only if", "unless", "如果", "仅当", "除非"))
    plan = deterministic_tool_plan(state)
    goal = plan.get("goal_type")

    if state.get("submit_audit_requested") and "submit_audit" not in completed:
        next_step = next((x for x in plan["steps"] if x not in completed), None)
        return False, next_step, "explicit audit submission is not complete"
    if goal == "market_snapshot":
        if "summarize_market" in completed:
            return True, None, None
        next_step = next((x for x in plan["steps"] if x not in completed), None)
        return False, next_step, "market snapshot has not been summarized"
    if goal == "onchain_snapshot":
        if "summarize_onchain" in completed:
            return True, None, None
        next_step = next((x for x in plan["steps"] if x not in completed), None)
        return False, next_step, "on-chain snapshot has not been summarized"
    if conditional:
        # Conditional research may stop after enough evidence exists to decide
        # that the condition for forecasting was not met. If Quant was run,
        # require the normal interpretation + local audit completion.
        if "run_quant" in completed:
            if "create_audit" in completed:
                return True, None, None
            fallback = ["interpret", "create_audit"]
            next_step = next((x for x in fallback if x in (state.get("available_tools") or []) and x not in completed), None)
            return False, next_step, "conditional forecast ran Quant but post-processing is incomplete"
        if "summarize_market" in completed or "summarize_onchain" in completed:
            return True, None, None
    if goal in {"baseline_research", "quant_research", "enhanced_research", "full_research"}:
        if "create_audit" in completed:
            return True, None, None
        next_step = next((x for x in plan["steps"] if x not in completed), None)
        return False, next_step, "research request is not complete until the Quant result is interpreted and locally audited"
    return bool(completed), None, "no completed tool result yet" if not completed else None


def validate_next_decision(proposal: Dict[str, Any], state: AgentState) -> Dict[str, Any]:
    """Validate one iterative LLM decision.

    The LLM may select one allow-listed tool or FINISH. Dependencies are repaired
    conservatively. Already-completed tools cannot be repeated, preventing loops.
    """
    available = set(state.get("available_tools") or TOOL_DESCRIPTIONS.keys())
    completed = set(state.get("completed_steps", []))
    raw_action = str(proposal.get("next_action") or "").strip()
    if raw_action.lower() in {"finish", "end", "done", "stop", "complete"}:
        action = FINISH
    else:
        action = raw_action

    if action != FINISH and action not in TOOL_DESCRIPTIONS:
        raise ValueError(f"Planner selected unknown tool: {action!r}")
    if action != FINISH and action not in available:
        raise ValueError(f"Planner selected unavailable tool: {action!r}")
    if action == "submit_audit" and not state.get("submit_audit_requested"):
        action = FINISH
    if action in completed:
        raise ValueError(f"Planner attempted to repeat completed tool: {action}")

    correction = None
    if action == FINISH:
        safe, required_action, finish_reason = _finish_guard(state)
        if not safe and required_action:
            action, dependency_reason = _dependency_safe_action(required_action, state)
            correction = f"FINISH blocked: {finish_reason}; continue with {action}"
            if dependency_reason:
                correction += f"; {dependency_reason}"
        elif not safe:
            raise ValueError(f"Planner attempted premature FINISH: {finish_reason}")
    else:
        action, correction = _dependency_safe_action(action, state)

    reason = str(proposal.get("reason") or "LLM reassessed the latest tool result and selected the next action.")
    if correction:
        reason = f"{reason} [guardrail correction: {correction}]"

    return {
        "goal_type": str(proposal.get("goal_type") or state.get("goal_type") or "llm_iterative_research"),
        "next_action": action,
        "reason": reason,
        "mode": "llm",
    }


def _parse_json_object(content: str) -> Dict[str, Any]:
    """Parse one JSON object from an LLM response with fence/prose tolerance."""
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", str(content).strip(), flags=re.I)
    try:
        value = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("LLM planner did not return a JSON object") from None
        try:
            value = json.loads(cleaned[start : end + 1])
        except json.JSONDecodeError as exc:
            raise ValueError(f"LLM planner did not return valid JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError("LLM planner response must be a JSON object")
    return value


def _compact_observation(state: AgentState) -> Dict[str, Any]:
    """Build a small, serializable observation for iterative replanning."""
    observation: Dict[str, Any] = {
        "execution_status": state.get("execution_status"),
        "completed_steps": list(state.get("completed_steps", [])),
        "last_tool": state.get("last_tool"),
        "data_status": state.get("data_status") or {},
        "recent_errors": list(state.get("errors", []))[-2:],
        "recent_warnings": list(state.get("warnings", []))[-2:],
    }
    if state.get("market_summary"):
        observation["market_summary"] = state.get("market_summary")
    bundle = state.get("onchain_bundle")
    if bundle is not None:
        if hasattr(bundle, "describe"):
            observation["onchain_observation"] = {
                "available": not bool(getattr(bundle, "empty", True)),
                **bundle.describe(),
            }
        elif isinstance(bundle, dict):
            observation["onchain_observation"] = bundle
    if state.get("onchain_summary"):
        observation["onchain_summary"] = state.get("onchain_summary")
    record = state.get("research_record") or {}
    if record:
        observation["quant_result"] = {
            "execution_status": record.get("execution_status"),
            "prediction_validity": record.get("prediction_validity"),
            "prediction": record.get("prediction"),
            "model_validity": record.get("model_validity"),
        }
    if state.get("interpretation"):
        observation["interpretation_ready"] = True
    if state.get("audit_record"):
        observation["audit_record_ready"] = bool((state.get("audit_record") or {}).get("record_hash"))
    if state.get("audit_status"):
        observation["audit_status"] = state.get("audit_status")
    return observation


@dataclass
class _OpenAICompatibleToolPlanner:
    """Shared client for OpenAI-compatible chat-completions planner APIs."""

    api_key: str
    model: str
    base_url: str
    provider_name: str
    timeout: int = 45
    extra_headers: Optional[Dict[str, str]] = None
    force_json_output: bool = False
    disable_thinking: bool = False

    def _headers(self) -> Dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        if self.extra_headers:
            headers.update(self.extra_headers)
        return headers

    def _request_json(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        request = Request(
            self.base_url.rstrip("/") + "/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers=self._headers(),
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:400]
            raise RuntimeError(f"{self.provider_name} planner HTTP {exc.code}: {detail}") from None
        except URLError as exc:
            raise RuntimeError(f"{self.provider_name} planner network error: {exc.reason}") from None
        content = body.get("choices", [{}])[0].get("message", {}).get("content", "")
        return _parse_json_object(content)

    def _base_chat_payload(self, prompt: Dict[str, Any], system: str) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "model": self.model,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": json.dumps(prompt, ensure_ascii=False)},
            ],
        }
        if self.force_json_output:
            payload["response_format"] = {"type": "json_object"}
        if self.disable_thinking:
            payload["thinking"] = {"type": "disabled"}
        return payload

    def _payload(self, state: AgentState) -> Dict[str, Any]:
        """Legacy one-shot full-plan payload retained for A/B comparison."""
        allowed = [name for name in (state.get("available_tools") or TOOL_DESCRIPTIONS.keys()) if name in TOOL_DESCRIPTIONS]
        prompt = {
            "user_request": state.get("user_request") or "Run a comprehensive crypto research workflow.",
            "asset": state.get("asset"),
            "available_tools": {name: TOOL_DESCRIPTIONS[name] for name in allowed},
            "constraints": [
                "Return JSON only: {goal_type: string, steps: string[], reason: string}.",
                "Select the minimum tools needed to satisfy the request.",
                "Do not invent tools.",
                "run_quant requires fetch_market_data and validate_data.",
                "interpret and create_audit require run_quant.",
                "submit_audit requires create_audit and explicit authorization.",
            ],
            "submit_audit_requested": bool(state.get("submit_audit_requested")),
        }
        return self._base_chat_payload(
            prompt,
            "You are a tool planner for a LangGraph crypto research agent. Select tools; do not calculate market values. Output one JSON object only.",
        )

    def __call__(self, state: AgentState) -> Dict[str, Any]:
        """Legacy one-shot planner, kept for compatibility and benchmarking."""
        return validate_tool_plan(self._request_json(self._payload(state)), state)

    def _next_payload(self, state: AgentState) -> Dict[str, Any]:
        allowed = [name for name in (state.get("available_tools") or TOOL_DESCRIPTIONS.keys()) if name in TOOL_DESCRIPTIONS]
        completed = list(state.get("completed_steps", []))
        remaining = [name for name in allowed if name not in completed]
        prompt = {
            "user_request": state.get("user_request") or "Run a comprehensive crypto research workflow.",
            "asset": state.get("asset"),
            "available_next_tools": {name: TOOL_DESCRIPTIONS[name] for name in remaining},
            "observation_after_previous_tool": _compact_observation(state),
            "constraints": [
                "Return JSON only: {goal_type: string, next_action: string, reason: string}.",
                f"next_action must be exactly one available tool name or {FINISH}.",
                "Reassess the user's goal using the latest observation; do not blindly follow a prewritten sequence.",
                "Never repeat a completed tool.",
                "Select the minimum next action needed to make progress.",
                "run_quant requires fetched and validated market data.",
                "interpret requires a Quant result.",
                "create_audit requires a Quant result.",
                "For a normal quantitative forecast/research request, completion should include interpret and create_audit after run_quant.",
                "submit_audit requires a local audit record and explicit authorization.",
                "If the request is already satisfied by the current state, return FINISH.",
                "If on-chain data is unavailable, do not fabricate it; adapt to a market-only path when that still satisfies the request.",
            ],
            "submit_audit_requested": bool(state.get("submit_audit_requested")),
            "planner_iteration": int(state.get("planner_calls", 0)) + 1,
        }
        return self._base_chat_payload(
            prompt,
            "You are the iterative decision-maker inside a LangGraph crypto research agent. After every tool result, reassess the current state and choose exactly one next tool or FINISH. Do not calculate market values yourself. Output one JSON object only.",
        )

    def decide_next(self, state: AgentState) -> Dict[str, Any]:
        """Call the LLM after every tool result and select one next action."""
        proposal = self._request_json(self._next_payload(state))
        return validate_next_decision(proposal, state)


@dataclass
class OpenRouterToolPlanner(_OpenAICompatibleToolPlanner):
    """OpenRouter-backed LLM planner."""

    base_url: str = "https://openrouter.ai/api/v1"
    provider_name: str = "OpenRouter"
    timeout: int = 45
    extra_headers: Optional[Dict[str, str]] = None
    force_json_output: bool = False
    disable_thinking: bool = False

    def __post_init__(self) -> None:
        if self.extra_headers is None:
            self.extra_headers = {
                "HTTP-Referer": "https://github.com/chanAtGit/MSBD5017-Project",
                "X-Title": "HKUST MSBD5017 Crypto Research Agent Tool Planner",
            }

    @classmethod
    def from_env(cls) -> "OpenRouterToolPlanner":
        key = os.getenv("OPENROUTER_API_KEY", "").strip()
        model = os.getenv("OPENROUTER_MODEL", "").strip()
        if not key or not model:
            raise RuntimeError("OPENROUTER_API_KEY and OPENROUTER_MODEL are required")
        return cls(api_key=key, model=model)


@dataclass
class DeepSeekToolPlanner(_OpenAICompatibleToolPlanner):
    """DeepSeek official-API LLM planner."""

    base_url: str = "https://api.deepseek.com"
    provider_name: str = "DeepSeek"
    timeout: int = 45
    extra_headers: Optional[Dict[str, str]] = None
    force_json_output: bool = True
    disable_thinking: bool = True

    @classmethod
    def from_env(cls) -> "DeepSeekToolPlanner":
        key = os.getenv("DEEPSEEK_API_KEY", "").strip()
        model = os.getenv("DEEPSEEK_MODEL", "deepseek-flash").strip() or "deepseek-flash"
        if not key:
            raise RuntimeError("DEEPSEEK_API_KEY is required")
        return cls(api_key=key, model=model)


def _final_status(state: AgentState) -> str:
    completed = set(state.get("completed_steps", []))
    if "submit_audit" in completed:
        return state.get("execution_status", "completed")
    if "create_audit" in completed:
        return "completed_local_audit"
    if "run_quant" in completed:
        return "quant_completed"
    if "summarize_market" in completed:
        return "market_snapshot_completed"
    if "summarize_onchain" in completed:
        return "onchain_summary_completed"
    return state.get("execution_status", "completed")


def _iterative_planner_node(state: AgentState, tool_planner: Any) -> Dict[str, Any]:
    trace = list(state.get("decision_trace", []))
    updates: Dict[str, Any] = {}
    max_calls = int(state.get("max_planner_calls", 12) or 12)
    calls = int(state.get("planner_calls", 0)) + 1
    if calls > max_calls:
        final = _final_status(state)
        updates.update({
            "next_action": "end",
            "execution_status": final,
            "warnings": list(state.get("warnings", [])) + [f"Planner reached max_planner_calls={max_calls}; stopped safely."],
            "decision_trace": trace + [f"planner loop guard -> end ({final})"],
            "planner_strategy": "iterative_replanning",
        })
        return updates

    try:
        decision = tool_planner.decide_next(state)
        mode = "llm"
    except Exception as exc:  # noqa: BLE001
        decision = deterministic_next_action(state)
        mode = "rule_based"
        updates["warnings"] = list(state.get("warnings", [])) + [
            f"LLM iterative planner failed on call {calls}; used rule-based next action: {exc}"
        ]

    raw = decision.get("next_action", FINISH)
    action = "end" if raw == FINISH else raw
    selected = list(state.get("selected_tools", []))
    if action != "end" and action not in selected:
        selected.append(action)

    history = list(state.get("planner_history", []))
    history.append({
        "call": calls,
        "after_tool": state.get("last_tool"),
        "next_action": raw,
        "mode": mode,
        "reason": decision.get("reason", ""),
    })

    updates.update({
        "planner_calls": calls,
        "planner_strategy": "iterative_replanning",
        "planner_mode": mode if mode == "rule_based" else "llm",
        "goal_type": decision.get("goal_type", state.get("goal_type") or "llm_iterative_research"),
        "plan_reason": decision.get("reason", ""),
        "selected_tools": selected,
        "planner_history": history,
        "next_action": action,
    })
    trace.append(
        f"planner[{mode}] call={calls} after={state.get('last_tool') or 'START'} -> {raw}; "
        f"reason={decision.get('reason', '')}"
    )
    if action == "end":
        final = _final_status(state)
        updates["execution_status"] = final
        trace.append(f"planner selected FINISH -> end ({final})")
    updates["decision_trace"] = trace
    return updates


def make_planner_node(tool_planner: Optional[Callable[[AgentState], Dict[str, Any]]] = None):
    """Create the LangGraph planner node.

    Planner objects exposing ``decide_next`` use true iterative replanning:
    the LLM is called on every return to this node. Plain callables and the
    no-LLM path retain the legacy one-shot plan behavior for compatibility.
    """
    def planner_node(state: AgentState) -> Dict[str, Any]:
        status = state.get("execution_status", "created")
        trace = list(state.get("decision_trace", []))
        if status in TERMINAL_FAILURES:
            trace.append(f"{status} -> end (terminal failure)")
            return {"next_action": "end", "decision_trace": trace}

        if tool_planner is not None and hasattr(tool_planner, "decide_next"):
            return _iterative_planner_node(state, tool_planner)

        updates: Dict[str, Any] = {}
        plan_steps = list(state.get("plan_steps", []))
        if not plan_steps:
            try:
                plan = tool_planner(state) if tool_planner else deterministic_tool_plan(state)
            except Exception as exc:  # noqa: BLE001
                plan = deterministic_tool_plan(state)
                updates["warnings"] = list(state.get("warnings", [])) + [
                    f"LLM tool planner failed; used rule-based plan: {exc}"
                ]
            plan_steps = list(plan.get("steps", []))
            updates.update({
                "plan_steps": plan_steps,
                "selected_tools": plan_steps,
                "goal_type": plan.get("goal_type", "full_research"),
                "plan_reason": plan.get("reason", ""),
                "planner_mode": plan.get("mode", "rule_based"),
                "planner_strategy": "one_shot_plan",
            })
            trace.append(
                f"planner[{plan.get('mode', 'rule_based')}]: goal={plan.get('goal_type')}; "
                f"selected={plan_steps}; reason={plan.get('reason', '')}"
            )

        completed = set(state.get("completed_steps", []))
        next_action = next((step for step in plan_steps if step not in completed), "end")
        if next_action == "end":
            final = _final_status(state)
            updates["execution_status"] = final
            trace.append(f"plan complete -> end ({final})")
        else:
            trace.append(f"planner selects next tool: {next_action}")
        updates["next_action"] = next_action
        updates["decision_trace"] = trace
        return updates

    return planner_node


def plan_next(state: AgentState) -> Dict[str, Any]:
    """Backward-compatible deterministic planner entry point used by tests."""
    return make_planner_node()(state)
