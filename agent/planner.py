"""Goal-driven tool planning for the LangGraph research agent.

The default planner is deterministic and transparent. An optional OpenRouter
planner can propose a tool sequence, but every proposal is checked against an
allow-list and dependency rules before the graph is allowed to execute it.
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
    "fetch_market_data": "Fetch chronological market bars; the default research path uses Binance five-minute bars.",
    "fetch_onchain_data": "Fetch available on-chain/DEX observations; missing data is reported, never fabricated.",
    "validate_data": "Validate market data quality before quantitative modeling.",
    "run_quant": "Run chronological walk-forward evaluation and forecast the next five-minute bar by default.",
    "interpret": "Explain an existing Quant result; never recompute numerical outputs.",
    "create_audit": "Create a canonical research audit record and SHA-256 hash locally.",
    "submit_audit": "Submit the audit hash to a configured EVM testnet contract. This is only allowed when explicitly requested.",
    "summarize_market": "Summarize fetched market data (latest price, date, and available 1/7/30-day returns).",
    "summarize_onchain": "Summarize available on-chain data coverage, columns, sources, and caveats.",
}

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
    """Choose a minimal workflow from the user's stated research goal.

    Examples:
    - price lookup -> market fetch + market summary only;
    - on-chain lookup -> on-chain fetch + coverage summary only;
    - baseline forecast -> market fetch + validate + Quant + interpretation + audit;
    - enhanced/full research -> the baseline workflow plus on-chain retrieval.

    With no explicit request, preserve the project's full-research default.
    """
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
        reason = "The request asks for market information, not a quantitative forecast; skip on-chain retrieval, modeling, LLM interpretation, and audit."
    elif is_onchain_only:
        goal = "onchain_snapshot"
        steps = ["fetch_onchain_data", "summarize_onchain"]
        reason = "The request is specifically about on-chain coverage; fetch and summarize that source without running the Quant model."
    elif is_baseline:
        goal = "baseline_research"
        steps = ["fetch_market_data", "validate_data", "run_quant", "interpret", "create_audit"]
        reason = "The request explicitly asks for a market-only baseline; on-chain retrieval is unnecessary."
    elif is_research and _contains(request, onchain_terms):
        goal = "enhanced_research"
        steps = ["fetch_market_data", "fetch_onchain_data", "validate_data", "run_quant", "interpret", "create_audit"]
        reason = "The request asks for research and on-chain evidence, so select both data sources before Quant."
    elif is_research:
        goal = "quant_research"
        steps = ["fetch_market_data", "validate_data", "run_quant", "interpret", "create_audit"]
        reason = "The request asks for a forecast/research result; select the minimum market-only Quant workflow."
    else:
        goal = "full_research"
        steps = ["fetch_market_data", "fetch_onchain_data", "validate_data", "run_quant", "interpret", "create_audit"]
        reason = "No narrower goal was supplied; use the project's default comprehensive research workflow."

    if submit_requested:
        steps.append("submit_audit")
        reason += " Real testnet submission was explicitly enabled."

    steps = [step for step in steps if step in available]
    return {"goal_type": goal, "steps": steps, "reason": reason, "mode": "rule_based"}


def validate_tool_plan(
    proposal: Dict[str, Any],
    state: AgentState,
) -> Dict[str, Any]:
    """Validate an LLM-proposed plan against allow-list and dependency rules."""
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

    # Add prerequisites in a safe order. This is not a blind execution of the
    # model's response: only known tools and valid dependencies can survive.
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

    # Normalize prerequisite ordering even if the LLM returned a strange order.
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


def _parse_json_object(content: str) -> Dict[str, Any]:
    """Parse one JSON object from an LLM response with light fence/prose tolerance."""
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


@dataclass
class _OpenAICompatibleToolPlanner:
    """Shared planner client for OpenAI-compatible chat-completions APIs."""

    api_key: str
    model: str
    base_url: str
    provider_name: str
    timeout: int = 45
    extra_headers: Optional[Dict[str, str]] = None
    force_json_output: bool = False
    disable_thinking: bool = False

    def _payload(self, state: AgentState) -> Dict[str, Any]:
        allowed = [name for name in (state.get("available_tools") or TOOL_DESCRIPTIONS.keys()) if name in TOOL_DESCRIPTIONS]
        catalog = {name: TOOL_DESCRIPTIONS[name] for name in allowed}
        prompt = {
            "user_request": state.get("user_request") or "Run a comprehensive crypto research workflow.",
            "asset": state.get("asset"),
            "available_tools": catalog,
            "constraints": [
                "Return JSON only: {goal_type: string, steps: string[], reason: string}.",
                "Select the minimum tools needed to satisfy the request.",
                "Do not invent tools. Only use names in available_tools.",
                "run_quant requires fetch_market_data and validate_data.",
                "interpret and create_audit require run_quant.",
                "For any forecast/research request that uses run_quant, include interpret and create_audit after run_quant.",
                "If a forecast/research request explicitly asks for on-chain evidence, include fetch_onchain_data before run_quant.",
                "submit_audit requires create_audit and is allowed only when explicitly enabled.",
                "A simple price lookup should select only fetch_market_data and summarize_market.",
                "An on-chain-only request should select fetch_onchain_data and summarize_onchain, without Quant unless forecasting is requested.",
            ],
            "submit_audit_requested": bool(state.get("submit_audit_requested")),
        }
        payload: Dict[str, Any] = {
            "model": self.model,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": "You are a tool planner for a LangGraph crypto research agent. Select tools; do not calculate market values. Output one JSON object only."},
                {"role": "user", "content": json.dumps(prompt, ensure_ascii=False)},
            ],
        }
        if self.force_json_output:
            payload["response_format"] = {"type": "json_object"}
        if self.disable_thinking:
            payload["thinking"] = {"type": "disabled"}
        return payload

    def __call__(self, state: AgentState) -> Dict[str, Any]:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        if self.extra_headers:
            headers.update(self.extra_headers)
        request = Request(
            self.base_url.rstrip("/") + "/chat/completions",
            data=json.dumps(self._payload(state)).encode("utf-8"),
            headers=headers,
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
        proposal = _parse_json_object(content)
        return validate_tool_plan(proposal, state)


@dataclass
class OpenRouterToolPlanner(_OpenAICompatibleToolPlanner):
    """OpenRouter-backed LLM planner. All outputs are validated before execution."""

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
    """DeepSeek official-API LLM planner using the OpenAI-compatible endpoint."""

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


def make_planner_node(tool_planner: Optional[Callable[[AgentState], Dict[str, Any]]] = None):
    """Create the LangGraph planner node with LLM-first tool selection and safe fallback."""
    def planner_node(state: AgentState) -> Dict[str, Any]:
        status = state.get("execution_status", "created")
        trace = list(state.get("decision_trace", []))
        if status in TERMINAL_FAILURES:
            trace.append(f"{status} -> end (terminal failure)")
            return {"next_action": "end", "decision_trace": trace}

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
