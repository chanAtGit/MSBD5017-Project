"""Planner-loop runner used by offline tests and as a no-LangGraph fallback."""
from __future__ import annotations

from typing import Callable, Dict, Optional

from .nodes import (
    InterpretFn,
    make_create_audit_node,
    make_fetch_market_node,
    make_fetch_onchain_node,
    make_interpret_node,
    make_run_quant_node,
    make_submit_audit_node,
    make_summarize_market_node,
    make_summarize_onchain_node,
    make_validate_data_node,
    track_completed_step,
)
from .planner import make_planner_node
from .state import AgentState, new_state
from .tools import ToolRegistry


def _apply(state: AgentState, update: dict) -> AgentState:
    merged = dict(state)
    merged.update(update)
    return merged  # type: ignore[return-value]


def run_sequential(
    asset: str,
    tools: ToolRegistry,
    prediction_timestamp: Optional[str] = None,
    interpreter: Optional[InterpretFn] = None,
    research_config: Optional[dict] = None,
    user_request: str = "",
    submit_audit: bool = False,
    allow_onchain: bool = True,
    tool_planner: Optional[Callable[[AgentState], Dict]] = None,
) -> AgentState:
    available = [
        "fetch_market_data", "validate_data", "run_quant", "interpret",
        "create_audit", "summarize_market",
    ]
    if allow_onchain:
        available.extend(["fetch_onchain_data", "summarize_onchain"])
    if submit_audit:
        available.append("submit_audit")

    state = new_state(
        asset,
        prediction_timestamp=prediction_timestamp,
        research_config=research_config or {},
        user_request=user_request,
        available_tools=available,
        submit_audit_requested=submit_audit,
    )
    planner_node = make_planner_node(tool_planner)
    nodes = {
        "fetch_market_data": make_fetch_market_node(tools),
        "fetch_onchain_data": make_fetch_onchain_node(tools),
        "validate_data": make_validate_data_node(tools),
        "run_quant": make_run_quant_node(tools),
        "interpret": make_interpret_node(interpreter),
        "create_audit": make_create_audit_node(tools),
        "submit_audit": make_submit_audit_node(tools),
        "summarize_market": make_summarize_market_node(),
        "summarize_onchain": make_summarize_onchain_node(),
    }
    for _ in range(30):
        state = _apply(state, planner_node(state))
        action = state.get("next_action")
        if action == "end":
            return state
        if action not in nodes:
            raise RuntimeError(f"Planner selected unknown action: {action}")
        state = _apply(state, track_completed_step(action, nodes[action])(state))
    raise RuntimeError("Planner exceeded 30 steps; possible routing loop")
