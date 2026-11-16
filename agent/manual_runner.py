"""Sequential runner for tests/debugging when LangGraph is unavailable.

This is NOT the production orchestration path. It executes the same node
functions in order so the integration contract can be tested offline.
"""
from __future__ import annotations

from typing import Optional

from .nodes import (
    InterpretFn,
    make_create_audit_node,
    make_fetch_data_node,
    make_interpret_node,
    make_run_quant_node,
    make_submit_audit_node,
    make_validate_data_node,
)
from .state import AgentState, new_state
from .tools import ToolRegistry


def _apply(state: AgentState, update: dict) -> AgentState:
    state = dict(state)
    state.update(update)
    return state  # type: ignore[return-value]


def run_sequential(asset: str, tools: ToolRegistry, prediction_timestamp: Optional[str] = None,
                   interpreter: Optional[InterpretFn] = None, research_config: Optional[dict] = None) -> AgentState:
    state = new_state(asset, prediction_timestamp=prediction_timestamp, research_config=research_config or {})
    nodes = [
        make_fetch_data_node(tools),
        make_validate_data_node(tools),
        make_run_quant_node(tools),
        make_interpret_node(interpreter),
        make_create_audit_node(tools),
        make_submit_audit_node(tools),
    ]
    for node in nodes:
        state = _apply(state, node(state))
        if state.get("next_action") == "stop":
            break
    return state
