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
from .state import AgentState
from .tools import ToolRegistry


def _route(state: AgentState) -> str:
    return "stop" if state.get("next_action") == "stop" else "continue"


def build_graph(tools: ToolRegistry, interpreter: Optional[InterpretFn] = None):
    """Build the LangGraph workflow.

    LangGraph is imported lazily so unit tests for adapters/nodes can run even on
    machines where project dependencies have not yet been installed.
    """
    try:
        from langgraph.graph import END, START, StateGraph
    except ImportError as exc:
        raise RuntimeError(
            "LangGraph is not installed. Run `pip install -r requirements.txt` first."
        ) from exc

    graph = StateGraph(AgentState)
    graph.add_node("fetch_data", make_fetch_data_node(tools))
    graph.add_node("validate_data", make_validate_data_node(tools))
    graph.add_node("run_quant", make_run_quant_node(tools))
    graph.add_node("interpret", make_interpret_node(interpreter))
    graph.add_node("create_audit", make_create_audit_node(tools))
    graph.add_node("submit_audit", make_submit_audit_node(tools))

    graph.add_edge(START, "fetch_data")
    graph.add_conditional_edges("fetch_data", _route, {"continue": "validate_data", "stop": END})
    graph.add_conditional_edges("validate_data", _route, {"continue": "run_quant", "stop": END})
    graph.add_conditional_edges("run_quant", _route, {"continue": "interpret", "stop": END})
    graph.add_conditional_edges("interpret", _route, {"continue": "create_audit", "stop": END})
    graph.add_conditional_edges("create_audit", _route, {"continue": "submit_audit", "stop": END})
    graph.add_edge("submit_audit", END)

    return graph.compile()
