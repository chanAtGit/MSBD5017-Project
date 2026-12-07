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
from .state import AgentState
from .tools import ToolRegistry


def _route_action(state: AgentState) -> str:
    return state.get("next_action", "end")


def build_graph(
    tools: ToolRegistry,
    interpreter: Optional[InterpretFn] = None,
    tool_planner: Optional[Callable[[AgentState], Dict]] = None,
):
    """Build a goal-driven LangGraph agent with an observe -> re-plan loop.

    With a DeepSeek/OpenRouter planner, every completed tool returns to the
    planner and triggers a fresh LLM decision using the updated state. The LLM
    chooses one next tool (or FINISH), while allow-list/dependency guardrails
    constrain execution. Rule-based mode keeps the legacy one-shot plan.
    """
    try:
        from langgraph.graph import END, START, StateGraph
    except ImportError as exc:
        raise RuntimeError(
            "LangGraph is not installed. Run `python3 -m pip install -r requirements.txt` first."
        ) from exc

    graph = StateGraph(AgentState)
    graph.add_node("planner", make_planner_node(tool_planner))

    action_nodes = {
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
    for action, node in action_nodes.items():
        graph.add_node(action, track_completed_step(action, node))

    graph.add_edge(START, "planner")
    route_map = {action: action for action in action_nodes}
    route_map["end"] = END
    graph.add_conditional_edges("planner", _route_action, route_map)
    for action in action_nodes:
        graph.add_edge(action, "planner")

    return graph.compile()
