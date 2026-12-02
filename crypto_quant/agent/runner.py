from __future__ import annotations

from typing import Optional

from .graph import build_graph
from .nodes import InterpretFn
from .state import AgentState, new_state
from .tools import ToolRegistry


def run_agent(asset: str, tools: ToolRegistry, prediction_timestamp: Optional[str] = None,
              interpreter: Optional[InterpretFn] = None, research_config: Optional[dict] = None) -> AgentState:
    graph = build_graph(tools, interpreter=interpreter)
    initial = new_state(
        asset,
        prediction_timestamp=prediction_timestamp,
        research_config=research_config or {},
    )
    return graph.invoke(initial)
