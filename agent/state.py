from __future__ import annotations

from typing import Any, Dict, List, Optional, TypedDict


class AgentState(TypedDict, total=False):
    """Shared state passed between LangGraph nodes."""

    asset: str
    prediction_timestamp: Optional[str]
    research_config: Dict[str, Any]
    user_request: str
    available_tools: List[str]
    submit_audit_requested: bool

    goal_type: str
    plan_steps: List[str]
    selected_tools: List[str]
    completed_steps: List[str]
    planner_mode: str
    planner_strategy: str
    planner_calls: int
    max_planner_calls: int
    planner_history: List[Dict[str, Any]]
    plan_reason: str
    last_tool: Optional[str]
    tool_history: List[Dict[str, Any]]

    market_data: Any
    onchain_bundle: Any
    market_summary: Dict[str, Any]
    onchain_summary: Dict[str, Any]

    data_status: Dict[str, Any]
    quant_result: Any
    research_record: Dict[str, Any]
    interpretation: Dict[str, Any]

    audit_record: Dict[str, Any]
    audit_status: Dict[str, Any]

    execution_status: str
    next_action: str
    decision_trace: List[str]
    errors: List[str]
    warnings: List[str]


def new_state(asset: str, **overrides: Any) -> AgentState:
    state: AgentState = {
        "asset": asset,
        "prediction_timestamp": None,
        "research_config": {},
        "user_request": "",
        "available_tools": [],
        "submit_audit_requested": False,
        "goal_type": "",
        "plan_steps": [],
        "selected_tools": [],
        "completed_steps": [],
        "planner_mode": "",
        "planner_strategy": "",
        "planner_calls": 0,
        "max_planner_calls": 12,
        "planner_history": [],
        "plan_reason": "",
        "last_tool": None,
        "tool_history": [],
        "data_status": {},
        "market_summary": {},
        "onchain_summary": {},
        "research_record": {},
        "interpretation": {},
        "audit_record": {},
        "audit_status": {"status": "not_started", "submitted": False, "tx_hash": None},
        "execution_status": "created",
        "next_action": "plan",
        "decision_trace": [],
        "errors": [],
        "warnings": [],
    }
    state.update(overrides)
    return state
