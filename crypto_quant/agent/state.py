from __future__ import annotations

from typing import Any, Dict, List, Optional, TypedDict


class AgentState(TypedDict, total=False):
    """Shared state passed between LangGraph nodes.

    Keep large pandas objects in-memory during a run; only serialisable summaries
    should be written to the final research/audit record.
    """

    asset: str
    prediction_timestamp: Optional[str]
    research_config: Dict[str, Any]

    market_data: Any
    onchain_bundle: Any

    data_status: Dict[str, Any]
    quant_result: Any
    research_record: Dict[str, Any]
    interpretation: Dict[str, Any]

    audit_record: Dict[str, Any]
    audit_status: Dict[str, Any]

    execution_status: str
    next_action: str
    errors: List[str]
    warnings: List[str]


def new_state(asset: str, **overrides: Any) -> AgentState:
    state: AgentState = {
        "asset": asset,
        "prediction_timestamp": None,
        "research_config": {},
        "data_status": {},
        "research_record": {},
        "interpretation": {},
        "audit_record": {},
        "audit_status": {"status": "not_started"},
        "execution_status": "created",
        "next_action": "fetch_data",
        "errors": [],
        "warnings": [],
    }
    state.update(overrides)
    return state
