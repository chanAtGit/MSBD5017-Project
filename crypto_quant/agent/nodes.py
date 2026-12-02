from __future__ import annotations

from typing import Any, Callable, Dict, Optional

from crypto_quant import QuantConfig

from .state import AgentState
from .tools import ToolRegistry


InterpretFn = Callable[[Dict[str, Any]], Dict[str, Any]]


def _append(state: AgentState, key: str, message: str) -> list[str]:
    values = list(state.get(key, []))
    values.append(message)
    return values


def make_fetch_data_node(tools: ToolRegistry):
    def fetch_data(state: AgentState) -> Dict[str, Any]:
        try:
            market = tools.fetch_market_data(state["asset"], state.get("prediction_timestamp"))
            onchain = tools.fetch_onchain_data(state["asset"], state.get("prediction_timestamp"))
            return {
                "market_data": market,
                "onchain_bundle": onchain,
                "execution_status": "data_fetched",
                "next_action": "validate_data",
            }
        except Exception as exc:  # noqa: BLE001
            return {
                "execution_status": "data_fetch_failed",
                "next_action": "stop",
                "errors": _append(state, "errors", f"data fetch failed: {exc}"),
            }
    return fetch_data


def make_validate_data_node(tools: ToolRegistry):
    def validate_node(state: AgentState) -> Dict[str, Any]:
        market = state.get("market_data")
        if market is None:
            return {
                "data_status": {"status": "fail", "issues": ["market data missing"]},
                "execution_status": "data_quality_failed",
                "next_action": "stop",
            }
        result = tools.validate_market_data(market)
        if result.get("status") == "fail":
            return {
                "data_status": result,
                "execution_status": "data_quality_failed",
                "next_action": "stop",
            }
        updates: Dict[str, Any] = {
            "data_status": result,
            "execution_status": "data_validated",
            "next_action": "run_quant",
        }
        if result.get("status") == "warn":
            updates["warnings"] = list(state.get("warnings", [])) + list(result.get("warnings", []))
        return updates
    return validate_node


def make_run_quant_node(tools: ToolRegistry):
    def run_quant_node(state: AgentState) -> Dict[str, Any]:
        try:
            cfg = QuantConfig(**state.get("research_config", {})) if state.get("research_config") else QuantConfig()
            result = tools.run_quant(
                state["market_data"],
                state["asset"],
                onchain_bundle=state.get("onchain_bundle"),
                config=cfg,
            )
            record = result.record
            status = record.get("execution_status", "unknown")
            if status != "success":
                return {
                    "quant_result": result,
                    "research_record": record,
                    "execution_status": status,
                    "next_action": "stop",
                    "warnings": _append(state, "warnings", f"quant research stopped with status={status}"),
                }
            return {
                "quant_result": result,
                "research_record": record,
                "execution_status": "quant_complete",
                "next_action": "interpret",
            }
        except Exception as exc:  # noqa: BLE001
            return {
                "execution_status": "quant_failed",
                "next_action": "stop",
                "errors": _append(state, "errors", f"quant research failed: {exc}"),
            }
    return run_quant_node


def deterministic_interpretation(record: Dict[str, Any]) -> Dict[str, Any]:
    """Non-LLM fallback used for tests and before an LLM provider is configured.

    It only reformats values already present in the quantitative record; it does
    not invent new numerical claims.
    """
    pred = record.get("prediction") or {}
    validity = record.get("model_validity", {}).get("conditions", {})
    return {
        "mode": "deterministic_fallback",
        "headline": (
            f"{record.get('asset')} {record.get('horizon_days', 5)}-day forecast: "
            f"{pred.get('direction', 'unavailable')}"
        ),
        "expected_return": pred.get("expected_return"),
        "conviction": pred.get("conviction"),
        "signal": pred.get("signal"),
        "validity_status": record.get("prediction_validity"),
        "caveats": validity.get("caveats", []),
        "key_drivers": record.get("key_drivers", []),
        "note": "Replace this formatter with an LLM structured-output adapter once the model/API is selected.",
    }


def make_interpret_node(interpreter: Optional[InterpretFn] = None):
    interpreter = interpreter or deterministic_interpretation

    def interpret_node(state: AgentState) -> Dict[str, Any]:
        try:
            interpretation = interpreter(state.get("research_record", {}))
            return {
                "interpretation": interpretation,
                "execution_status": "interpreted",
                "next_action": "create_audit",
            }
        except Exception as exc:  # noqa: BLE001
            return {
                "execution_status": "interpretation_failed",
                "next_action": "stop",
                "errors": _append(state, "errors", f"interpretation failed: {exc}"),
            }
    return interpret_node


def make_create_audit_node(tools: ToolRegistry):
    def create_audit_node(state: AgentState) -> Dict[str, Any]:
        try:
            record = tools.create_audit_record(state.get("research_record", {}), state.get("interpretation", {}))
            return {
                "audit_record": record,
                "execution_status": "audit_record_created",
                "next_action": "submit_audit",
            }
        except Exception as exc:  # noqa: BLE001
            return {
                "execution_status": "audit_record_failed",
                "next_action": "stop",
                "errors": _append(state, "errors", f"audit record creation failed: {exc}"),
            }
    return create_audit_node


def make_submit_audit_node(tools: ToolRegistry):
    def submit_audit_node(state: AgentState) -> Dict[str, Any]:
        try:
            result = tools.submit_audit_record(state["audit_record"])
            if result.get("submitted"):
                return {
                    "audit_status": result,
                    "execution_status": "completed",
                    "next_action": "end",
                }
            return {
                "audit_status": result,
                # Quant research remains successful even when blockchain is not configured/fails.
                "execution_status": "completed_with_audit_issue",
                "next_action": "end",
                "warnings": _append(state, "warnings", f"audit not submitted: {result.get('reason', result.get('status'))}"),
            }
        except Exception as exc:  # noqa: BLE001
            return {
                "audit_status": {"status": "failed", "submitted": False, "tx_hash": None, "reason": str(exc)},
                "execution_status": "completed_with_audit_issue",
                "next_action": "end",
                "warnings": _append(state, "warnings", f"audit submission failed: {exc}"),
            }
    return submit_audit_node
