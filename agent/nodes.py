from __future__ import annotations

import math
from typing import Any, Callable, Dict, Optional

import pandas as pd

from crypto_quant import QuantConfig
from crypto_quant.onchain import OnchainBundle

from .state import AgentState
from .tools import ToolRegistry


InterpretFn = Callable[[Dict[str, Any]], Dict[str, Any]]


def _append(state: AgentState, key: str, message: str) -> list[str]:
    values = list(state.get(key, []))
    values.append(message)
    return values


def make_fetch_market_node(tools: ToolRegistry):
    def fetch_market(state: AgentState) -> Dict[str, Any]:
        try:
            market = tools.fetch_market_data(state["asset"], state.get("prediction_timestamp"))
            return {"market_data": market, "execution_status": "market_data_fetched"}
        except Exception as exc:  # noqa: BLE001
            return {
                "execution_status": "data_fetch_failed",
                "errors": _append(state, "errors", f"market data fetch failed: {exc}"),
            }
    return fetch_market


def make_fetch_onchain_node(tools: ToolRegistry):
    def fetch_onchain(state: AgentState) -> Dict[str, Any]:
        try:
            bundle = tools.fetch_onchain_data(state["asset"], state.get("prediction_timestamp"))
            return {"onchain_bundle": bundle, "execution_status": "onchain_data_fetched"}
        except Exception as exc:  # noqa: BLE001
            # On-chain data is optional. A provider outage should not discard a
            # valid market-only Quant run.
            return {
                "onchain_bundle": OnchainBundle(notes=[f"on-chain fetch unavailable: {exc}"]),
                "execution_status": "onchain_data_unavailable",
                "warnings": _append(state, "warnings", f"on-chain fetch unavailable; continuing without it: {exc}"),
            }
    return fetch_onchain


def _finite_float(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def make_summarize_market_node():
    def summarize_market(state: AgentState) -> Dict[str, Any]:
        frame = state.get("market_data")
        if frame is None or frame.empty:
            return {
                "execution_status": "data_fetch_failed",
                "errors": _append(state, "errors", "cannot summarize market data: empty frame"),
            }
        frame = frame.sort_index()
        prices = pd.to_numeric(frame["prices"], errors="coerce").dropna()
        if prices.empty:
            return {
                "execution_status": "data_quality_failed",
                "errors": _append(state, "errors", "cannot summarize market data: no valid prices"),
            }
        latest = _finite_float(prices.iloc[-1])
        summary: Dict[str, Any] = {
            "asset": state.get("asset"),
            "as_of": str(prices.index[-1].date()) if hasattr(prices.index[-1], "date") else str(prices.index[-1]),
            "observations": int(len(prices)),
            "latest_price_usd": latest,
            "market_source": frame.attrs.get("market_source"),
        }
        for days in (1, 7, 30):
            if len(prices) > days:
                base = _finite_float(prices.iloc[-days - 1])
                if base and latest is not None:
                    summary[f"return_{days}d"] = latest / base - 1.0
        for column, output_key in (("market_caps", "market_cap_usd"), ("total_volumes", "volume_usd")):
            if column in frame.columns:
                summary[output_key] = _finite_float(frame[column].iloc[-1])
        return {"market_summary": summary, "execution_status": "market_snapshot_ready"}
    return summarize_market


def make_summarize_onchain_node():
    def summarize_onchain(state: AgentState) -> Dict[str, Any]:
        bundle = state.get("onchain_bundle")
        if bundle is None:
            summary = {"available": False, "available_columns": [], "sources": [], "notes": ["No on-chain bundle was returned."]}
        elif hasattr(bundle, "describe"):
            details = bundle.describe()
            summary = {"available": not bool(getattr(bundle, "empty", True)), **details}
        elif isinstance(bundle, dict):
            summary = {"available": bool(bundle), **bundle}
        else:
            summary = {"available": False, "available_columns": [], "sources": [], "notes": [f"Unsupported on-chain result type: {type(bundle).__name__}"]}
        return {"onchain_summary": summary, "execution_status": "onchain_summary_ready"}
    return summarize_onchain


def make_validate_data_node(tools: ToolRegistry):
    def validate_node(state: AgentState) -> Dict[str, Any]:
        market = state.get("market_data")
        if market is None:
            return {
                "data_status": {"status": "fail", "issues": ["market data missing"]},
                "execution_status": "data_quality_failed",
            }
        result = tools.validate_market_data(market)
        if result.get("status") == "fail":
            return {"data_status": result, "execution_status": "data_quality_failed"}
        updates: Dict[str, Any] = {"data_status": result, "execution_status": "data_validated"}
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
                    "warnings": _append(state, "warnings", f"quant research stopped with status={status}"),
                }
            return {
                "quant_result": result,
                "research_record": record,
                "execution_status": "quant_complete",
            }
        except Exception as exc:  # noqa: BLE001
            return {
                "execution_status": "quant_failed",
                "errors": _append(state, "errors", f"quant research failed: {exc}"),
            }
    return run_quant_node


def deterministic_interpretation(record: Dict[str, Any]) -> Dict[str, Any]:
    """Deterministic, no-API interpretation fallback."""
    pred = record.get("prediction") or {}
    evidence = record.get("quantitative_evidence") or {}
    primary_name = evidence.get("primary_model") or "baseline"
    metrics = (evidence.get("model_comparison") or {}).get(primary_name) or {}
    validity = record.get("model_validity", {}).get("conditions", {})
    caveats = list(validity.get("caveats", []))
    incremental = evidence.get("incremental_value") or {}
    direction = pred.get("direction", "unavailable")
    signal = pred.get("signal")
    action = {1: "long signal", 0: "flat / no-trade", -1: "short signal"}.get(signal, "no actionable signal")
    is_five_minute = (
        pred.get("horizon_bars") == 1
        and (record.get("config") or {}).get("annualisation", 0) > 1000
    )
    horizon_label = "next 5-minute bar" if is_five_minute else f"next {pred.get('horizon_bars', pred.get('horizon_days', 5))} bars"
    if incremental.get("available") and not incremental.get("decision_use_approved"):
        caveats.append(
            "On-chain features were tested but did not pass the out-of-sample decision gate; "
            "the live signal uses the price-only baseline."
        )
    return {
        "mode": "deterministic_fallback",
        "headline": f"{record.get('asset')} {horizon_label} forecast: {direction}",
        "thesis": f"Quant model direction is {direction}; validation-selected action is {action}.",
        "expected_return": pred.get("expected_return"),
        "conviction": pred.get("conviction"),
        "signal": signal,
        "validity_status": record.get("prediction_validity"),
        "evidence": [
            f"OOS directional accuracy={metrics.get('dir_accuracy')}",
            f"OOS rank IC={metrics.get('rank_ic')}",
            f"OOS observations={metrics.get('n_obs')}",
            f"On-chain incremental verdict={incremental.get('verdict', 'unavailable')}",
            f"On-chain decision use approved={incremental.get('decision_use_approved', False)}",
        ],
        "caveats": caveats,
        "action": action,
        "confidence_note": "Interpretation is deterministic; no LLM API was used.",
        "key_drivers": record.get("key_drivers", []),
    }


def make_interpret_node(interpreter: Optional[InterpretFn] = None):
    interpreter = interpreter or deterministic_interpretation

    def interpret_node(state: AgentState) -> Dict[str, Any]:
        try:
            interpretation = interpreter(state.get("research_record", {}))
            return {"interpretation": interpretation, "execution_status": "interpreted"}
        except Exception as exc:  # noqa: BLE001
            fallback = deterministic_interpretation(state.get("research_record", {}))
            fallback["fallback_reason"] = str(exc)
            return {
                "interpretation": fallback,
                "execution_status": "interpreted",
                "warnings": _append(state, "warnings", f"LLM interpretation failed; used deterministic fallback: {exc}"),
            }
    return interpret_node


def make_create_audit_node(tools: ToolRegistry):
    def create_audit_node(state: AgentState) -> Dict[str, Any]:
        try:
            record = tools.create_audit_record(state.get("research_record", {}), state.get("interpretation", {}))
            update = {"audit_record": record, "execution_status": "audit_record_created"}
            if not state.get("submit_audit_requested"):
                update["audit_status"] = {
                    "status": "not_requested", "submitted": False, "tx_hash": None,
                    "reason": "Local SHA-256 audit record created; EVM submission was not requested.",
                }
            return update
        except Exception as exc:  # noqa: BLE001
            return {
                "execution_status": "audit_record_failed",
                "errors": _append(state, "errors", f"audit record creation failed: {exc}"),
            }
    return create_audit_node


def make_submit_audit_node(tools: ToolRegistry):
    def submit_audit_node(state: AgentState) -> Dict[str, Any]:
        try:
            result = tools.submit_audit_record(state["audit_record"])
            if result.get("submitted"):
                return {"audit_status": result, "execution_status": "completed"}
            return {
                "audit_status": result,
                "execution_status": "completed_with_audit_issue",
                "warnings": _append(state, "warnings", f"audit not submitted: {result.get('reason', result.get('status'))}"),
            }
        except Exception as exc:  # noqa: BLE001
            return {
                "audit_status": {"status": "failed", "submitted": False, "tx_hash": None, "reason": str(exc)},
                "execution_status": "completed_with_audit_issue",
                "warnings": _append(state, "warnings", f"audit submission failed: {exc}"),
            }
    return submit_audit_node


def make_fetch_data_node(tools: ToolRegistry):
    """Backward-compatible composite fetch node for older callers."""
    fetch_market = make_fetch_market_node(tools)
    fetch_onchain = make_fetch_onchain_node(tools)

    def fetch_data(state: AgentState) -> Dict[str, Any]:
        market_update = fetch_market(state)
        if market_update.get("execution_status") == "data_fetch_failed":
            return market_update
        merged = dict(state)
        merged.update(market_update)
        onchain_update = fetch_onchain(merged)
        market_update.update(onchain_update)
        return market_update
    return fetch_data


def track_completed_step(action: str, node: Callable[[AgentState], Dict[str, Any]]):
    """Wrap a graph node so the planner can choose the next uncompleted tool."""
    def tracked(state: AgentState) -> Dict[str, Any]:
        update = node(state)
        if update.get("execution_status") in {
            "data_fetch_failed", "data_quality_failed", "quant_failed", "insufficient_sample", "audit_record_failed"
        }:
            return update
        completed = list(state.get("completed_steps", []))
        if action not in completed:
            completed.append(action)
        update["completed_steps"] = completed
        return update
    return tracked
