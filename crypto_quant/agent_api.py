"""Compact, deterministic API shared with the Agent interpretation layer."""
from __future__ import annotations

from typing import Any, Dict, Mapping


def summarise(record: Mapping[str, Any]) -> Dict[str, Any]:
    """Return a small digest without altering any Quant result."""
    evidence = record.get("quantitative_evidence") or {}
    models = evidence.get("model_comparison") or {}
    incremental = evidence.get("incremental_value") or {}
    prediction = record.get("prediction") or {}
    validity = record.get("model_validity") or {}
    return {
        "asset": record.get("asset"),
        "execution_status": record.get("execution_status"),
        "prediction_validity": record.get("prediction_validity"),
        "prediction": prediction,
        "primary_model": evidence.get("primary_model"),
        "model_comparison": models,
        "incremental_value": incremental,
        "incremental_by_regime": evidence.get("incremental_by_regime") or [],
        "sample_sufficiency": validity.get("sample_sufficiency") or {},
        "validity_conditions": validity.get("conditions") or {},
        "key_drivers": record.get("key_drivers") or [],
        "risk_indicators": record.get("risk_indicators") or {},
    }
