from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping


def _pct(x: Any) -> str:
    try:
        return f"{float(x) * 100:.2f}%"
    except Exception:
        return "n/a"


def _num(x: Any, digits: int = 3) -> str:
    try:
        return f"{float(x):.{digits}f}"
    except Exception:
        return "n/a"


def render_agent_report(state: Mapping[str, Any]) -> str:
    record = state.get("research_record") or {}
    pred = record.get("prediction") or {}
    ev = record.get("quantitative_evidence") or {}
    models = ev.get("model_comparison") or {}
    incremental = ev.get("incremental_value") or {}
    primary_name = ev.get("primary_model")
    primary = models.get(primary_name) or models.get("baseline") or {}
    interpretation = state.get("interpretation") or {}
    audit = state.get("audit_status") or {}
    market = state.get("market_summary") or {}
    onchain = state.get("onchain_summary") or {}

    lines = [
        f"# Crypto Research Agent Report — {str(record.get('asset') or state.get('asset')).upper()}",
        "",
        f"- User request: {state.get('user_request') or 'Default comprehensive research'}",
        f"- Goal type: **{state.get('goal_type', 'n/a')}**",
        f"- Planner mode: **{state.get('planner_mode', 'n/a')}**",
        f"- Selected tools: `{', '.join(state.get('selected_tools') or [])}`",
        f"- Agent execution: **{state.get('execution_status', 'unknown')}**",
        "",
    ]

    if market:
        lines.extend([
            "## Market snapshot",
            "",
            f"- As of: {market.get('as_of', 'n/a')}",
            f"- Latest price (USD): {_num(market.get('latest_price_usd'), 4)}",
            f"- Observations: {market.get('observations', 'n/a')}",
        ])
        for days in (1, 7, 30):
            key = f"return_{days}d"
            if market.get(key) is not None:
                lines.append(f"- {days}-day return: {_pct(market.get(key))}")
        lines.append("")

    if onchain:
        lines.extend([
            "## On-chain data coverage",
            "",
            f"- Available: {onchain.get('available', False)}",
            f"- Columns: {', '.join(onchain.get('available_columns') or []) or 'none'}",
            f"- Sources: {', '.join(onchain.get('sources') or []) or 'none'}",
        ])
        for note in onchain.get("notes") or []:
            lines.append(f"- Note: {note}")
        lines.append("")

    if record:
        is_five_minute = (
            pred.get("horizon_bars") == 1
            and (record.get("config") or {}).get("annualisation", 0) > 1000
        )
        forecast_label = (
            "next 5-minute bar"
            if is_five_minute
            else f"next {pred.get('horizon_bars', pred.get('horizon_days', 5))} bars"
        )
        lines.extend([
            f"- Quant execution: **{record.get('execution_status', 'unknown')}**",
            f"- Prediction validity: **{record.get('prediction_validity', 'unknown')}**",
            f"- Prediction timestamp: {pred.get('prediction_timestamp', 'n/a')}",
            "",
            "## Forecast",
            "",
            f"- Expected return ({forecast_label}): **{_pct(pred.get('expected_return'))}**",
            f"- Direction: **{pred.get('direction', 'n/a')}**",
            f"- Signal: **{pred.get('signal', 'n/a')}** (-1 short, 0 flat, +1 long)",
            f"- Conviction: **{_num(pred.get('conviction'))}** on [-1, +1]",
            "",
            "## Out-of-sample evidence",
            "",
            f"- Primary model: {primary_name or 'baseline'}",
            f"- MAE: {_num(primary.get('mae_bps'), 1)} bps",
            f"- RMSE: {_num(primary.get('rmse_bps'), 1)} bps",
            f"- Directional accuracy: {_pct(primary.get('dir_accuracy'))}",
            f"- Rank IC: {_num(primary.get('rank_ic'))}",
            f"- OOS observations: {primary.get('n_obs', 'n/a')}",
            "",
            "## On-chain incremental-value test",
            "",
            f"- Available: {incremental.get('available', False)}",
            f"- Verdict: **{incremental.get('verdict', 'unavailable')}**",
            f"- Directional-accuracy change: {_pct(incremental.get('delta_dir_accuracy'))}",
            f"- MAE change: {_num(incremental.get('delta_mae_bps'), 2)} bps (enhanced − baseline)",
            f"- Approved for live decision: **{incremental.get('decision_use_approved', False)}**",
            f"- Decision gate: {incremental.get('decision_gate_reason', 'on-chain comparison unavailable')}",
            "",
            "## Agent interpretation",
            "",
            f"- Mode: {interpretation.get('mode', 'not run')}",
            f"- Headline: {interpretation.get('headline', 'n/a')}",
        ])
        if interpretation.get("thesis"):
            lines.append(f"- Thesis: {interpretation['thesis']}")
        if interpretation.get("action"):
            lines.append(f"- Action: {interpretation['action']}")
        evidence = interpretation.get("evidence") or []
        if evidence:
            lines.extend(["", "### Evidence", ""] + [f"- {x}" for x in evidence])
        caveats = interpretation.get("caveats") or []
        if caveats:
            lines.extend(["", "### Caveats", ""] + [f"- {x}" for x in caveats])

    if state.get("audit_record"):
        lines.extend([
            "",
            "## Audit",
            "",
            f"- Local record hash: `{(state.get('audit_record') or {}).get('record_hash', 'n/a')}`",
            f"- On-chain status: **{audit.get('status', 'not submitted')}**",
            f"- Transaction hash: `{audit.get('tx_hash') or 'not submitted'}`",
        ])

    lines.extend(["", "## Tool-selection trace", ""])
    lines.extend([f"- {step}" for step in state.get("decision_trace", [])])
    if state.get("warnings"):
        lines.extend(["", "## Warnings", ""] + [f"- {x}" for x in state.get("warnings", [])])
    if state.get("errors"):
        lines.extend(["", "## Errors", ""] + [f"- {x}" for x in state.get("errors", [])])
    lines.extend([
        "",
        "> The planner selects only allow-listed tools. Quant calculations and audit hashing remain deterministic; an LLM may plan or interpret, but it cannot alter computed metrics.",
    ])
    return "\n".join(lines) + "\n"


def serialisable_state(state: Mapping[str, Any]) -> dict[str, Any]:
    keep = {
        "asset",
        "prediction_timestamp",
        "research_config",
        "user_request",
        "available_tools",
        "submit_audit_requested",
        "goal_type",
        "plan_steps",
        "selected_tools",
        "completed_steps",
        "planner_mode",
        "plan_reason",
        "market_summary",
        "onchain_summary",
        "data_status",
        "research_record",
        "interpretation",
        "audit_record",
        "audit_status",
        "execution_status",
        "next_action",
        "decision_trace",
        "errors",
        "warnings",
    }
    return {k: state.get(k) for k in keep if k in state}


def save_run_artifacts(state: Mapping[str, Any], output_root: str | Path = "data/results/agent") -> Path:
    asset = str(state.get("asset") or "unknown")
    record = state.get("research_record") or {}
    run_id = str(record.get("run_id") or state.get("run_id") or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")).replace(":", "-")
    out = Path(output_root) / asset / run_id
    out.mkdir(parents=True, exist_ok=True)

    (out / "research_record.json").write_text(
        json.dumps(record, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    (out / "agent_state.json").write_text(
        json.dumps(serialisable_state(state), indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    (out / "research_report.md").write_text(render_agent_report(state), encoding="utf-8")
    return out
