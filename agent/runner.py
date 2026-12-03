from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

from .adapters import (
    BestEffortOnchainProvider,
    BinanceFiveMinuteMarketDataProvider,
    CoinGeckoMarketDataProvider,
    CsvMarketDataProvider,
    EmptyOnchainProvider,
    canonical_asset,
)
from .blockchain import Web3ContractSubmitter
from .graph import build_graph
from .interpretation import DeepSeekInterpreter, OpenRouterInterpreter
from .manual_runner import run_sequential
from .planner import DeepSeekToolPlanner, OpenRouterToolPlanner
from .nodes import InterpretFn
from .reporting import save_run_artifacts
from .state import AgentState, new_state
from .tools import DisabledBlockchainSubmitter, ToolRegistry


def run_agent(
    asset: str,
    tools: ToolRegistry,
    prediction_timestamp: Optional[str] = None,
    interpreter: Optional[InterpretFn] = None,
    research_config: Optional[dict] = None,
    user_request: str = "",
    submit_audit: bool = False,
    allow_onchain: bool = True,
    tool_planner=None,
    planner_warning: Optional[str] = None,
) -> AgentState:
    asset = canonical_asset(asset)
    try:
        graph = build_graph(tools, interpreter=interpreter, tool_planner=tool_planner)
    except RuntimeError as exc:
        if "LangGraph is not installed" not in str(exc):
            raise
        state = run_sequential(
            asset, tools, prediction_timestamp=prediction_timestamp,
            interpreter=interpreter, research_config=research_config,
            user_request=user_request, submit_audit=submit_audit,
            allow_onchain=allow_onchain, tool_planner=tool_planner,
        )
        warnings = list(state.get("warnings", []))
        warnings.append("LangGraph package unavailable; executed the same planner loop with the sequential fallback.")
        if planner_warning:
            warnings.append(planner_warning)
        state["warnings"] = warnings
        return state
    available = [
        "fetch_market_data", "validate_data", "run_quant", "interpret",
        "create_audit", "summarize_market",
    ]
    if allow_onchain:
        available.extend(["fetch_onchain_data", "summarize_onchain"])
    if submit_audit:
        available.append("submit_audit")
    initial = new_state(
        asset,
        prediction_timestamp=prediction_timestamp,
        research_config=research_config or {},
        user_request=user_request,
        available_tools=available,
        submit_audit_requested=submit_audit,
        warnings=[planner_warning] if planner_warning else [],
    )
    return graph.invoke(initial)


def resolve_tool_planner(force_rule: bool = False):
    """Resolve the LLM-first tool planner from environment configuration.

    Provider selection:
    - ``LLM_PROVIDER=deepseek`` forces the official DeepSeek API.
    - ``LLM_PROVIDER=openrouter`` forces OpenRouter.
    - otherwise auto-detects DeepSeek first, then OpenRouter.

    Any unavailable/misconfigured LLM provider falls back safely to the
    deterministic rule planner.
    """
    import os

    if force_rule:
        return None, "Rule-based planner forced by --rule-planner."

    provider = os.getenv("LLM_PROVIDER", "auto").strip().lower() or "auto"
    candidates = []
    if provider == "deepseek":
        candidates = [("DeepSeek", DeepSeekToolPlanner.from_env)]
    elif provider == "openrouter":
        candidates = [("OpenRouter", OpenRouterToolPlanner.from_env)]
    elif provider in {"auto", ""}:
        if os.getenv("DEEPSEEK_API_KEY", "").strip():
            candidates.append(("DeepSeek", DeepSeekToolPlanner.from_env))
        if os.getenv("OPENROUTER_API_KEY", "").strip() or os.getenv("OPENROUTER_MODEL", "").strip():
            candidates.append(("OpenRouter", OpenRouterToolPlanner.from_env))
    else:
        return None, f"Unknown LLM_PROVIDER={provider!r}; using rule-based fallback."

    errors = []
    for name, factory in candidates:
        try:
            return factory(), None
        except RuntimeError as exc:
            errors.append(f"{name}: {exc}")

    detail = "; ".join(errors) if errors else "no DeepSeek or OpenRouter credentials found"
    return None, f"LLM planner unavailable ({detail}); using rule-based fallback."


def resolve_interpreter():
    """Resolve an optional LLM interpretation provider using the same policy."""
    import os

    provider = os.getenv("LLM_PROVIDER", "auto").strip().lower() or "auto"
    if provider == "deepseek" or (provider == "auto" and os.getenv("DEEPSEEK_API_KEY", "").strip()):
        return DeepSeekInterpreter.from_env()
    if provider == "openrouter" or (provider == "auto" and os.getenv("OPENROUTER_API_KEY", "").strip()):
        return OpenRouterInterpreter.from_env()
    raise RuntimeError("No LLM interpretation provider is configured")


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="MSBD5017 blockchain-native crypto research agent")
    p.add_argument("asset", help="BTC/ETH/SOL or bitcoin/ethereum/solana")
    p.add_argument("--prediction-timestamp", default=None, help="Optional historical cutoff, e.g. 2026-11-17T12:30:00Z")
    p.add_argument("--request", "--goal", dest="user_request", default="", help="Natural-language research goal; the planner selects the required tools")
    p.add_argument("--frequency", choices=("5m", "1d"), default="5m", help="Market-bar frequency; 5m is the project default")
    p.add_argument("--bars", type=int, default=12000, help="Number of live five-minute Binance bars to fetch")
    p.add_argument("--market-csv", default=None, help="Offline CSV/Parquet path; may include {asset}")
    p.add_argument("--offline", action="store_true", help="Use a local market CSV/Parquet and make no market-data API request")
    p.add_argument("--llm", action="store_true", help="Use the configured DeepSeek/OpenRouter interpretation provider; otherwise deterministic fallback")
    p.add_argument("--llm-planner", action="store_true", help="Backward-compatible flag; LLM planning is already the default when DeepSeek/OpenRouter is configured")
    p.add_argument("--rule-planner", action="store_true", help="Force deterministic rule-based planning instead of the default LLM-first planner")
    p.add_argument("--submit-audit", action="store_true", help="Opt in to a real EVM testnet audit transaction")
    p.add_argument("--no-onchain", action="store_true", help="Force market-only baseline")
    p.add_argument("--onchain-api", action="store_true", help="Also try the optional DEX API provider")
    p.add_argument("--output-dir", default="data/results/agent", help="Root directory for run artifacts")
    return p


def main(argv: Optional[list[str]] = None) -> int:
    args = _parser().parse_args(argv)
    project_root = Path(__file__).resolve().parents[1]
    load_dotenv(project_root / ".env")
    asset = canonical_asset(args.asset)

    if args.offline:
        default_csv = (
            project_root / "data" / "raw" / "binance" / "{asset}_5m.csv"
            if args.frequency == "5m"
            else project_root / "data" / "raw" / "coingecko" / "{asset}_daily_365d.csv"
        )
        market_provider = CsvMarketDataProvider(str(args.market_csv or default_csv))
    elif args.frequency == "5m":
        market_provider = BinanceFiveMinuteMarketDataProvider(limit=args.bars, use_cache=True)
    else:
        market_provider = CoinGeckoMarketDataProvider(
            days=365,
            cache_dir=project_root / "data" / "raw" / "coingecko",
            allow_cache_fallback=True,
        )

    if args.no_onchain:
        onchain_provider = EmptyOnchainProvider("market-only run requested by CLI")
    else:
        onchain_provider = BestEffortOnchainProvider(
            csv_dir=project_root / "data" / "onchain",
            use_api=bool(args.onchain_api),
            days=365,
        )

    if args.submit_audit:
        blockchain = Web3ContractSubmitter.from_env()
    else:
        blockchain = DisabledBlockchainSubmitter("on-chain submission is opt-in; rerun with --submit-audit")

    interpreter = resolve_interpreter() if args.llm else None
    tool_planner, planner_warning = resolve_tool_planner(force_rule=args.rule_planner)
    tools = ToolRegistry(
        market_provider=market_provider,
        onchain_provider=onchain_provider,
        blockchain_submitter=blockchain,
        auto_escalate_market_history=not args.offline,
    )

    if args.frequency == "5m":
        # One bar is five minutes. Threshold gating keeps tiny noisy forecasts
        # flat instead of turning every sign change into a trade-like signal.
        research_config = {"horizon": 1, "use_signal_threshold": True}
    else:
        research_config = {
            "horizon": 5,
            "embargo": 5,
            "min_train_size": 180,
            "val_size": 40,
            "annualisation": 365,
            "onchain_ffill_limit": 2,
            "conviction_scale": 1.0,
            "use_signal_threshold": True,
        }

    state = run_agent(
        asset,
        tools,
        prediction_timestamp=args.prediction_timestamp,
        interpreter=interpreter,
        research_config=research_config,
        user_request=args.user_request,
        submit_audit=args.submit_audit,
        allow_onchain=not args.no_onchain,
        tool_planner=tool_planner,
        planner_warning=planner_warning,
    )
    out = save_run_artifacts(state, project_root / args.output_dir)

    record = state.get("research_record") or {}
    pred = record.get("prediction") or {}
    print(f"Asset: {asset}")
    print(f"Goal: {state.get('goal_type')}")
    print(f"Planner mode: {state.get('planner_mode')}")
    print(f"Selected tools: {state.get('selected_tools')}")
    print(f"Agent status: {state.get('execution_status')}")
    print(f"Quant status: {record.get('execution_status')}")
    print(f"Prediction validity: {record.get('prediction_validity')}")
    horizon_label = "next 5-minute bar" if args.frequency == "5m" else "next 5 days"
    print(f"Expected return ({horizon_label}): {pred.get('expected_return')}")
    print(f"Direction / signal / conviction: {pred.get('direction')} / {pred.get('signal')} / {pred.get('conviction')}")
    print(f"Interpretation mode: {(state.get('interpretation') or {}).get('mode')}")
    print(f"Audit status: {(state.get('audit_status') or {}).get('status')}")
    if state.get("market_summary"):
        print(f"Market summary: {state.get('market_summary')}")
    if state.get("onchain_summary"):
        print(f"On-chain summary: {state.get('onchain_summary')}")
    print("Decision trace:")
    for step in state.get("decision_trace", []):
        print(f"  - {step}")
    print(f"Artifacts: {out}")
    if state.get("warnings"):
        print("Warnings:")
        for item in state["warnings"]:
            print(f"  - {item}")
    if state.get("errors"):
        print("Errors:")
        for item in state["errors"]:
            print(f"  - {item}")
    return 0 if record.get("execution_status") == "success" or state.get("execution_status") in {"completed_local_audit", "market_snapshot_completed", "onchain_summary_completed", "completed"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
