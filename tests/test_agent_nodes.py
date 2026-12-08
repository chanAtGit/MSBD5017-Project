from __future__ import annotations

import numpy as np
import pandas as pd

from agent.manual_runner import run_sequential
from agent.nodes import make_validate_data_node
from agent.state import new_state
from agent.tools import DisabledBlockchainSubmitter, ToolRegistry
from crypto_quant.onchain import OnchainBundle


class SyntheticMarketProvider:
    def __init__(self, n: int = 650):
        self.n = n

    def fetch_market_data(self, asset: str, prediction_timestamp=None):
        rng = np.random.default_rng(42)
        idx = pd.date_range("2024-01-01", periods=self.n, freq="D")
        price = 100 * np.exp(np.cumsum(rng.normal(0.0004, 0.02, self.n)))
        frame = pd.DataFrame(
            {
                "prices": price,
                "market_caps": price * 20_000_000,
                "total_volumes": np.exp(rng.normal(20, 0.2, self.n)),
            },
            index=idx,
        )
        return frame


class EmptyOnchain:
    def fetch_onchain_data(self, asset: str, prediction_timestamp=None):
        return OnchainBundle(notes=["test: no on-chain data"])


def test_validation_stops_on_non_positive_price():
    tools = ToolRegistry(market_provider=SyntheticMarketProvider(), onchain_provider=EmptyOnchain())
    frame = SyntheticMarketProvider(20).fetch_market_data("bitcoin")
    frame.iloc[3, frame.columns.get_loc("prices")] = 0.0
    state = new_state("bitcoin", market_data=frame)
    out = make_validate_data_node(tools)(state)
    assert out["execution_status"] == "data_quality_failed"
    assert out["execution_status"] == "data_quality_failed"


def test_sequential_integration_reaches_audit_without_faking_blockchain_success():
    tools = ToolRegistry(
        market_provider=SyntheticMarketProvider(),
        onchain_provider=EmptyOnchain(),
        blockchain_submitter=DisabledBlockchainSubmitter(),
    )
    state = run_sequential("bitcoin", tools)
    assert state["research_record"]["execution_status"] == "success"
    assert state["audit_record"]["record_hash"]
    assert state["audit_status"]["submitted"] is False
    assert state["audit_status"]["status"] == "not_requested"
    assert state["execution_status"] == "completed_local_audit"
    assert "submit_audit" not in state["selected_tools"]


def test_planner_trace_shows_tool_selection():
    from agent.planner import plan_next

    state = new_state("bitcoin")
    out = plan_next(state)
    assert out["next_action"] == "fetch_market_data"
    assert out["selected_tools"] == ["fetch_market_data", "fetch_onchain_data", "validate_data", "run_quant", "interpret", "create_audit"]
    assert "planner[rule_based]" in out["decision_trace"][0]


def test_llm_failure_falls_back_without_losing_quant_result():
    from agent.nodes import make_interpret_node

    def broken(_record):
        raise RuntimeError("provider down")

    state = new_state(
        "bitcoin",
        research_record={
            "asset": "bitcoin",
            "prediction": {"horizon_days": 5, "direction": "down", "signal": 0, "conviction": -0.1},
            "quantitative_evidence": {"primary_model": "baseline", "model_comparison": {"baseline": {}}},
            "model_validity": {"conditions": {"caveats": []}},
            "prediction_validity": "valid_with_caveats",
        },
    )
    out = make_interpret_node(broken)(state)
    assert out["execution_status"] == "interpreted"
    assert out["interpretation"]["mode"] == "deterministic_fallback"
    assert "provider down" in out["interpretation"]["fallback_reason"]


def test_numerical_safety_handles_pathological_large_feature_values():
    from crypto_quant.config import QuantConfig
    from crypto_quant.models import make_estimator

    X = pd.DataFrame({"a": [1.0, 2.0, 1e300, 4.0, 5.0], "b": [0.0, 1.0, 2.0, 3.0, 4.0]})
    y = np.array([0.0, 0.1, -0.1, 0.05, 0.02])
    est = make_estimator(QuantConfig(), alpha=1.0)
    est.fit(X, y)
    pred = est.predict(X)
    assert np.isfinite(pred).all()


def test_price_request_selects_only_market_tools():
    from agent.planner import deterministic_tool_plan

    state = new_state(
        "bitcoin",
        user_request="What is the current BTC price?",
        available_tools=[
            "fetch_market_data", "fetch_onchain_data", "validate_data", "run_quant",
            "interpret", "create_audit", "summarize_market", "summarize_onchain",
        ],
    )
    plan = deterministic_tool_plan(state)
    assert plan["goal_type"] == "market_snapshot"
    assert plan["steps"] == ["fetch_market_data", "summarize_market"]


def test_baseline_research_skips_onchain_but_keeps_quant():
    from agent.planner import deterministic_tool_plan

    state = new_state(
        "ethereum",
        user_request="Run a market-only baseline forecast for ETH",
        available_tools=[
            "fetch_market_data", "fetch_onchain_data", "validate_data", "run_quant",
            "interpret", "create_audit", "submit_audit", "summarize_market", "summarize_onchain",
        ],
    )
    plan = deterministic_tool_plan(state)
    assert plan["goal_type"] == "baseline_research"
    assert "fetch_onchain_data" not in plan["steps"]
    assert plan["steps"] == ["fetch_market_data", "validate_data", "run_quant", "interpret", "create_audit"]


def test_enhanced_research_selects_onchain_tool():
    from agent.planner import deterministic_tool_plan

    state = new_state(
        "solana",
        user_request="Analyze SOL with on-chain data and forecast returns",
        available_tools=[
            "fetch_market_data", "fetch_onchain_data", "validate_data", "run_quant",
            "interpret", "create_audit", "summarize_market", "summarize_onchain",
        ],
    )
    plan = deterministic_tool_plan(state)
    assert plan["goal_type"] == "enhanced_research"
    assert plan["steps"] == ["fetch_market_data", "fetch_onchain_data", "validate_data", "run_quant", "interpret", "create_audit"]


def test_llm_tool_plan_is_allowlisted_and_dependencies_are_added():
    from agent.planner import validate_tool_plan

    state = new_state(
        "bitcoin",
        available_tools=["fetch_market_data", "validate_data", "run_quant", "interpret", "create_audit"],
        submit_audit_requested=False,
    )
    plan = validate_tool_plan(
        {"goal_type": "forecast", "steps": ["run_quant", "interpret", "submit_audit", "delete_files"]},
        state,
    )
    assert plan["steps"] == ["fetch_market_data", "validate_data", "run_quant", "interpret"]
    assert "submit_audit" not in plan["steps"]
    assert "delete_files" not in plan["steps"]


def test_price_workflow_does_not_call_onchain_or_quant():
    class CountingOnchain:
        def __init__(self):
            self.calls = 0

        def fetch_onchain_data(self, asset, prediction_timestamp=None):
            self.calls += 1
            return OnchainBundle(notes=["should not be called"])

    onchain = CountingOnchain()
    tools = ToolRegistry(market_provider=SyntheticMarketProvider(40), onchain_provider=onchain)
    state = run_sequential("bitcoin", tools, user_request="Get the latest BTC price")
    assert state["execution_status"] == "market_snapshot_completed"
    assert state["market_summary"]["latest_price_usd"] is not None
    assert state["completed_steps"] == ["fetch_market_data", "summarize_market"]
    assert onchain.calls == 0
    assert state.get("research_record", {}) == {}


def test_llm_planner_failure_falls_back_to_rule_based_plan():
    from agent.planner import make_planner_node

    def broken(_state):
        raise RuntimeError("planner API unavailable")

    state = new_state(
        "bitcoin",
        user_request="What is the current BTC price?",
        available_tools=["fetch_market_data", "summarize_market", "run_quant"],
    )
    out = make_planner_node(broken)(state)
    assert out["planner_mode"] == "rule_based"
    assert out["selected_tools"] == ["fetch_market_data", "summarize_market"]
    assert "planner API unavailable" in out["warnings"][0]


def test_real_audit_submission_is_only_added_when_explicitly_requested():
    from agent.planner import deterministic_tool_plan

    available = [
        "fetch_market_data", "validate_data", "run_quant", "interpret",
        "create_audit", "submit_audit", "fetch_onchain_data",
    ]
    no_submit = deterministic_tool_plan(new_state(
        "bitcoin", user_request="Analyze BTC", available_tools=available, submit_audit_requested=False
    ))
    with_submit = deterministic_tool_plan(new_state(
        "bitcoin", user_request="Analyze BTC", available_tools=available, submit_audit_requested=True
    ))
    assert "submit_audit" not in no_submit["steps"]
    assert with_submit["steps"][-1] == "submit_audit"


def test_current_dex_volume_request_selects_onchain_not_market_price():
    from agent.planner import deterministic_tool_plan

    state = new_state(
        "solana",
        user_request="What is the current DEX volume for SOL?",
        available_tools=["fetch_market_data", "fetch_onchain_data", "summarize_market", "summarize_onchain"],
    )
    plan = deterministic_tool_plan(state)
    assert plan["goal_type"] == "onchain_snapshot"
    assert plan["steps"] == ["fetch_onchain_data", "summarize_onchain"]


def test_validated_llm_plan_reports_llm_mode():
    from agent.planner import validate_tool_plan

    state = new_state(
        "bitcoin",
        available_tools=["fetch_market_data", "validate_data", "run_quant", "interpret", "create_audit"],
        submit_audit_requested=False,
    )
    plan = validate_tool_plan(
        {"goal_type": "forecast", "steps": ["fetch_market_data", "validate_data", "run_quant", "interpret", "create_audit"]},
        state,
    )
    assert plan["mode"] == "llm"


def test_default_planner_prefers_openrouter_when_env_is_configured(monkeypatch):
    from agent.planner import OpenRouterToolPlanner
    from agent.runner import resolve_tool_planner

    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("DEEPSEEK_MODEL", raising=False)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setenv("OPENROUTER_MODEL", "provider/test-model")
    planner, warning = resolve_tool_planner(force_rule=False)
    assert isinstance(planner, OpenRouterToolPlanner)
    assert warning is None


def test_default_planner_supports_deepseek_official_api(monkeypatch):
    from agent.planner import DeepSeekToolPlanner
    from agent.runner import resolve_tool_planner

    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_MODEL", raising=False)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    monkeypatch.setenv("DEEPSEEK_MODEL", "deepseek-flash")
    planner, warning = resolve_tool_planner(force_rule=False)
    assert isinstance(planner, DeepSeekToolPlanner)
    assert planner.model == "deepseek-flash"
    assert warning is None


def test_deepseek_is_auto_preferred_when_both_providers_exist(monkeypatch):
    from agent.planner import DeepSeekToolPlanner
    from agent.runner import resolve_tool_planner

    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "deepseek-key")
    monkeypatch.setenv("OPENROUTER_API_KEY", "openrouter-key")
    monkeypatch.setenv("OPENROUTER_MODEL", "provider/test-model")
    planner, warning = resolve_tool_planner(force_rule=False)
    assert isinstance(planner, DeepSeekToolPlanner)
    assert warning is None


def test_default_planner_falls_back_when_no_llm_provider_is_configured(monkeypatch):
    from agent.runner import resolve_tool_planner

    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_MODEL", raising=False)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("DEEPSEEK_MODEL", raising=False)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    planner, warning = resolve_tool_planner(force_rule=False)
    assert planner is None
    assert "using rule-based fallback" in warning


def test_rule_planner_can_be_forced_even_when_llm_is_configured(monkeypatch):
    from agent.runner import resolve_tool_planner

    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    monkeypatch.setenv("DEEPSEEK_MODEL", "deepseek-flash")
    planner, warning = resolve_tool_planner(force_rule=True)
    assert planner is None
    assert "forced" in warning


def test_llm_json_parser_tolerates_code_fence_and_short_prose():
    from agent.planner import _parse_json_object

    value = _parse_json_object('Here is the plan:\n```json\n{"goal_type":"x","steps":["fetch_market_data"],"reason":"ok"}\n```')
    assert value["steps"] == ["fetch_market_data"]


def test_openrouter_planner_response_is_used_as_llm_plan(monkeypatch):
    import json as _json
    import agent.planner as planner_module
    from agent.planner import OpenRouterToolPlanner

    class FakeResponse:
        def __enter__(self):
            return self
        def __exit__(self, exc_type, exc, tb):
            return False
        def read(self):
            body = {
                "choices": [{"message": {"content": _json.dumps({
                    "goal_type": "market_snapshot",
                    "steps": ["fetch_market_data", "summarize_market"],
                    "reason": "Only a price snapshot is requested."
                })}}]
            }
            return _json.dumps(body).encode("utf-8")

    monkeypatch.setattr(planner_module, "urlopen", lambda request, timeout=45: FakeResponse())
    state = new_state(
        "bitcoin",
        user_request="What is the current BTC price?",
        available_tools=["fetch_market_data", "summarize_market", "run_quant"],
    )
    plan = OpenRouterToolPlanner(api_key="test-key", model="provider/test-model")(state)
    assert plan["mode"] == "llm"
    assert plan["steps"] == ["fetch_market_data", "summarize_market"]


def test_deepseek_planner_response_is_used_as_llm_plan(monkeypatch):
    import json as _json
    import agent.planner as planner_module
    from agent.planner import DeepSeekToolPlanner

    captured = {}

    class FakeResponse:
        def __enter__(self):
            return self
        def __exit__(self, exc_type, exc, tb):
            return False
        def read(self):
            body = {
                "choices": [{"message": {"content": _json.dumps({
                    "goal_type": "market_snapshot",
                    "steps": ["fetch_market_data", "summarize_market"],
                    "reason": "Only a price snapshot is requested."
                })}}]
            }
            return _json.dumps(body).encode("utf-8")

    def fake_urlopen(request, timeout=45):
        captured["url"] = request.full_url
        captured["payload"] = _json.loads(request.data.decode("utf-8"))
        return FakeResponse()

    monkeypatch.setattr(planner_module, "urlopen", fake_urlopen)
    state = new_state(
        "bitcoin",
        user_request="What is the current BTC price?",
        available_tools=["fetch_market_data", "summarize_market", "run_quant"],
    )
    plan = DeepSeekToolPlanner(api_key="test-key", model="deepseek-flash")(state)
    assert plan["mode"] == "llm"
    assert plan["steps"] == ["fetch_market_data", "summarize_market"]
    assert captured["url"] == "https://api.deepseek.com/chat/completions"
    assert captured["payload"]["response_format"] == {"type": "json_object"}
    assert captured["payload"]["thinking"] == {"type": "disabled"}


def test_iterative_planner_is_called_after_every_tool_result():
    from agent.planner import FINISH

    class AdaptivePlanner:
        def __init__(self):
            self.snapshots = []

        def decide_next(self, state):
            self.snapshots.append({
                "completed": list(state.get("completed_steps", [])),
                "last_tool": state.get("last_tool"),
                "has_market_summary": bool(state.get("market_summary")),
            })
            completed = set(state.get("completed_steps", []))
            if "fetch_market_data" not in completed:
                action = "fetch_market_data"
            elif "summarize_market" not in completed:
                action = "summarize_market"
            else:
                action = FINISH
            return {"goal_type": "market_snapshot", "next_action": action, "reason": "adaptive test", "mode": "llm"}

    planner = AdaptivePlanner()
    tools = ToolRegistry(market_provider=SyntheticMarketProvider(40), onchain_provider=EmptyOnchain())
    state = run_sequential(
        "bitcoin",
        tools,
        user_request="Get the latest BTC price",
        tool_planner=planner,
    )
    assert state["planner_strategy"] == "iterative_replanning"
    assert state["planner_calls"] == 3
    assert state["completed_steps"] == ["fetch_market_data", "summarize_market"]
    assert planner.snapshots[0]["last_tool"] is None
    assert planner.snapshots[1]["last_tool"] == "fetch_market_data"
    assert planner.snapshots[2]["last_tool"] == "summarize_market"
    assert planner.snapshots[2]["has_market_summary"] is True


def test_iterative_next_action_dependency_guard_repairs_unsafe_quant_choice():
    from agent.planner import validate_next_decision

    state = new_state(
        "bitcoin",
        available_tools=["fetch_market_data", "validate_data", "run_quant"],
    )
    decision = validate_next_decision(
        {"goal_type": "forecast", "next_action": "run_quant", "reason": "forecast now"},
        state,
    )
    assert decision["next_action"] == "fetch_market_data"
    assert "guardrail correction" in decision["reason"]


def test_iterative_planner_rejects_duplicate_tool_call():
    import pytest
    from agent.planner import validate_next_decision

    state = new_state(
        "bitcoin",
        available_tools=["fetch_market_data", "summarize_market"],
        completed_steps=["fetch_market_data"],
    )
    with pytest.raises(ValueError, match="repeat completed tool"):
        validate_next_decision(
            {"goal_type": "market_snapshot", "next_action": "fetch_market_data", "reason": "again"},
            state,
        )


def test_deepseek_iterative_payload_contains_latest_observation(monkeypatch):
    import json as _json
    import agent.planner as planner_module
    from agent.planner import DeepSeekToolPlanner

    captured = []

    class FakeResponse:
        def __enter__(self):
            return self
        def __exit__(self, exc_type, exc, tb):
            return False
        def read(self):
            return _json.dumps({
                "choices": [{"message": {"content": _json.dumps({
                    "goal_type": "market_snapshot",
                    "next_action": "summarize_market",
                    "reason": "Market data has been fetched; summarize it now."
                })}}]
            }).encode("utf-8")

    def fake_urlopen(request, timeout=45):
        captured.append(_json.loads(request.data.decode("utf-8")))
        return FakeResponse()

    monkeypatch.setattr(planner_module, "urlopen", fake_urlopen)
    state = new_state(
        "bitcoin",
        user_request="What is the current BTC price?",
        available_tools=["fetch_market_data", "summarize_market"],
        completed_steps=["fetch_market_data"],
        last_tool="fetch_market_data",
        execution_status="market_data_fetched",
    )
    planner = DeepSeekToolPlanner(api_key="test-key", model="deepseek-flash")
    decision = planner.decide_next(state)
    assert decision["next_action"] == "summarize_market"
    user_payload = _json.loads(captured[0]["messages"][1]["content"])
    obs = user_payload["observation_after_previous_tool"]
    assert obs["last_tool"] == "fetch_market_data"
    assert obs["completed_steps"] == ["fetch_market_data"]
    assert user_payload["planner_iteration"] == 1


def test_iterative_planner_max_call_guard_stops_safely():
    from agent.planner import make_planner_node

    class NeverEndingPlanner:
        def decide_next(self, state):
            return {"goal_type": "x", "next_action": "fetch_market_data", "reason": "keep going", "mode": "llm"}

    state = new_state(
        "bitcoin",
        available_tools=["fetch_market_data"],
        planner_calls=2,
        max_planner_calls=2,
    )
    out = make_planner_node(NeverEndingPlanner())(state)
    assert out["next_action"] == "end"
    assert "max_planner_calls=2" in out["warnings"][-1]
