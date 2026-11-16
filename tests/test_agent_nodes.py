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
    assert out["next_action"] == "stop"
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
    assert state["audit_status"]["status"] == "not_configured"
    assert state["execution_status"] == "completed_with_audit_issue"
