from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from agent.adapters import EmptyOnchainProvider
from agent.manual_runner import run_sequential
from agent.tools import DisabledBlockchainSubmitter, ToolRegistry


class SyntheticMarketProvider:
    """Offline demo only. Never use this as research evidence."""

    def fetch_market_data(self, asset: str, prediction_timestamp=None) -> pd.DataFrame:
        rng = np.random.default_rng(5017)
        n = 650
        idx = pd.date_range(end=pd.Timestamp.utcnow().tz_localize(None).normalize(), periods=n, freq="D")
        log_ret = rng.normal(0.0005, 0.025, n)
        price = 100 * np.exp(np.cumsum(log_ret))
        volume = 1e9 * np.exp(rng.normal(0, 0.2, n))
        mcap = price * 19_000_000
        frame = pd.DataFrame({"prices": price, "market_caps": mcap, "total_volumes": volume}, index=idx)
        if prediction_timestamp:
            frame = frame.loc[frame.index <= pd.Timestamp(prediction_timestamp)]
        return frame


if __name__ == "__main__":
    tools = ToolRegistry(
        market_provider=SyntheticMarketProvider(),
        onchain_provider=EmptyOnchainProvider("demo has no real on-chain source"),
        blockchain_submitter=DisabledBlockchainSubmitter(),
    )
    state = run_sequential("bitcoin", tools)
    print("execution_status:", state.get("execution_status"))
    print("prediction:", state.get("research_record", {}).get("prediction"))
    print("audit_status:", state.get("audit_status"))
