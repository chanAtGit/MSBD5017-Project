from __future__ import annotations

import json
from dataclasses import dataclass, field
from hashlib import sha256
from typing import Any, Dict, Optional, Protocol

import pandas as pd

from crypto_quant import QuantConfig, run_quant_research, validate_data
from crypto_quant.onchain import OnchainBundle

from .adapters import EmptyOnchainProvider, MarketDataProvider, OnchainDataProvider


class BlockchainSubmitter(Protocol):
    def submit(self, record_hash: str, metadata: Dict[str, Any]) -> Dict[str, Any]:
        ...


@dataclass
class DisabledBlockchainSubmitter:
    """Safe placeholder: never pretends an on-chain write succeeded."""

    reason: str = "blockchain submitter not configured"

    def submit(self, record_hash: str, metadata: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "status": "not_configured",
            "submitted": False,
            "record_hash": record_hash,
            "tx_hash": None,
            "block_number": None,
            "reason": self.reason,
        }


@dataclass
class ToolRegistry:
    market_provider: MarketDataProvider
    onchain_provider: OnchainDataProvider = field(default_factory=EmptyOnchainProvider)
    blockchain_submitter: BlockchainSubmitter = field(default_factory=DisabledBlockchainSubmitter)
    auto_escalate_market_history: bool = True

    def fetch_market_data(self, asset: str, prediction_timestamp: Optional[str] = None) -> pd.DataFrame:
        return self.market_provider.fetch_market_data(asset, prediction_timestamp)

    def fetch_onchain_data(self, asset: str, prediction_timestamp: Optional[str] = None) -> OnchainBundle:
        return self.onchain_provider.fetch_onchain_data(asset, prediction_timestamp)

    def validate_market_data(self, market: pd.DataFrame) -> Dict[str, Any]:
        return validate_data(market)

    def run_quant(self, market: pd.DataFrame, asset: str, onchain_bundle: Optional[OnchainBundle] = None,
                  config: Optional[QuantConfig] = None) -> Any:
        return run_quant_research(
            market=market,
            asset=asset,
            onchain_bundle=onchain_bundle,
            config=config,
            market_source=market.attrs.get("market_source"),
            data_notes=market.attrs.get("data_notes") or None,
            auto_escalate=self.auto_escalate_market_history,
        )

    def create_audit_record(self, research_record: Dict[str, Any], interpretation: Dict[str, Any]) -> Dict[str, Any]:
        payload = {
            "research_record": research_record,
            "interpretation": interpretation,
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str, allow_nan=False)
        digest = sha256(canonical.encode("utf-8")).hexdigest()
        return {
            "algorithm": "sha256",
            "record_hash": digest,
            "payload": payload,
        }

    def submit_audit_record(self, audit_record: Dict[str, Any]) -> Dict[str, Any]:
        return self.blockchain_submitter.submit(
            audit_record["record_hash"],
            {
                "asset": audit_record.get("payload", {}).get("research_record", {}).get("asset"),
                "run_id": audit_record.get("payload", {}).get("research_record", {}).get("run_id"),
            },
        )
