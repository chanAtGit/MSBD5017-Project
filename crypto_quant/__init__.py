"""Deterministic quantitative research stack for the on-chain crypto study.

Layers (each one independently testable):

``data_collection``  CoinGecko market + DEX endpoints, caching, retries
``onchain``          CSV / API on-chain providers with provenance
``preprocessing``    causal smoothing, daily alignment, leakage-free pipeline
``features``         ``px_*`` / ``oc_*`` feature blocks + next-bar (5-minute) forward target
``validation``       purged expanding walk-forward folds
``models``           Ridge (primary) / GBM with fold-local scaling
``metrics``          MAE / RMSE / directional accuracy / IC, DM test, regimes
``strategy``         threshold signal, conviction score, cost-aware backtest
``quant_tools``      orchestration + the structured research record
"""

from .config import DEFAULT_CONFIG, SUPPORTED_ASSETS, QuantConfig
from .features import Panel, build_dataset, build_target
from .quant_tools import (
    ResearchResult,
    evaluate_model,
    predict_latest,
    record_hash,
    run_quant_model,
    run_quant_research,
    validate_data,
)
from .validation import purged_walk_forward

__all__ = [
    "DEFAULT_CONFIG",
    "SUPPORTED_ASSETS",
    "QuantConfig",
    "Panel",
    "build_dataset",
    "build_target",
    "ResearchResult",
    "evaluate_model",
    "predict_latest",
    "record_hash",
    "run_quant_model",
    "run_quant_research",
    "validate_data",
    "purged_walk_forward",
]

__version__ = "1.0.0"
