"""Feature engineering for the next-bar (5-minute) forward-return study.

Column names keep their legacy ``_1d`` / ``_30d`` suffixes (bar counts) for
backwards compatibility: on the 5m frame ``px_ret_1d`` is a 1-bar log return,
not a one-day one. The suffix therefore denotes a number of bars, not days.

Design rules (these are what make the baseline-vs-enhanced comparison credible):

* **Strict point-in-time.** Every feature at ``t`` is computed from data with
  index ``<= t``. Only :func:`build_target` looks forward.
* **Two disjoint feature blocks.**
  - ``px_*`` — market / price based features (the benchmark model input).
  - ``oc_*`` — on-chain features (the *only* difference between the enhanced
    and the baseline model, which isolates incremental value).
* **No scaling here.** Standardisation is fitted inside each training fold
  (see :mod:`crypto_quant.models`) so that fold-specific means never leak.
* **Common sample.** Baseline and enhanced models are evaluated on exactly the
  same rows, otherwise the performance difference would be confounded by
  different samples.

Target: ``y_t = P_{t+h} / P_t - 1``. The default five-minute study uses
``h = 1`` (the next five-minute bar); the legacy daily study can pass ``h = 5``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

EPS = 1e-12

# Canonical on-chain input columns the loader may provide.
ONCHAIN_INPUTS: Tuple[str, ...] = (
    "exchange_netflow",          # native units; + = inflow to exchanges
    "exchange_netflow_usd",      # USD notional; preferred when available
    "stablecoin_supply",         # USD supply of major stablecoins
    "dex_volume_usd",            # daily DEX volume
    "dex_liquidity_usd",         # pool liquidity / TVL proxy
    "whale_tx_count",            # count of large transfers
    "whale_value_usd",           # notional of large transfers
    "active_addresses",          # daily active addresses
    "holder_top10_share",        # top-10 holder concentration (0-1)
)

FEATURE_GROUPS: Dict[str, str] = {}


def _register(name: str, group: str) -> str:
    FEATURE_GROUPS[name] = group
    return name


# --------------------------------------------------------------------------- #
# Small point-in-time helpers
# --------------------------------------------------------------------------- #
def _log_return(series: pd.Series, periods: int = 1) -> pd.Series:
    return np.log(series / series.shift(periods))


def _trailing_zscore(series: pd.Series, window: int, min_periods: Optional[int] = None) -> pd.Series:
    min_periods = min_periods or max(5, window // 2)
    mean = series.rolling(window, min_periods=min_periods).mean()
    std = series.rolling(window, min_periods=min_periods).std()
    return (series - mean) / (std + EPS)


def _pct_change_safe(series: pd.Series, periods: int) -> pd.Series:
    return np.log((series + EPS) / (series.shift(periods) + EPS))


def _rsi(series: pd.Series, window: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / window, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / window, adjust=False).mean()
    rs = gain / (loss + EPS)
    return 100.0 - 100.0 / (1.0 + rs)


def realised_vol(log_returns: pd.Series, window: int, annualisation: int = 365) -> pd.Series:
    """Trailing realised volatility, annualised."""
    return log_returns.rolling(window, min_periods=max(5, window // 2)).std() * np.sqrt(annualisation)


# --------------------------------------------------------------------------- #
# Market / price features
# --------------------------------------------------------------------------- #
def build_price_features(df: pd.DataFrame, annualisation: int = 365) -> pd.DataFrame:
    """Market-only feature block (``px_*``). ``df`` must be a bar frame (daily or 5m), ascending."""
    price = df["prices"].astype(float)
    out = pd.DataFrame(index=df.index)

    ret1 = _log_return(price, 1)
    out["px_ret_1d"] = ret1
    for k in (3, 7, 14, 30):
        out[f"px_ret_{k}d"] = _log_return(price, k)

    # Momentum / trend
    for k in (10, 30, 60):
        out[f"px_mom_{k}"] = np.log(price / price.shift(k) + EPS)
    for k in (20, 50):
        ma = price.rolling(k, min_periods=max(5, k // 2)).mean()
        out[f"px_ma_gap_{k}"] = price / (ma + EPS) - 1.0

    # Volatility structure
    for k in (7, 14, 30):
        out[f"px_vol_{k}"] = realised_vol(ret1, k, annualisation)
    out["px_ewma_vol_14"] = ret1.ewm(span=14, adjust=False).std() * np.sqrt(annualisation)
    out["px_vol_ratio_7_30"] = out["px_vol_7"] / (out["px_vol_30"] + EPS)
    out["px_vol_of_vol_30"] = out["px_vol_7"].rolling(30, min_periods=15).std() / (
        out["px_vol_30"] + EPS
    )
    out["px_skew_30"] = ret1.rolling(30, min_periods=15).skew()
    out["px_kurt_30"] = ret1.rolling(30, min_periods=15).kurt()

    # Oscillators / positioning
    out["px_rsi_14"] = _rsi(price, 14) / 100.0
    roll_max_60 = price.rolling(60, min_periods=20).max()
    out["px_drawdown_60"] = price / (roll_max_60 + EPS) - 1.0
    out["px_zscore_30"] = (price - price.rolling(30, min_periods=15).mean()) / (
        price.rolling(30, min_periods=15).std() + EPS
    )

    # Volume / liquidity
    if "total_volumes" in df:
        vol = df["total_volumes"].astype(float).replace(0.0, np.nan)
        out["px_volume_chg_5_20"] = np.log(
            (vol.rolling(5, min_periods=3).mean() + EPS)
            / (vol.rolling(20, min_periods=10).mean() + EPS)
        )
        out["px_volume_z_30"] = _trailing_zscore(np.log(vol + EPS), 30)
        dollar_volume = vol * price
        amihud = (ret1.abs() / (dollar_volume + EPS)).rolling(14, min_periods=7).mean()
        out["px_illiq_14"] = np.log(amihud * 1e9 + EPS)
        out["px_turnover"] = np.log((vol / (df.get("market_caps", price) + EPS)) + EPS)
    if "market_caps" in df:
        mcap = df["market_caps"].astype(float).replace(0.0, np.nan)
        out["px_mcap_chg_7"] = _pct_change_safe(mcap, 7)
        out["px_mcap_mom_30"] = _pct_change_safe(mcap, 30)

    # Intraday range if open/high/low were derived from the intraday grid
    if {"high", "low"}.issubset(df.columns):
        out["px_hl_range"] = np.log((df["high"] + EPS) / (df["low"] + EPS))
        out["px_close_to_high_20"] = price / (
            df["high"].rolling(20, min_periods=10).max() + EPS
        ) - 1.0

    for col in out.columns:
        _register(col, "volatility" if ("vol" in col or "skew" in col or "kurt" in col or "dd" in col or "drawdown" in col) else
                  ("liquidity" if ("volume" in col or "illiq" in col or "turnover" in col or "hl_range" in col or "mcap" in col) else "price"))
    return out


# --------------------------------------------------------------------------- #
# On-chain features
# --------------------------------------------------------------------------- #
def build_onchain_features(df: pd.DataFrame, market: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """On-chain feature block (``oc_*``).

    ``df`` holds canonical timestamped on-chain columns (:data:`ONCHAIN_INPUTS`);
    ``market`` provides price / market cap / volume for normalisation.
    Returns the feature frame and the list of inputs that were actually used.
    """
    out = pd.DataFrame(index=df.index)
    used: List[str] = []
    price = market["prices"].reindex(df.index).astype(float)
    mcap = market.get("market_caps", pd.Series(np.nan, index=market.index)).reindex(df.index).astype(float)
    cex_vol = market.get("total_volumes", pd.Series(np.nan, index=market.index)).reindex(df.index).astype(float)

    # --- Exchange flows (the core "flow" signal: inflow = sell pressure) ---
    flow_usd: Optional[pd.Series] = None
    if "exchange_netflow_usd" in df and df["exchange_netflow_usd"].notna().any():
        flow_usd = df["exchange_netflow_usd"].astype(float)
        used.append("exchange_netflow_usd")
    elif "exchange_netflow" in df and df["exchange_netflow"].notna().any():
        flow_usd = df["exchange_netflow"].astype(float) * price
        used.append("exchange_netflow")

    if flow_usd is not None and mcap.notna().any():
        flow_to_mcap = flow_usd / (mcap + EPS)
        out["oc_netflow_to_mcap"] = flow_to_mcap
        out["oc_netflow_z_30"] = _trailing_zscore(flow_to_mcap, 30)
        out["oc_netflow_ma7_to_mcap"] = flow_to_mcap.rolling(7, min_periods=4).mean()
        out["oc_netflow_trend"] = (
            flow_to_mcap.rolling(3, min_periods=2).mean()
            - flow_to_mcap.rolling(14, min_periods=7).mean()
        )

    # --- Stablecoin liquidity ---
    if "stablecoin_supply" in df and df["stablecoin_supply"].notna().any():
        stable = df["stablecoin_supply"].astype(float)
        used.append("stablecoin_supply")
        out["oc_stable_chg_7"] = _pct_change_safe(stable, 7)
        out["oc_stable_chg_30"] = _pct_change_safe(stable, 30)
        if mcap.notna().any():
            out["oc_stable_to_mcap"] = stable / (mcap + EPS)
        out["oc_stable_z_30"] = _trailing_zscore(_pct_change_safe(stable, 1), 30)

    # --- DEX activity ---
    if "dex_volume_usd" in df and df["dex_volume_usd"].notna().any():
        dex = df["dex_volume_usd"].astype(float).replace(0.0, np.nan)
        used.append("dex_volume_usd")
        out["oc_dex_vol_chg_7"] = _pct_change_safe(dex, 7)
        out["oc_dex_vol_z_30"] = _trailing_zscore(np.log(dex + EPS), 30)
        out["oc_dex_vol_ma7_rel"] = np.log(
            (dex.rolling(7, min_periods=4).mean() + EPS) / (dex.rolling(30, min_periods=15).mean() + EPS)
        )
        if cex_vol.notna().any():
            out["oc_dex_cex_ratio"] = np.log((dex + EPS) / (cex_vol + EPS))
    if "dex_liquidity_usd" in df and df["dex_liquidity_usd"].notna().any():
        liq = df["dex_liquidity_usd"].astype(float).replace(0.0, np.nan)
        used.append("dex_liquidity_usd")
        if mcap.notna().any():
            out["oc_dex_liq_to_mcap"] = np.log(liq / (mcap + EPS) + EPS)
        out["oc_dex_liq_chg_7"] = _pct_change_safe(liq, 7)

    # --- Whale activity ---
    if "whale_tx_count" in df and df["whale_tx_count"].notna().any():
        count = df["whale_tx_count"].astype(float)
        used.append("whale_tx_count")
        out["oc_whale_count_z_30"] = _trailing_zscore(count, 30)
    if "whale_value_usd" in df and df["whale_value_usd"].notna().any():
        wval = df["whale_value_usd"].astype(float)
        used.append("whale_value_usd")
        if mcap.notna().any():
            out["oc_whale_value_to_mcap"] = wval / (mcap + EPS)
        if "whale_tx_count" in df and df["whale_tx_count"].notna().any():
            avg = wval / (df["whale_tx_count"].astype(float) + EPS)
            out["oc_whale_avg_size_z_30"] = _trailing_zscore(avg, 30)

    # --- Network usage / concentration ---
    if "active_addresses" in df and df["active_addresses"].notna().any():
        used.append("active_addresses")
        out["oc_active_addr_chg_7"] = _pct_change_safe(df["active_addresses"].astype(float), 7)
    if "holder_top10_share" in df and df["holder_top10_share"].notna().any():
        used.append("holder_top10_share")
        out["oc_holder_conc_chg_7"] = _pct_change_safe(df["holder_top10_share"].astype(float), 7)

    for col in out.columns:
        if col.startswith(("oc_netflow", "oc_stable")):
            _register(col, "onchain_flow")
        elif col.startswith(("oc_dex", "oc_active")):
            _register(col, "onchain_liquidity")
        else:
            _register(col, "onchain_whale")

    return out.replace([np.inf, -np.inf], np.nan), used


# --------------------------------------------------------------------------- #
# Target + assembly
# --------------------------------------------------------------------------- #
def build_target(prices: pd.Series, horizon: int = 5) -> pd.Series:
    """``y_t = P_{t+h}/P_t - 1`` — the single prediction target of the project."""
    return prices.shift(-horizon) / prices - 1.0


@dataclass
class Panel:
    """Research panel: training rows + the live (target-free) rows on top.

    Attributes
    ----------
    X, y, meta:
        Rows where every feature **and** the next-bar target are observed. These
        are the only rows used for fitting / evaluation.
    X_full, meta_full:
        Rows where the features are observed but the target may still be
        missing (the most recent ``horizon`` bars). This is what a live forecast
        is produced from — dropping them would make it impossible to predict
        "today".
    onchain_inputs:
        Which on-chain series were actually present (empty list == the enhanced
        model is not identifiable and the run must say so).
    """

    X: pd.DataFrame
    y: pd.Series
    meta: pd.DataFrame
    X_full: pd.DataFrame
    meta_full: pd.DataFrame
    onchain_inputs: List[str] = field(default_factory=list)

    @property
    def has_onchain(self) -> bool:
        return any(c.startswith("oc_") for c in self.X.columns)


def build_dataset(
    market: pd.DataFrame,
    onchain: Optional[pd.DataFrame] = None,
    horizon: int = 5,
    annualisation: int = 365,
    onchain_ffill_limit: int = 2,
) -> Panel:
    """Assemble the research panel.

    Parameters
    ----------
    market:
        Chronological bar frame with ``prices``, optionally ``market_caps`` /
        ``total_volumes`` / ``high`` / ``low``).
    onchain:
        Timestamped on-chain frame with any of :data:`ONCHAIN_INPUTS`. Features
        are first computed at the source's own frequency and only then aligned
        forward to market bars. This preserves the meaning of a 7-observation
        change for daily series instead of accidentally treating it as 35
        minutes after reindexing to a five-minute grid.
    """
    market = market.sort_index()
    price_feats = build_price_features(market, annualisation=annualisation)

    used: List[str] = []
    if onchain is not None and not onchain.empty:
        oc = onchain.copy()
        oc.index = pd.to_datetime(oc.index)
        oc = oc.sort_index()
        # Build changes/rolling statistics at the source frequency. For the
        # usual daily on-chain inputs, a 7-period feature therefore remains a
        # seven-day feature. The market normalisers are causal as-of joins.
        market_at_oc = market.reindex(oc.index, method="ffill")
        source_feats, used = build_onchain_features(oc, market_at_oc)
        # Now align the already-computed features to the faster market grid.
        # Limited forward fill prevents old daily observations from silently
        # remaining active after the configured freshness window.
        oc_feats = source_feats.reindex(market.index).ffill(limit=onchain_ffill_limit)
    else:
        oc_feats = pd.DataFrame(index=market.index)

    X_all = pd.concat([price_feats, oc_feats], axis=1)
    y_all = build_target(market["prices"].astype(float), horizon)

    # Realised vol used for regime labelling — computed on past returns only.
    ret1 = np.log(market["prices"].astype(float) / market["prices"].astype(float).shift(1))
    meta_all = pd.DataFrame(index=market.index)
    meta_all["realised_vol"] = realised_vol(ret1, 30, annualisation)
    meta_all["ewma_vol"] = ret1.ewm(span=14, adjust=False).std()
    meta_all["target_window_end"] = meta_all.index.to_series().shift(-horizon)
    meta_all["price"] = market["prices"].astype(float).to_numpy()

    # Rows usable for a live forecast: features + regime vol observed.
    feats_observed = X_all.notna().all(axis=1) & meta_all["realised_vol"].notna()
    X_full = X_all.loc[feats_observed].copy()
    meta_full = meta_all.loc[feats_observed].copy()

    # Rows usable for training/evaluation: additionally need the realised target.
    valid = feats_observed & y_all.notna()
    X, y, meta = X_all.loc[valid].copy(), y_all.loc[valid].copy(), meta_all.loc[valid].copy()

    X.attrs["feature_groups"] = dict(FEATURE_GROUPS)
    X_full.attrs["feature_groups"] = dict(FEATURE_GROUPS)
    return Panel(X=X, y=y, meta=meta, X_full=X_full, meta_full=meta_full, onchain_inputs=used)


def feature_group_map(columns: Iterable[str]) -> Dict[str, str]:
    """Group label for each feature (used for driver summaries)."""
    return {c: FEATURE_GROUPS.get(c, "other") for c in columns}
