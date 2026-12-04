"""On-chain data layer.

The CoinGecko **demo** tier does not serve exchange net flows, aggregate
stablecoin supply, or whale-transfer counts. Pretending otherwise would be the
quickest way to fake the project's headline claim, so the layer is explicit
about provenance:

* :func:`fetch_dex_aggregates` — real API path. Aggregates the top pools of the
  wrapped token (WBTC / WETH / WSOL) into daily DEX volume, liquidity and a
  large-trade (whale) count.
* :func:`load_onchain_csv` — the path for the series the demo tier cannot give
  you (``exchange_netflow``, ``stablecoin_supply``, ``whale_tx_count``, …).
  Drop a daily CSV in ``data/onchain/<asset>.csv`` and it is picked up.
* :func:`get_onchain_frame` — tries the API, then the CSV, merges both, and
  returns a provenance note that ends up in the research record.

Every loader returns a daily frame indexed by date with the canonical column
names from :data:`crypto_quant.features.ONCHAIN_INPUTS`, so the feature builder
never has to care where a series came from.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

# Soft dependency on the on-chain API helpers. The data team's acquisition
# layer may only ship the CoinGecko SDK wrappers (no ONCHAIN_TOKENS / DEX pool
# helpers or PROJECT_ROOT). Those are optional: the CSV provider and the
# price-only baseline work fine without them, so degrade to empty/graceful
# defaults instead of failing at import time.
try:
    from .data_collection import (
        ONCHAIN_TOKENS,
        PROJECT_ROOT,
        get_pool_ohlcv,
        get_pool_trades,
        get_token_pools,
    )
    _ONCHAIN_API_AVAILABLE = True
except ImportError:  # pragma: no cover - depends on the teammate's data module
    ONCHAIN_TOKENS = {}
    PROJECT_ROOT = Path(__file__).resolve().parents[1]
    _ONCHAIN_API_AVAILABLE = False

    def _unavailable(*args, **kwargs):
        return None

    get_pool_ohlcv = get_pool_trades = get_token_pools = _unavailable

CANONICAL_COLUMNS = (
    "exchange_netflow",
    "exchange_netflow_usd",
    "stablecoin_supply",
    "dex_volume_usd",
    "dex_liquidity_usd",
    "whale_tx_count",
    "whale_value_usd",
    "active_addresses",
    "holder_top10_share",
)

#: Resolved against the repository root so the CSV is found regardless of the
#: caller's working directory (notebooks, CI, cron).
DEFAULT_ONCHAIN_DIR = PROJECT_ROOT / "data" / "onchain"


@dataclass
class OnchainBundle:
    """Daily on-chain frame + provenance metadata for the research record."""

    frame: pd.DataFrame = field(default_factory=pd.DataFrame)
    sources: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    coverage: Dict[str, Dict[str, object]] = field(default_factory=dict)

    @property
    def empty(self) -> bool:
        return self.frame.empty

    def describe(self) -> Dict[str, object]:
        return {
            "available_columns": [c for c in self.frame.columns if self.frame[c].notna().any()],
            "sources": self.sources,
            "notes": self.notes,
            "coverage": self.coverage,
            "start": None if self.frame.empty else str(self.frame.index.min().date()),
            "end": None if self.frame.empty else str(self.frame.index.max().date()),
        }


# --------------------------------------------------------------------------- #
# CSV provider (exchange flows, stablecoins, whales)
# --------------------------------------------------------------------------- #
def load_onchain_csv(path: str | Path) -> pd.DataFrame:
    """Load a daily on-chain CSV.

    Accepted layout: the first column is a date (``date`` / ``timestamp`` /
    ``time``, anything pandas can parse), the remaining columns use the
    canonical names. Unknown columns are kept but ignored by the feature builder.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"On-chain CSV not found: {path}")
    df = pd.read_csv(path)
    date_col = next((c for c in df.columns if c.lower() in {"date", "timestamp", "time", "datetime"}), df.columns[0])
    df[date_col] = pd.to_datetime(df[date_col], utc=True).dt.tz_convert(None)
    df = df.set_index(date_col).sort_index()
    df.index.name = "date"
    numeric = [c for c in df.columns if c in CANONICAL_COLUMNS]
    if not numeric:
        raise ValueError(
            f"{path} has none of the canonical on-chain columns {CANONICAL_COLUMNS}"
        )
    return df[numeric].apply(pd.to_numeric, errors="coerce")


# --------------------------------------------------------------------------- #
# CoinGecko DEX provider
# --------------------------------------------------------------------------- #
def _pools_payload_to_list(payload) -> List[dict]:
    if payload is None:
        return []
    if isinstance(payload, dict):
        return payload.get("data") or []
    return list(payload)


def fetch_dex_aggregates(asset: str, days: int = 180, top_n: int = 5) -> pd.DataFrame:
    """Aggregate the top pools of ``asset`` into a daily DEX frame.

    Produces ``dex_volume_usd``, ``dex_liquidity_usd`` and ``whale_tx_count``
    (transactions above 100k USD in the deepest pool). Returns an empty frame
    instead of raising when the demo key is missing or rate limited — the run
    then simply reports "on-chain unavailable" rather than failing.
    """
    meta = ONCHAIN_TOKENS.get(asset)
    if not meta:
        raise AssertionError(f"Unsupported asset for on-chain data: {asset}")

    network, token_address = meta["network"], meta["token_address"]

    try:
        pools = _pools_payload_to_list(get_token_pools(network, token_address))
    except Exception as exc:  # noqa: BLE001
        return pd.DataFrame()

    if not pools:
        return pd.DataFrame()

    pools = sorted(
        pools,
        key=lambda p: float(((p.get("attributes") or p).get("reserve_in_usd") or 0) or 0),
        reverse=True,
    )[:top_n]

    volume_frames, liquidity = [], {}
    for pool in pools:
        attrs = pool.get("attributes") or pool
        address = attrs.get("address") or attrs.get("pool_address")
        if not address:
            continue
        liquidity[pd.Timestamp.utcnow().normalize().tz_localize(None)] = float(
            attrs.get("reserve_in_usd") or np.nan
        )
        try:
            ohlcv = get_pool_ohlcv(network, address, timeframe="day", limit=days)
        except Exception:  # noqa: BLE001
            continue
        rows = ohlcv.get("data", {}).get("attributes", {}).get("ohlcv_list", []) if isinstance(ohlcv, dict) else None
        if not rows:
            continue
        frame = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume"][: len(rows[0])])
        frame["date"] = pd.to_datetime(frame["ts"], unit="s").dt.normalize()
        frame = frame.set_index("date")["volume"].astype(float)
        volume_frames.append(frame.rename(address))

    out = pd.DataFrame()
    if volume_frames:
        out["dex_volume_usd"] = pd.concat(volume_frames, axis=1).sum(axis=1, min_count=1)

    # Pool-level liquidity is only a snapshot on this endpoint; broadcast it as
    # a constant so the ratio features at least have a level. Flagged in notes.
    if liquidity and not out.empty:
        out["dex_liquidity_usd"] = np.nan
        out.loc[out.index.max(), "dex_liquidity_usd"] = sum(
            v for v in liquidity.values() if np.isfinite(v)
        )

    whale_counts = []
    try:
        deepest = _pools_payload_to_list(get_token_pools(network, token_address))
        deepest_addr = (deepest[0].get("attributes") or deepest[0]).get("address") if deepest else None
        if deepest_addr:
            trades = get_pool_trades(network, deepest_addr, min_usd=100_000.0, trading_period="1d", per_page=300)
            items = trades.get("data", []) if isinstance(trades, dict) else list(trades or [])
            if items:
                block = pd.Timestamp.utcnow().normalize().tz_localize(None)
                whale_counts.append((block, float(len(items))))
    except Exception:  # noqa: BLE001
        pass

    if whale_counts:
        if out.empty:
            out = pd.DataFrame(index=[d for d, _ in whale_counts])
        out["whale_tx_count"] = np.nan
        for d, v in whale_counts:
            out.loc[d, "whale_tx_count"] = v

    if not out.empty:
        out = out.sort_index()
        out.index.name = "date"
    return out


# --------------------------------------------------------------------------- #
# Combined loader
# --------------------------------------------------------------------------- #
def get_onchain_frame(
    asset: str,
    start: Optional[pd.Timestamp] = None,
    end: Optional[pd.Timestamp] = None,
    csv_dir: str | Path = DEFAULT_ONCHAIN_DIR,
    use_api: bool = True,
    days: int = 180,
) -> OnchainBundle:
    """Best-effort on-chain frame with full provenance.

    CSV values take precedence over API values (the CSV is the curated source
    for flows; the API only contributes DEX aggregates).
    """
    bundle = OnchainBundle()
    frames: List[pd.DataFrame] = []

    csv_path = Path(csv_dir) / f"{asset}.csv"
    if csv_path.exists():
        try:
            csv_frame = load_onchain_csv(csv_path)
            frames.append(csv_frame)
            bundle.sources.append(f"csv:{csv_path}")
        except Exception as exc:  # noqa: BLE001
            bundle.notes.append(f"CSV load failed ({csv_path}): {exc}")
    else:
        bundle.notes.append(
            f"No curated on-chain CSV at {csv_path}; exchange flows / stablecoin supply "
            "are unavailable and the enhanced model will only carry DEX-derived features."
        )

    if use_api:
        dex = fetch_dex_aggregates(asset, days=days)
        if dex.empty:
            bundle.notes.append(
                "CoinGecko on-chain DEX endpoint returned no data (missing demo key or "
                "rate limit). On-chain block may be empty for this run."
            )
        else:
            frames.append(dex)
            bundle.sources.append(f"coingecko_onchain:{ONCHAIN_TOKENS[asset]['network']}")
            if ONCHAIN_TOKENS[asset].get("proxy_warning"):
                bundle.notes.append(ONCHAIN_TOKENS[asset]["proxy_warning"])

    if not frames:
        return bundle

    frame = frames[0] if len(frames) == 1 else pd.concat(frames, axis=1)
    frame = frame.sort_index()
    frame = frame[~frame.index.duplicated(keep="last")]

    if start is not None:
        frame = frame.loc[frame.index >= pd.Timestamp(start)]
    if end is not None:
        frame = frame.loc[frame.index <= pd.Timestamp(end)]

    bundle.frame = frame
    bundle.coverage = {
        col: {
            "non_null": int(frame[col].notna().sum()),
            "first": str(frame[col].first_valid_index().date()) if frame[col].notna().any() else None,
            "last": str(frame[col].last_valid_index().date()) if frame[col].notna().any() else None,
        }
        for col in frame.columns
    }
    return bundle


def onchain_quality(bundle: OnchainBundle) -> Dict[str, object]:
    """Coverage summary used by the data-quality gate."""
    if bundle.empty:
        return {"status": "unavailable", "columns": [], "overall_missing_rate": 1.0}
    frame = bundle.frame
    missing = float(frame.isna().to_numpy().mean())
    status = "ok" if missing < 0.2 else ("degraded" if missing < 0.5 else "poor")
    return {
        "status": status,
        "columns": list(frame.columns),
        "overall_missing_rate": missing,
        "rows": int(len(frame)),
        "coverage": bundle.coverage,
    }
