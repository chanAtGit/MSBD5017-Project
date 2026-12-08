from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Protocol
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd

from crypto_quant.onchain import OnchainBundle, get_onchain_frame


class MarketDataProvider(Protocol):
    def fetch_market_data(self, asset: str, prediction_timestamp: Optional[str] = None) -> pd.DataFrame:
        """Return chronological market bars indexed by timestamp.

        Required column: prices
        Optional columns: market_caps, total_volumes, open, high, low, n_trades
        """
        ...


class OnchainDataProvider(Protocol):
    def fetch_onchain_data(self, asset: str, prediction_timestamp: Optional[str] = None) -> OnchainBundle:
        ...


ASSET_ALIASES = {
    "btc": "bitcoin",
    "bitcoin": "bitcoin",
    "eth": "ethereum",
    "ethereum": "ethereum",
    "sol": "solana",
    "solana": "solana",
}


def canonical_asset(asset: str) -> str:
    key = asset.strip().lower()
    if key not in ASSET_ALIASES:
        raise ValueError(f"Unsupported asset {asset!r}; use BTC/ETH/SOL or bitcoin/ethereum/solana")
    return ASSET_ALIASES[key]


@dataclass
class BinanceFiveMinuteMarketDataProvider:
    """Fetch the Quant team's five-minute Binance research frame.

    The returned frame contains chronological 5m OHLCV bars. With the Quant
    default ``horizon=1``, the prediction target is the next five-minute bar's
    return, not a one-day return.
    """

    limit: int = 12000
    use_cache: bool = True

    def fetch_market_data(self, asset: str, prediction_timestamp: Optional[str] = None) -> pd.DataFrame:
        from crypto_quant.data_collection import get_research_5m_frame

        asset = canonical_asset(asset)
        frame = get_research_5m_frame(asset, limit=self.limit, use_cache=self.use_cache)
        frame = normalise_market_frame(frame, prediction_timestamp=prediction_timestamp)
        if len(frame) > 1:
            spacing = frame.index.to_series().diff().dropna().median()
            if spacing != pd.Timedelta(minutes=5):
                raise ValueError(f"Expected 5-minute market bars, got median spacing {spacing}")
        frame.attrs["market_source"] = "binance_5m_klines"
        frame.attrs["bar_frequency"] = "5min"
        frame.attrs["data_notes"] = [
            f"Fetched {len(frame)} chronological five-minute bars from Binance public klines."
        ]
        return frame


def _coingecko_request(endpoint: str, params: dict[str, Any]) -> Any:
    key = os.getenv("COINGECKO_API_KEY", "").strip()
    if not key:
        raise RuntimeError("COINGECKO_API_KEY is empty. Add it to the project-root .env file.")
    query = urlencode(params)
    request = Request(
        f"https://api.coingecko.com/api/v3{endpoint}?{query}",
        headers={
            "accept": "application/json",
            "x-cg-demo-api-key": key,
            "user-agent": "HKUST-MSBD5017-Trade2-Research-Agent/2.0",
        },
        method="GET",
    )
    try:
        with urlopen(request, timeout=30) as response:
            return json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        detail = ""
        try:
            body = json.loads(exc.read().decode("utf-8"))
            detail = str(body.get("error", body.get("status", {}).get("error_message", "")))
        except Exception:
            pass
        hint = {401: "invalid Demo key", 403: "endpoint unavailable on this plan", 429: "rate limit reached"}.get(
            exc.code, "request rejected"
        )
        raise RuntimeError(f"CoinGecko HTTP {exc.code}: {hint}{': ' + detail if detail else ''}") from None
    except URLError as exc:
        raise RuntimeError(f"Network error contacting CoinGecko: {exc.reason}") from None


def _market_chart_to_daily(payload: dict[str, Any]) -> pd.DataFrame:
    prices = payload.get("prices") or []
    if not prices:
        raise ValueError("CoinGecko returned no price observations")
    frame = pd.DataFrame(prices, columns=["timestamp_ms", "prices"])
    for key in ("market_caps", "total_volumes"):
        rows = payload.get(key) or []
        if rows:
            frame = frame.merge(pd.DataFrame(rows, columns=["timestamp_ms", key]), on="timestamp_ms", how="left")
    frame["date"] = (
        pd.to_datetime(frame["timestamp_ms"], unit="ms", utc=True)
        .dt.tz_convert(None)
        .dt.normalize()
    )
    frame = (
        frame.drop(columns=["timestamp_ms"])
        .sort_values("date")
        .drop_duplicates(subset="date", keep="last")
        .set_index("date")
    )
    frame = frame.apply(pd.to_numeric, errors="coerce")
    frame = frame.replace([float("inf"), float("-inf")], pd.NA).dropna(subset=["prices"])
    if (frame["prices"] <= 0).any():
        raise ValueError("CoinGecko returned non-positive prices")
    return frame


@dataclass
class CoinGeckoMarketDataProvider:
    """Live CoinGecko Demo provider with a local CSV cache.

    The API key is read from ``COINGECKO_API_KEY`` and is never written to disk.
    On a transient API/network failure, an existing cache can be used instead.
    """

    days: int = 365
    cache_dir: str | Path = "data/raw/coingecko"
    allow_cache_fallback: bool = True

    def fetch_market_data(self, asset: str, prediction_timestamp: Optional[str] = None) -> pd.DataFrame:
        asset = canonical_asset(asset)
        cache_dir = Path(self.cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = cache_dir / f"{asset}_daily_{self.days}d.csv"
        notes: list[str] = []
        try:
            payload = _coingecko_request(
                f"/coins/{asset}/market_chart",
                {"vs_currency": "usd", "days": str(self.days), "precision": "full"},
            )
            frame = _market_chart_to_daily(payload)
            frame.to_csv(cache_path, index_label="date")
            source = "coingecko_demo_market_chart"
        except Exception as exc:
            if not self.allow_cache_fallback or not cache_path.exists():
                raise
            frame = pd.read_csv(cache_path)
            frame = normalise_daily_market_frame(frame)
            source = "coingecko_cached_csv"
            notes.append(f"Live CoinGecko fetch failed; used cache: {exc}")

        frame = normalise_daily_market_frame(frame, prediction_timestamp=prediction_timestamp)
        frame.attrs["market_source"] = source
        frame.attrs["data_notes"] = notes
        frame.attrs["cache_path"] = str(cache_path)
        return frame


@dataclass
class CsvMarketDataProvider:
    """Stable adapter for teammate-produced market CSV/Parquet files."""

    path_template: str

    def fetch_market_data(self, asset: str, prediction_timestamp: Optional[str] = None) -> pd.DataFrame:
        asset = canonical_asset(asset)
        path = Path(self.path_template.format(asset=asset))
        if not path.exists():
            raise FileNotFoundError(f"Market data file not found: {path}")
        if path.suffix.lower() == ".parquet":
            df = pd.read_parquet(path)
        else:
            df = pd.read_csv(path)
        frame = normalise_market_frame(df, prediction_timestamp=prediction_timestamp)
        frame.attrs["market_source"] = "local_csv_or_parquet"
        frame.attrs["data_notes"] = [f"Loaded from {path}"]
        return frame


@dataclass
class EmptyOnchainProvider:
    """Safe fallback that never fabricates on-chain observations."""

    note: str = "on-chain provider not connected yet"

    def fetch_onchain_data(self, asset: str, prediction_timestamp: Optional[str] = None) -> OnchainBundle:
        return OnchainBundle(notes=[self.note])


@dataclass
class BestEffortOnchainProvider:
    """Use curated CSVs plus CoinGecko DEX data when available.

    Missing/rate-limited on-chain data degrades to the market-only baseline; it
    never fabricates values. Curated CSVs are expected at ``data/onchain/<asset>.csv``.
    """

    csv_dir: str | Path = "data/onchain"
    use_api: bool = True
    days: int = 365

    def fetch_onchain_data(self, asset: str, prediction_timestamp: Optional[str] = None) -> OnchainBundle:
        asset = canonical_asset(asset)
        end = pd.Timestamp(prediction_timestamp) if prediction_timestamp else None
        return get_onchain_frame(
            asset,
            end=end,
            csv_dir=self.csv_dir,
            use_api=self.use_api,
            days=self.days,
        )


def normalise_market_frame(df: pd.DataFrame, prediction_timestamp: Optional[str] = None) -> pd.DataFrame:
    frame = df.copy()

    if not isinstance(frame.index, pd.DatetimeIndex):
        date_col = next(
            (c for c in frame.columns if c.lower() in {"date", "timestamp", "time", "datetime"}),
            None,
        )
        if date_col is None:
            raise ValueError("Market frame must have a DatetimeIndex or date/timestamp column")
        frame[date_col] = pd.to_datetime(frame[date_col], utc=True, errors="coerce").dt.tz_convert(None)
        frame = frame.set_index(date_col)
    else:
        idx = pd.to_datetime(frame.index, utc=True, errors="coerce")
        frame.index = idx.tz_convert(None)

    rename = {"price": "prices", "market_cap": "market_caps", "volume": "total_volumes"}
    frame = frame.rename(columns={k: v for k, v in rename.items() if k in frame.columns and v not in frame.columns})

    if "prices" not in frame.columns:
        raise ValueError("Market frame requires a 'prices' column")

    keep = [
        c for c in ["prices", "market_caps", "total_volumes", "open", "high", "low", "n_trades"]
        if c in frame.columns
    ]
    frame = frame[keep].sort_index()
    frame = frame[~frame.index.duplicated(keep="last")]
    frame = frame.apply(pd.to_numeric, errors="coerce")
    frame = frame.replace([float("inf"), float("-inf")], pd.NA).dropna(subset=["prices"])

    if prediction_timestamp:
        cutoff = pd.Timestamp(prediction_timestamp)
        if cutoff.tzinfo is not None:
            cutoff = cutoff.tz_convert(None)
        frame = frame.loc[frame.index <= cutoff]

    return frame


def normalise_daily_market_frame(df: pd.DataFrame, prediction_timestamp: Optional[str] = None) -> pd.DataFrame:
    """Backward-compatible alias for older daily-data callers."""
    return normalise_market_frame(df, prediction_timestamp=prediction_timestamp)
