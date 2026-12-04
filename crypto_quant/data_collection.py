from __future__ import annotations

import os
import pandas as pd
import json
try:
  from coingecko_sdk import Coingecko
except ImportError:  # Binance 5m research does not require the CoinGecko SDK.
  Coingecko = None

client = None if Coingecko is None else Coingecko(
  demo_api_key=os.getenv('COINGECKO_API_KEY'),
  environment="demo",
)

# This file uses a CoinGecko's SDK, using the demo/keyless API 
# For more information about the endpoints, visit https://docs.coingecko.com/demo/reference/endpoint-overview

# ========================== Macro & Structural Features ======================== #

def get_market_chart_info(currency: str, vs_currency: str):
  '''Return the market data of a cryptocurrency compared to a traditional currency of the past 2 weeks, with an hourly interval.
  Return in JSON format, with 'prices', 'market_caps', and 'total_volumes' as keys. The values are an array of unix timestamp-value pairs.'''

  assert currency == "bitcoin" or currency == "ethereum" or currency == "solana", "Cryptocurrency must be BTC, ETH or SOL!"
  assert vs_currency == "hkd" or vs_currency == "usd", "vs_currency must be either HKD or USD!"
  try:
    #  Use this data to construct:
    #  • Logarithmic returns matrices
    #  • Exponentially Weighted Moving Averages (EWMA) for volatility forecasting
    #  • Rolling asset-to-asset correlations (e.g., SOL/ETH relative beta divergence)
    market_chart_data = client.coins.market_chart.get(
      currency,
      vs_currency=vs_currency,
      interval="hourly",
      days="14",
    )
    return market_chart_data
  except Exception as e:
    print(e)

def get_coin_market_data(vs_currency: str) -> list:
  '''Return market info for Bitcoin, Ethereum and Solana. Returns a list. 
  For more details, visit https://docs.coingecko.com/reference/coins-markets.'''

  assert vs_currency == "hkd" or vs_currency == "usd", "vs_currency must be either HKD or USD!"
  try:
    market_data  = client.coins.markets.get(
      symbols = ['btc', 'eth', 'sol'],
      vs_currency="usd",
    )
    market_data_dicts = [data.model_dump() for data in market_data]
    return market_data_dicts
  except Exception as e:
    print(e)

def get_global_market_info() -> dict:
  '''Return the global market data of all cryptocurrencies. 
  Return in Python dict, with "market_cap_percentage", "market_cap_change_percentage_24h_usd", 
  "volume_change_percentage_24h_usd", "fear_and_greed_index" as keys.'''

  try:
    global_market_data = client.global_.get().model_dump_json(indent=2)
    global_market_data = json.loads(global_market_data)
    global_market_data = global_market_data["data"]
    columns_to_get = [
      "market_cap_percentage",
      "market_cap_change_percentage_24h_usd", 
      "volume_change_percentage_24h_usd", 
      "fear_and_greed_index"
    ]
    return {key: global_market_data[key] for key in columns_to_get if key in global_market_data}
  except Exception as e:
    print(e)

def get_coin_ohlc(currency: str, vs_currency: str):
  '''Return the ohlc data of a cryptocurrency compared to a traditional currency of the last 10 days.
  Return in list format with UNIX timestamp-values (Open, High, Low, Close) pairs.'''

  assert currency == "bitcoin" or currency == "ethereum" or currency == "solana", "Cryptocurrency must be BTC, ETH or SOL!"
  assert vs_currency == "hkd" or vs_currency == "usd", "vs_currency must be either HKD or USD!"
  try:
    crypto_ohlc_data = client.coins.ohlc.get(
      currency,
      vs_currency=vs_currency,
      days=7,
      precision=3
    )
    return crypto_ohlc_data
  except Exception as e:
    print(e)

def get_ohlc_by_pool_address(network: str, pool_address:str = "0x06da0fd433c1a5d7a4faa01111c044910a184553"):
  '''get the OHLCV chart (Open, High, Low, Close, Volume) 
  of a pool based on the provided pool address on a network'''
  
  try: 
    pool_ohlc = client.onchain.networks.pools.ohlcv.get_timeframe(
      "hour",
      network=network,
      pool_address=pool_address,
    )
    return pool_ohlc
  except Exception as e:
    print(e)

# ========================== Onchain Features ======================== #
# TODO: Add Onchain API Wrapper functions. Visit https://docs.coingecko.com/demo/reference/search-pools for reference.

# =========================================================================== #
# Binance public klines for the 5-minute study (no API key required).
# Self-contained extension so it works alongside the data team's SDK module.
# =========================================================================== #
import hashlib as _hashlib
import pickle as _pickle
import time as _time
from pathlib import Path as _Path
from typing import Any as _Any, Dict as _Dict, List as _List, Optional as _Optional, Tuple as _Tuple

# Aliases used by the extracted code below.
hashlib, pickle, time = _hashlib, _pickle, _time
Path, Dict, List, Optional, Tuple = _Path, _Dict, _List, _Optional, _Tuple
_CACHE_DIR = _Path(os.getenv('CRYPTO_QUANT_CACHE', str(_Path(__file__).resolve().parents[1] / '.cache' / 'coingecko')))
Any = _Any

class DiskCache:
    """Tiny pickle cache keyed by function name + arguments.

    Keeps research runs reproducible and protects the (very low) demo rate limit
    when the dashboard and the agent hit the same endpoints.
    """

    def __init__(self, cache_dir: Path | str = _CACHE_DIR, ttl_seconds: int = 3600) -> None:
        self.cache_dir = Path(cache_dir)
        self.ttl_seconds = ttl_seconds

    def _path(self, key: str) -> Path:
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:32]
        return self.cache_dir / f"{digest}.pkl"

    def get(self, key: str) -> Optional[Any]:
        path = self._path(key)
        if not path.exists():
            return None
        if self.ttl_seconds and (time.time() - path.stat().st_mtime) > self.ttl_seconds:
            return None
        try:
            with path.open("rb") as fh:
                return pickle.load(fh)
        except Exception:  # corrupted cache should never break a run
            return None

    def set(self, key: str, value: Any) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        with self._path(key).open("wb") as fh:
            pickle.dump(value, fh)



BINANCE_SYMBOLS: Dict[str, str] = {
    "bitcoin": "BTCUSDT",
    "ethereum": "ETHUSDT",
    "solana": "SOLUSDT",
}

BINANCE_KLINES_URLS: Tuple[str, ...] = (
    "https://data-api.binance.vision/api/v3/klines",  # public data mirror, usually reachable
    "https://api.binance.com/api/v3/klines",
)


#: Milliseconds per bar for the intraday intervals we support. Binance accepts
#: 1m/3m/5m/15m/... here; only the intervals used by the study are listed.
_BAR_MS: Dict[str, int] = {
    "1m": 60_000,
    "3m": 180_000,
    "5m": 300_000,
    "15m": 900_000,
    "30m": 1_800_000,
    "1h": 3_600_000,
    "1d": 86_400_000,
}


def get_binance_klines(
    asset: str,
    interval: str = "1d",
    limit: int = 1000,
    use_cache: bool = True,
    max_bars: int = 20000,
) -> pd.DataFrame:
    """OHLCV from Binance public klines at *any* supported interval (no API key).

    Returns a frame indexed by UTC bar-open time with ``prices`` (close),
    ``open``, ``high``, ``low``, ``total_volumes`` (quote-asset volume) and
    ``n_trades``. ``limit`` is the number of bars to return; the public endpoint
    serves at most 1000 per request, so longer histories are fetched by paging
    backwards with ``startTime``. ``max_bars`` caps the total to keep the number
    of requests (and the resulting panel) bounded — for 5m bars 12000 is ~42 days.

    Raises ``RuntimeError`` with a clear message when the endpoint is unreachable
    (some regions block it) so the caller can fall back or run offline from CSV.
    """
    if asset not in BINANCE_SYMBOLS:
        raise AssertionError(f"Unsupported asset {asset!r}; expected one of {tuple(BINANCE_SYMBOLS)}")
    if interval not in _BAR_MS:
        raise ValueError(
            f"Unsupported interval {interval!r}; expected one of {tuple(_BAR_MS)}"
        )
    limit = max(1, min(int(limit), max_bars))

    import requests  # local import: only needed for this path

    symbol = BINANCE_SYMBOLS[asset]
    bar_ms = _BAR_MS[interval]
    cache = DiskCache(ttl_seconds=3600) if use_cache else None
    key = f"binance_klines:{symbol}:{interval}:{limit}"
    if cache is not None:
        hit = cache.get(key)
        if hit is not None:
            return hit

    end_ms = int(pd.Timestamp.now(tz="UTC").timestamp() * 1000)
    rows: List[list] = []
    # Page backwards from ``end_ms`` until we have ``limit`` bars or the
    # endpoint stops returning data. Each request asks for at most 1000 bars.
    cursor_end = end_ms
    working_url: Optional[str] = None
    while len(rows) < limit:
        # Stay below the endpoint's maximum page size. Smaller time ranges are
        # friendlier to public-provider limits and make a throttled page cheap
        # to retry instead of restarting the full history request.
        batch_size = min(500, limit - len(rows))
        # startTime = cursor_end - (batch_size bars), so the batch ends at cursor_end.
        start_ms = cursor_end - batch_size * bar_ms
        params = {
            "symbol": symbol,
            "interval": interval,
            "startTime": start_ms,
            "limit": batch_size,
        }
        batch: List[list] = []
        last_error: Optional[Exception] = None
        for url in ([working_url] if working_url else list(BINANCE_KLINES_URLS)):
            for attempt in range(4):
                try:
                    response = requests.get(url, params=params, timeout=20)
                    if response.status_code in {418, 429} or 500 <= response.status_code < 600:
                        retry_after = response.headers.get("Retry-After")
                        delay = float(retry_after) if retry_after else min(8.0, 2.0**attempt)
                        if attempt < 3:
                            time.sleep(delay)
                            continue
                    response.raise_for_status()
                    batch = response.json()
                    working_url = url
                    break
                except Exception as exc:  # noqa: BLE001
                    last_error = exc
                    status = getattr(getattr(exc, "response", None), "status_code", None)
                    transient = status in {418, 429} or (status is not None and status >= 500)
                    if transient and attempt < 3:
                        time.sleep(min(8.0, 2.0**attempt))
                        continue
                    break
            if batch:
                break
        if not batch:
            if not rows:
                raise RuntimeError(
                    f"Binance klines request failed for {symbol} ({interval}): {last_error}. "
                    "Fall back to CoinGecko (daily only) or run offline from CSV."
                )
            break
        # Binance returns rows in ascending time order; keep only those at/before
        # cursor_end and prepend older batches in chronological order.
        batch = [r for r in batch if int(r[0]) <= cursor_end]
        rows = batch + rows
        cursor_end = int(batch[0][0]) - bar_ms
        if len(batch) < batch_size:
            break

    if not rows:
        raise RuntimeError(f"No klines returned for {symbol} ({interval}).")

    frame = pd.DataFrame(
        rows,
        columns=[
            "open_time", "open", "high", "low", "close", "volume",
            "close_time", "quote_volume", "n_trades", "taker_base", "taker_quote", "ignore",
        ],
    )
    ts = pd.to_datetime(frame["open_time"], unit="ms", utc=True).dt.tz_convert(None)
    if interval == "1d":
        ts = ts.dt.normalize()
    else:
        # Snap intraday opens to the exact bar boundary so features line up even
        # if a source returns slightly off-grid timestamps. pandas .floor takes
        # a single freq string (e.g. "5min"), not a positional minute count.
        minutes = _BAR_MS[interval] // 60_000
        ts = ts.dt.floor(f"{minutes}min")
    frame = frame.set_index(ts)
    frame.index.name = "date"
    out = pd.DataFrame(
        {
            "prices": frame["close"].astype(float),
            "open": frame["open"].astype(float),
            "high": frame["high"].astype(float),
            "low": frame["low"].astype(float),
            "total_volumes": frame["quote_volume"].astype(float),
            "n_trades": frame["n_trades"].astype(float),
        }
    ).sort_index()
    out = out[~out.index.duplicated(keep="last")]
    out.attrs["source"] = f"binance:{symbol}:{interval}"

    if cache is not None:
        cache.set(key, out)
    return out


def get_binance_daily_klines(
    asset: str,
    lookback_days: int = 1500,
    use_cache: bool = True,
) -> pd.DataFrame:
    """Daily OHLCV from Binance public klines (no API key required).

    Backwards-compatible wrapper around :func:`get_binance_klines` with
    ``interval="1d"``. ``lookback_days`` is converted to a bar count.
    """
    return get_binance_klines(
        asset, interval="1d", limit=lookback_days, use_cache=use_cache
    )


def get_binance_5m_klines(
    asset: str,
    limit: int = 12000,
    use_cache: bool = True,
) -> pd.DataFrame:
    """5-minute OHLCV from Binance public klines (no API key required).

    ``limit`` is the number of 5-minute bars (default 12000 ≈ 41.7 days of
    history). The longer default gives daily on-chain rolling features enough
    warm-up before the chronological out-of-sample test.
    """
    return get_binance_klines(
        asset, interval="5m", limit=limit, use_cache=use_cache
    )



def get_research_5m_frame(
    asset: str,
    limit: int = 12000,
    use_cache: bool = True,
) -> pd.DataFrame:
    """5-minute market frame for the short-horizon (next-bar) study.

    Target is the *next* 5-minute bar's return (``horizon=1`` on a 5m frame),
    so the frame is indexed by 5-minute UTC timestamps. CoinGecko's demo tier
    does not serve 5m candles; this entry point therefore always uses Binance's
    public klines and raises if the endpoint is unreachable — callers who need
    an offline fallback should pass their own frame to the research functions.
    """
    frame = get_binance_5m_klines(asset, limit=limit, use_cache=use_cache)
    frame.attrs["source"] = "binance_5m_klines"
    return frame
