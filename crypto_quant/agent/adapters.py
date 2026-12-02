from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Protocol

import pandas as pd

from crypto_quant.onchain import OnchainBundle


class MarketDataProvider(Protocol):
    def fetch_market_data(self, asset: str, prediction_timestamp: Optional[str] = None) -> pd.DataFrame:
        """Return DAILY market data indexed by date.

        Required column: prices
        Optional columns: market_caps, total_volumes, high, low
        """
        ...


class OnchainDataProvider(Protocol):
    def fetch_onchain_data(self, asset: str, prediction_timestamp: Optional[str] = None) -> OnchainBundle:
        ...


@dataclass
class CsvMarketDataProvider:
    """Stable integration adapter for teammate-produced daily CSV/Parquet files.

    Expected columns include a date/timestamp column and ``prices``. The adapter
    intentionally validates the contract rather than guessing from arbitrary raw
    API payloads.
    """

    path_template: str

    def fetch_market_data(self, asset: str, prediction_timestamp: Optional[str] = None) -> pd.DataFrame:
        path = Path(self.path_template.format(asset=asset))
        if not path.exists():
            raise FileNotFoundError(f"Market data file not found: {path}")
        if path.suffix.lower() == ".parquet":
            df = pd.read_parquet(path)
        else:
            df = pd.read_csv(path)
        return normalise_daily_market_frame(df, prediction_timestamp=prediction_timestamp)


@dataclass
class EmptyOnchainProvider:
    """Temporary adapter until the real on-chain data provider is merged.

    This does NOT fake on-chain data. The quant module will transparently run the
    price-only baseline and mark the incremental-value question as unavailable.
    """

    note: str = "on-chain provider not connected yet"

    def fetch_onchain_data(self, asset: str, prediction_timestamp: Optional[str] = None) -> OnchainBundle:
        return OnchainBundle(notes=[self.note])


def normalise_daily_market_frame(df: pd.DataFrame, prediction_timestamp: Optional[str] = None) -> pd.DataFrame:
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
        frame.index = pd.to_datetime(frame.index, utc=True).tz_convert(None)

    rename = {
        "price": "prices",
        "market_cap": "market_caps",
        "volume": "total_volumes",
    }
    frame = frame.rename(columns={k: v for k, v in rename.items() if k in frame.columns and v not in frame.columns})

    if "prices" not in frame.columns:
        raise ValueError("Market frame requires a 'prices' column")

    keep = [c for c in ["prices", "market_caps", "total_volumes", "high", "low"] if c in frame.columns]
    frame = frame[keep].sort_index()
    frame = frame[~frame.index.duplicated(keep="last")]

    if prediction_timestamp:
        cutoff = pd.Timestamp(prediction_timestamp)
        if cutoff.tzinfo is not None:
            cutoff = cutoff.tz_convert(None)
        frame = frame.loc[frame.index <= cutoff]

    return frame
