"""Pre-processing: raw CoinGecko payload -> leakage-free daily research frame.

Two important fixes relative to the original dashboard version
--------------------------------------------------------------
1. **Centred Savitzky-Golay smoothing leaks the future.**
   ``scipy.signal.savgol_filter`` evaluates the fitted polynomial at the *centre*
   of a symmetric window, so ``smoothed[t]`` depends on prices up to
   ``t + window_length // 2``. On a next-bar (5-minute) target that is direct
   look-ahead bias. :func:`smooth_data_causal` keeps the same polynomial fit but
   evaluates it at the *right edge* of a trailing window, so ``smoothed[t]`` only
   uses information available at ``t``. ``smooth_data`` is retained unchanged for
   chart display.
2. **EWMA volatility was computed on a forward return.**
   The original pipeline built ``5_day_log_return`` (a *future* quantity) and then
   took its EWMA standard deviation as the risk feature. Any model using it would
   be reading the answer. Here volatility / trend are built from strictly lagged
   past returns.

The module also resamples the hourly market chart to a UTC daily grid for the
legacy daily study. For the 5-minute study the frame is already a 5m bar grid
and is aligned as-is; the target is the next bar's return on that grid.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
from numpy.polynomial import polynomial as npp
from scipy.signal import savgol_filter

from .data_collection import get_market_chart_info

EPS = 1e-12


# --------------------------------------------------------------------------- #
# Smoothing
# --------------------------------------------------------------------------- #
def smooth_data(data, window_length: int = 12, polyorder: int = 2):
    """Centred Savitzky-Golay smoothing — **display only**.

    ``out[t]`` uses ``data[t - L//2 : t + L//2]``, i.e. future points. Never feed
    this into a model that predicts forward returns.
    """
    if len(data) < window_length:
        raise ValueError("Data length must be greater than window length.")
    return savgol_filter(data, window_length=window_length, polyorder=polyorder)


def _savgol_edge_weights(window_length: int, polyorder: int) -> np.ndarray:
    """Weights ``w`` such that ``w @ y_window`` is the SG fit evaluated at ``t``.

    Fitting ``p(x) = sum_k c_k x^k`` on ``x = 0..L-1`` gives ``c = pinv(V) @ y``
    with ``V`` the Vandermonde matrix. Evaluating at the right edge ``x = L-1``
    gives ``p(L-1) = V[L-1] @ pinv(V) @ y``, so ``w = pinv(V).T @ V[L-1]``.
    """
    if polyorder >= window_length:
        raise ValueError("polyorder must be smaller than window_length")
    x = np.arange(window_length, dtype=float)
    vander = npp.polyvander(x, polyorder)          # (L, order+1)
    pinv = np.linalg.pinv(vander)                  # (order+1, L)
    return pinv.T @ vander[-1]                     # (L,)


def smooth_data_causal(
    series,
    window_length: int = 12,
    polyorder: int = 2,
    min_periods: Optional[int] = None,
) -> pd.Series:
    """Causal Savitzky-Golay smoother (trailing window, right-edge evaluation).

    For every ``t`` the polynomial is fitted on ``series[t-L+1 : t]`` and
    evaluated at ``t``, therefore the output at ``t`` only depends on data up to
    and including ``t``. The first ``L-1`` outputs are ``NaN`` (warm-up) unless
    ``min_periods`` is set, in which case shorter trailing windows are used.
    """
    values = pd.Series(series).astype(float)
    n = len(values)
    if n < window_length:
        return values.copy()

    weights = _savgol_edge_weights(window_length, polyorder)
    padded = np.concatenate([np.full(window_length - 1, np.nan), values.to_numpy()])
    windows = np.lib.stride_tricks.sliding_window_view(padded, window_length)
    smoothed = windows @ weights                       # aligned with t = 0..n-1

    out = pd.Series(smoothed, index=values.index, name=getattr(series, "name", None))

    if min_periods is not None:
        # Shorten the window during warm-up so early observations survive.
        warm = np.arange(min(window_length - 1, n))
        for t in warm:
            if t + 1 >= min_periods:
                lo = max(0, t - window_length + 1)
                seg = values.iloc[lo : t + 1].to_numpy()
                w = _savgol_edge_weights(len(seg), min(polyorder, len(seg) - 1))
                out.iloc[t] = float(seg @ w)
    return out


# --------------------------------------------------------------------------- #
# Raw market chart -> DataFrame
# --------------------------------------------------------------------------- #
def _as_pairs(payload) -> list:
    """Accept both the SDK object and the plain dict produced by the cache."""
    if isinstance(payload, dict):
        return payload.get("prices", [])
    return payload


def get_market_chart_df(
    selected_crypto: str,
    vs_currency: str = "hkd",
    days: int | str = 14,
    interval: Optional[str] = "hourly",
) -> pd.DataFrame:
    """Market chart payload -> DataFrame indexed by UTC timestamp.

    Columns: ``prices``, ``market_caps``, ``total_volumes``.
    """
    payload = get_market_chart_info(selected_crypto, vs_currency, days=days, interval=interval)

    def _frame(key: str, name: str) -> pd.DataFrame:
        rows = payload[key] if isinstance(payload, dict) else getattr(payload, key)
        return pd.DataFrame(rows, columns=["timestamp", name]).set_index("timestamp")

    prices_df = _frame("prices", "prices")
    caps_df = _frame("market_caps", "market_caps")
    vols_df = _frame("total_volumes", "total_volumes")

    df = prices_df.join([caps_df, vols_df], how="outer")
    df.index = pd.to_datetime(df.index, unit="ms", utc=True).tz_convert(None)
    df.index.name = "timestamp"
    return df.sort_index()


def to_daily(df: pd.DataFrame, how: str = "last") -> pd.DataFrame:
    """Resample an intraday frame to a UTC daily grid.

    * ``prices`` / ``market_caps`` use the **last** observation of the day
      (the daily close used to compute ``P_{t+5}/P_t - 1``).
    * ``total_volumes`` from CoinGecko is a rolling 24h figure, so summing it
      would double count. ``last`` (or ``mean``) is the correct aggregation.
    """
    if df.empty:
        return df
    agg = {col: how for col in df.columns}
    daily = df.resample("1D").agg(agg)
    # Days with no observation at all must stay missing (no silent ffill here).
    return daily.dropna(how="all")


def add_intraday_ohlc(daily: pd.DataFrame, intraday: pd.DataFrame) -> pd.DataFrame:
    """Attach daily open/high/low derived from the intraday grid (if available)."""
    if intraday.empty:
        return daily
    ohlc = intraday["prices"].resample("1D").agg(["first", "max", "min", "last"])
    ohlc.columns = ["open", "high", "low", "close"]
    out = daily.join(ohlc[["open", "high", "low"]], how="left")
    return out


# --------------------------------------------------------------------------- #
# Full pipeline (original TODO, now implemented)
# --------------------------------------------------------------------------- #
def get_dataframe_with_pipeline(
    selected_crypto: str,
    vs_currency: str = "usd",
    days: int | str = 365,
    interval: Optional[str] = None,
    horizon: int = 5,
) -> pd.DataFrame:
    """Raw prices -> causal denoising -> log returns -> EWMA -> forward target.

    The returned frame is daily and contains, for every timestamp ``t``:

    * ``prices`` (raw close) and ``prices_smoothed`` (causal SG)
    * ``market_caps``, ``total_volumes``
    * ``log_return_1d`` (past), ``ewma_trend_24h``, ``ewma_vol_24h``
    * ``target_forward_return`` = ``P_{t+h}/P_t - 1`` (the label)
    * ``target_forward_log_return`` = ``log(P_{t+h}/P_t)``

    All features use data up to ``t`` only; only the target looks forward.
    """
    intraday = get_market_chart_df(selected_crypto, vs_currency, days=days, interval=interval)
    daily = to_daily(intraday)
    daily = add_intraday_ohlc(daily, intraday)
    daily = daily.dropna(subset=["prices"])

    if len(daily) < horizon + 30:
        raise ValueError(
            f"Only {len(daily)} daily observations available; "
            "request a longer history (days=365 or 'max')."
        )

    # 1) causal denoising (no look-ahead)
    daily["prices_smoothed"] = smooth_data_causal(daily["prices"], window_length=7, polyorder=2)
    daily["market_caps_smoothed"] = smooth_data_causal(
        daily["market_caps"], window_length=7, polyorder=2
    )

    # 2) past-only log returns
    daily["log_return_1d"] = np.log(daily["prices"] / daily["prices"].shift(1))
    daily["log_return_1d_smoothed"] = np.log(
        daily["prices_smoothed"] / daily["prices_smoothed"].shift(1)
    )

    # 3) EWMA trend / volatility on *past* information only
    daily["ewma_trend_24h"] = daily["prices_smoothed"].ewm(span=24, adjust=False).mean()
    daily["ewma_vol_24h"] = daily["log_return_1d"].ewm(span=24, adjust=False).std()

    # 4) forward-looking label (never a feature)
    daily["target_forward_return"] = daily["prices"].shift(-horizon) / daily["prices"] - 1.0
    daily["target_forward_log_return"] = np.log(daily["prices"].shift(-horizon) / daily["prices"])

    daily.attrs["asset"] = selected_crypto
    daily.attrs["vs_currency"] = vs_currency
    daily.attrs["horizon"] = horizon
    return daily


if __name__ == "__main__":  # pragma: no cover - manual smoke test
    frame = get_dataframe_with_pipeline("ethereum", days=365)
    print(frame.tail())
