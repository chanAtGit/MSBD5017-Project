"""Signal generation, conviction scoring and a conservative strategy backtest.

Three outputs the project asks for (§1.4.4) live here:

* **directional signal** in ``{-1, 0, +1}`` — derived from the point forecast with
  a threshold, and the threshold is chosen on *validation* forecasts only.
* **conviction score** in ``[-1, +1]`` — a forecast expressed in units of its own
  expected horizon-bar dispersion, squashed with ``tanh``. It answers "how large is
  this forecast relative to normal noise?" rather than "is it positive?".
* **risk indicators** — realised vol, drawdown, exposure, turnover and the
  strategy statistics required by §1.3.4 (cumulative return, Sharpe, max
  drawdown, turnover, transaction costs).

The backtest is deliberately simple and overlapping: a signal raised at ``t`` is
held for ``horizon`` bars, so the position is the mean of the still-live
signals. It ignores funding, slippage beyond the flat bps charge, and market
impact — all of which is stated in the research record rather than hidden.
"""

from __future__ import annotations

from typing import Dict, Iterable, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

EPS = 1e-12


# --------------------------------------------------------------------------- #
# Signal & conviction
# --------------------------------------------------------------------------- #
def infer_signal(prediction: pd.Series, threshold: float = 0.0) -> pd.Series:
    """Map a return forecast to ``{-1, 0, +1}`` using an absolute threshold.

    The comparisons are strict. With ``>=`` / ``<=`` and ``threshold = 0`` a
    forecast of exactly zero satisfies both branches, and the short branch
    overwrites the long one — turning "no view" into a short position while
    ``np.sign(0) = 0`` elsewhere in the record says flat. Strict inequalities
    keep ``infer_signal`` consistent with the raw signal.
    """
    pred = pd.Series(prediction).astype(float)
    cut = abs(float(threshold))
    signal = pd.Series(0.0, index=pred.index)
    signal[pred > cut] = 1.0
    signal[pred < -cut] = -1.0
    signal[pred.isna()] = np.nan
    return signal


def conviction_score(
    prediction: pd.Series,
    daily_vol: pd.Series,
    horizon: int = 5,
    scale: float = 1.0,
) -> pd.Series:
    """Map a forecast to ``[-1, +1]`` in units of its own horizon-bar dispersion.

    ``conviction = tanh( pred / (scale * sigma_daily * sqrt(horizon)) )``

    where ``sigma_daily`` is the trailing annualised-free per-bar volatility
    (EWMA / realised, supplied by the caller). A forecast equal to one standard
    deviation of the horizon-bar move therefore scores ``tanh(1) = 0.76``; forecasts
    larger than ~2 sigma saturate near +/-1. This makes the score comparable
    across assets and across volatility regimes, which a raw predicted return
    is not.
    """
    pred = pd.Series(prediction).astype(float)
    vol = pd.Series(daily_vol).reindex(pred.index).astype(float)
    denom = scale * vol * np.sqrt(horizon)
    denom = denom.where(denom > EPS)
    score = np.tanh(pred / denom)
    return pd.Series(score, index=pred.index, name="conviction").clip(-1.0, 1.0)


def select_threshold(
    validation_prediction: pd.Series,
    validation_actual: pd.Series,
    grid: Sequence[float],
    horizon: int = 5,
    cost_bps: float = 10.0,
    annualisation: int = 365,
) -> Dict[str, object]:
    """Choose the signal threshold on validation data only.

    Objective: the Sharpe of the *per-signal* signed horizon-bar return, i.e. on the
    days where the model actually trades,

        ``sharpe = mean(s * y) / std(s * y) * sqrt(annualisation / horizon)``

    with ``s = signal``. A threshold that trades almost never is excluded
    (``coverage >= 5%``), otherwise "never trade" would trivially win on
    variance. The flat-threshold option (``theta = 0``) is always in the grid, so
    the data can also tell us that filtering does not help.
    """
    pred = pd.Series(validation_prediction, dtype=float)
    actual = pd.Series(validation_actual, dtype=float)
    if len(pred) != len(actual):
        actual = actual.reindex(pred.index)

    ann_factor = np.sqrt(max(annualisation, 1) / max(horizon, 1))
    cost = cost_bps / 1e4
    n = len(pred)

    # Candidate thresholds: the fixed absolute grid *plus* forecast-quantile
    # thresholds, so the rule is scale-free across assets and volatility regimes.
    # A 150bp filter is tight for BTC and loose for SOL; "trade only the top
    # quartile of |forecast|" adapts automatically.
    abs_pred = pred.abs().dropna()
    quantile_grid = []
    if len(abs_pred) > 20:
        quantile_grid = [float(abs_pred.quantile(q)) for q in (0.25, 0.50, 0.75)]
    candidates = sorted({float(t) for t in list(grid) + quantile_grid if np.isfinite(t) and t >= 0})

    min_signals = max(30, int(0.05 * n))

    rows: List[Dict[str, float]] = []
    for theta in candidates:
        signal = infer_signal(pred, theta)
        active = signal.abs() > 0
        coverage = float(active.mean()) if len(signal) else 0.0
        if active.any():
            pnl = (signal[active] * actual[active]).to_numpy()
            pnl = pnl - cost  # one entry cost per signal
            mean_bps = float(np.mean(pnl) * 1e4)
            std = float(np.std(pnl, ddof=1)) if pnl.size > 1 else float("nan")
            sharpe = float(np.mean(pnl) / std * ann_factor) if std and std > 0 else float("nan")
            hit = float(np.mean(pnl > 0))
        else:
            mean_bps, sharpe, hit = float("nan"), float("nan"), float("nan")
        rows.append(
            {
                "threshold": float(theta),
                "threshold_bps": float(theta * 1e4),
                "coverage": coverage,
                "n_signals": int(active.sum()),
                "mean_pnl_bps": mean_bps,
                "sharpe": sharpe,
                "hit_rate": hit,
            }
        )

    table = pd.DataFrame(rows)
    eligible = table[(table["n_signals"] >= min_signals) & table["sharpe"].notna()]
    if eligible.empty:
        best = table[table["threshold"] == 0.0]
        best = best.iloc[0] if not best.empty else table.iloc[0]
    else:
        best = eligible.sort_values(["sharpe", "hit_rate"], ascending=False).iloc[0]

    # Parsimony: only keep a filter if it materially improves risk-adjusted
    # per-signal return; otherwise trade every forecast.
    zero_row = table[table["threshold"] == 0.0]
    if not zero_row.empty and float(best["threshold"]) != 0.0:
        zero_sharpe = zero_row.iloc[0]["sharpe"]
        if pd.notna(zero_sharpe) and (best["sharpe"] - float(zero_sharpe)) < 0.10:
            best = zero_row.iloc[0]

    return {
        "threshold": float(best["threshold"]),
        "threshold_bps": float(best["threshold_bps"]),
        "objective": "validation_per_signal_sharpe",
        "validation_sharpe": float(best["sharpe"]) if pd.notna(best["sharpe"]) else None,
        "validation_hit_rate": float(best["hit_rate"]) if pd.notna(best["hit_rate"]) else None,
        "validation_coverage": float(best["coverage"]),
        "min_signals_required": int(min_signals),
        "grid": table.to_dict(orient="records"),
        "selected_on": "validation",
        "cost_bps_applied": float(cost_bps),
    }


# --------------------------------------------------------------------------- #
# Backtest
# --------------------------------------------------------------------------- #
def _max_drawdown(equity: pd.Series) -> float:
    peak = equity.cummax()
    dd = equity / peak - 1.0
    return float(dd.min()) if len(dd) else float("nan")


def backtest(
    daily_returns: pd.Series,
    signal: pd.Series,
    horizon: int = 5,
    cost_bps: float = 10.0,
    annualisation: int = 365,
) -> Dict[str, float]:
    """Overlapping-hold strategy statistics.

    ``position_t = (1/h) * sum(signal_{t-h .. t-1})`` — each signal lives ``h``
    bars and the book averages the overlapping positions (no look-ahead: the
    current bar's return is never traded by the current bar's signal).

    The division is by the *fixed* window length ``h``, not by the number of
    signals currently alive. Using ``rolling(...).mean()`` would divide by
    ``min(t, h)`` and therefore scale the first ``h-1`` days of every fold up to
    ``h`` times too large — a small but real distortion of the equity curve.
    """
    ret = pd.Series(daily_returns).astype(float)
    sig = pd.Series(signal).astype(float).reindex(ret.index).fillna(0.0)

    position = (sig.shift(1).rolling(horizon, min_periods=1).sum() / horizon).fillna(0.0)
    gross = position * ret
    turnover = position.diff().abs().fillna(position.abs())
    cost = turnover * (cost_bps / 1e4)
    net = gross - cost

    equity = (1.0 + net).cumprod()
    n = max(len(net), 1)
    ann_return = float(equity.iloc[-1] ** (annualisation / n) - 1.0) if n else float("nan")
    ann_vol = float(net.std(ddof=1) * np.sqrt(annualisation)) if n > 1 else float("nan")
    sharpe = float(net.mean() / net.std(ddof=1) * np.sqrt(annualisation)) if n > 1 and net.std(ddof=1) > 0 else float("nan")

    active = position.abs() > 1e-9
    # Hit rate = share of in-market days with positive P&L. Comparing
    # ``sign(position * ret)`` with ``sign(ret)`` would just measure how often the
    # book was long, which is not a hit rate at all.
    hit_rate = float((gross[active] > 0).mean()) if active.any() else float("nan")

    return {
        "cumulative_return": float(equity.iloc[-1] - 1.0),
        "ann_return": ann_return,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "max_drawdown": _max_drawdown(equity),
        "turnover_annual": float(turnover.sum() * annualisation / n),
        "avg_turnover_per_day": float(turnover.mean()),
        "cost_drag_annual": float(cost.sum() * annualisation / n),
        "exposure": float(position.abs().mean()),
        "hit_rate": hit_rate,
        "n_days": int(n),
        "equity_curve": equity,
    }


def buy_and_hold(daily_returns: pd.Series, annualisation: int = 365) -> Dict[str, float]:
    """Benchmark: always long, no costs."""
    ret = pd.Series(daily_returns).astype(float).fillna(0.0)
    equity = (1.0 + ret).cumprod()
    n = max(len(ret), 1)
    return {
        "cumulative_return": float(equity.iloc[-1] - 1.0),
        "ann_return": float(equity.iloc[-1] ** (annualisation / n) - 1.0),
        "ann_vol": float(ret.std(ddof=1) * np.sqrt(annualisation)) if n > 1 else float("nan"),
        "sharpe": float(ret.mean() / ret.std(ddof=1) * np.sqrt(annualisation))
        if n > 1 and ret.std(ddof=1) > 0
        else float("nan"),
        "max_drawdown": _max_drawdown(equity),
    }


def risk_indicators(
    prices: pd.Series,
    annualisation: int = 365,
    window: int = 30,
) -> Dict[str, float]:
    """Point-in-time risk block attached to each research record."""
    price = pd.Series(prices).astype(float).dropna()
    if len(price) < 3:
        return {}
    ret = np.log(price / price.shift(1)).dropna()
    vol = float(ret.tail(window).std() * np.sqrt(annualisation))
    recent = ret.tail(window)
    peak = price.tail(120).cummax()
    return {
        "realised_vol_30d_ann": vol,
        "var_95_1d": float(np.percentile(recent, 5)),
        "cvar_95_1d": float(recent[recent <= np.percentile(recent, 5)].mean()),
        "max_drawdown_120d": float((price.tail(120) / peak - 1.0).min()),
        "momentum_20d": float(price.iloc[-1] / price.iloc[max(0, len(price) - 21)] - 1.0),
        "last_price": float(price.iloc[-1]),
    }
