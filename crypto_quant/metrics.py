"""Evaluation metrics, incremental-value tests, and volatility-regime analysis.

The project plan (§1.3.3-1.3.4) requires that results be reported objectively,
including the case where on-chain features add nothing. Two consequences for the
implementation:

* Point estimates are never reported alone. The incremental comparison carries a
  Diebold-Mariano test with a HAC correction for the overlapping 5-day targets,
  plus a moving-block bootstrap interval — otherwise a 0.3bp MAE improvement
  would be indistinguishable from noise.
* Regime labels come from *expanding* quantiles of realised volatility, shifted
  by one day. Using full-sample terciles would have leaked the future
  distribution of volatility into the label.
"""

from __future__ import annotations

from typing import Dict, Iterable, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats


# --------------------------------------------------------------------------- #
# Core metrics
# --------------------------------------------------------------------------- #
def regression_metrics(
    y_true: Sequence[float],
    y_pred: Sequence[float],
    overlap: int = 1,
) -> Dict[str, float]:
    """MAE / RMSE / out-of-sample R^2 / directional accuracy / rank IC.

    All errors are additionally reported in basis points, which is the unit a
    crypto trader actually reasons in (1bp = 1e-4 of return).

    ``overlap`` is the target horizon. Consecutive 5-day labels share four days
    of price path, so they are *not* independent observations; the effective
    sample size is roughly ``n / overlap``. The directional-accuracy p-value is
    therefore computed on the effective sample size — using ``n`` would report a
    50-day edge as overwhelmingly significant.
    """
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    if yt.size == 0:
        return {}
    mask = np.isfinite(yt) & np.isfinite(yp)
    yt, yp = yt[mask], yp[mask]

    err = yp - yt
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err**2)))
    ss_res = float(np.sum(err**2))
    ss_tot = float(np.sum((yt - yt.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")

    dir_acc = float(np.mean(np.sign(yp) == np.sign(yt)))
    ic_stat = stats.spearmanr(yp, yt) if yt.size > 2 else None
    ic = float(ic_stat.statistic) if ic_stat is not None else float("nan")
    ic_pvalue = float(ic_stat.pvalue) if ic_stat is not None else float("nan")

    # Directional accuracy vs a coin flip, on the effective (non-overlapping)
    # sample size.
    effective_n = max(int(round(yt.size / max(overlap, 1))), 5)
    hits = int(round(dir_acc * effective_n))
    try:
        dir_pvalue = float(
            stats.binomtest(hits, effective_n, 0.5, alternative="two-sided").pvalue
        )
    except Exception:  # noqa: BLE001
        dir_pvalue = float("nan")

    return {
        "n_obs": int(yt.size),
        "n_effective": effective_n,
        "mae": mae,
        "rmse": rmse,
        "r2_oos": r2,
        "dir_accuracy": dir_acc,
        "dir_accuracy_pvalue": dir_pvalue,
        "rank_ic": ic,
        "rank_ic_pvalue": ic_pvalue,
        "mae_bps": mae * 1e4,
        "rmse_bps": rmse * 1e4,
        "mean_pred": float(np.mean(yp)),
        "mean_actual": float(np.mean(yt)),
    }


def information_coefficient(y_true: Sequence[float], y_pred: Sequence[float], method: str = "spearman") -> float:
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    if yt.size < 3:
        return float("nan")
    if method == "pearson":
        return float(stats.pearsonr(yt, yp).statistic)
    return float(stats.spearmanr(yt, yp).statistic)


# --------------------------------------------------------------------------- #
# Incremental value: Diebold-Mariano + block bootstrap
# --------------------------------------------------------------------------- #
def _newey_west_variance(d: np.ndarray, lag: int) -> float:
    """HAC (Newey-West) long-run variance of the mean of ``d``."""
    d = np.asarray(d, dtype=float)
    n = d.size
    demeaned = d - d.mean()
    gamma0 = float(np.dot(demeaned, demeaned) / n)
    var = gamma0
    for k in range(1, lag + 1):
        if k >= n:
            break
        gamma_k = float(np.dot(demeaned[k:], demeaned[:-k]) / n)
        var += 2.0 * (1.0 - k / (lag + 1.0)) * gamma_k
    return max(var, 0.0)


def diebold_mariano(
    y_true: Sequence[float],
    pred_a: Sequence[float],
    pred_b: Sequence[float],
    horizon: int = 5,
    loss: str = "absolute",
) -> Dict[str, float]:
    """Test H0: model A and model B have equal expected loss.

    A negative statistic means model A has the *lower* loss (A better).
    Overlapping h-day targets induce serial correlation in the loss
    differential, hence the Newey-West correction with ``lag = h - 1`` and the
    Harvey-Leybourne-Newbold small-sample adjustment.
    """
    yt = np.asarray(y_true, dtype=float)
    pa = np.asarray(pred_a, dtype=float)
    pb = np.asarray(pred_b, dtype=float)
    mask = np.isfinite(yt) & np.isfinite(pa) & np.isfinite(pb)
    yt, pa, pb = yt[mask], pa[mask], pb[mask]
    n = yt.size
    if n < 10:
        return {"dm_stat": float("nan"), "dm_pvalue": float("nan"), "mean_loss_diff": float("nan"), "n_obs": n}

    if loss == "squared":
        la, lb = (pa - yt) ** 2, (pb - yt) ** 2
    else:
        la, lb = np.abs(pa - yt), np.abs(pb - yt)

    diff = la - lb
    lag = max(horizon - 1, 0)
    var = _newey_west_variance(diff, lag)
    if var <= 0:
        return {"dm_stat": float("nan"), "dm_pvalue": float("nan"), "mean_loss_diff": float(diff.mean()), "n_obs": n}

    dm = float(diff.mean() / np.sqrt(var / n))
    # Harvey-Leybourne-Newbold small-sample correction, compared to a t(n-1).
    h = horizon
    correction = np.sqrt(max((n + 1 - 2 * h + h * (h - 1) / n) / n, 1e-12))
    dm_adj = dm * correction
    pvalue = float(2.0 * (1.0 - stats.t.cdf(abs(dm_adj), df=n - 1)))

    return {
        "dm_stat": dm_adj,
        "dm_pvalue": pvalue,
        "mean_loss_diff": float(diff.mean()),
        "mean_loss_diff_bps": float(diff.mean() * 1e4),
        "n_obs": n,
        "hac_lag": lag,
    }


def moving_block_bootstrap(
    y_true: Sequence[float],
    pred_a: Sequence[float],
    pred_b: Sequence[float],
    horizon: int = 5,
    n_boot: int = 1000,
    seed: int = 42,
    metric: str = "mae",
) -> Dict[str, float]:
    """Bootstrap CI for the metric difference ``metric(A) - metric(B)``.

    Blocks of length ``2 * horizon`` preserve the overlap structure of the
    targets. A CI that straddles zero means the incremental value is not
    statistically distinguishable from noise — which must be reported.
    """
    yt = np.asarray(y_true, dtype=float)
    pa = np.asarray(pred_a, dtype=float)
    pb = np.asarray(pred_b, dtype=float)
    mask = np.isfinite(yt) & np.isfinite(pa) & np.isfinite(pb)
    yt, pa, pb = yt[mask], pa[mask], pb[mask]
    n = yt.size
    if n < 30:
        return {"diff": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "p_two_sided": float("nan")}

    def _metric(yt_, pa_, pb_) -> float:
        if metric == "rmse":
            return float(np.sqrt(np.mean((pa_ - yt_) ** 2)) - np.sqrt(np.mean((pb_ - yt_) ** 2)))
        if metric == "dir_accuracy":
            return float(np.mean(np.sign(pa_) == np.sign(yt_)) - np.mean(np.sign(pb_) == np.sign(yt_)))
        return float(np.mean(np.abs(pa_ - yt_)) - np.mean(np.abs(pb_ - yt_)))

    point = _metric(yt, pa, pb)
    rng = np.random.default_rng(seed)
    block = max(2, 2 * horizon)
    n_blocks = int(np.ceil(n / block))

    stats_boot = np.empty(n_boot)
    for b in range(n_boot):
        starts = rng.integers(0, max(n - block, 1), size=n_blocks)
        idx = np.concatenate([np.arange(s, min(s + block, n)) for s in starts])[:n]
        stats_boot[b] = _metric(yt[idx], pa[idx], pb[idx])

    lo, hi = np.percentile(stats_boot, [2.5, 97.5])
    p_two = float(2 * min(np.mean(stats_boot <= 0), np.mean(stats_boot >= 0)))
    return {
        "metric": metric,
        "diff": point,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "p_two_sided": min(p_two, 1.0),
        "n_boot": n_boot,
    }


# --------------------------------------------------------------------------- #
# Volatility regimes
# --------------------------------------------------------------------------- #
def regime_labels(
    realised_vol: pd.Series,
    quantiles: Tuple[float, float] = (0.33, 0.67),
    min_periods: int = 120,
) -> pd.Series:
    """Label each day low / mid / high volatility using **expanding** quantiles.

    The threshold applied at ``t`` is estimated on ``vol[:t]`` only (shifted by
    one observation), so the classification itself contains no look-ahead.
    """
    vol = pd.Series(realised_vol).astype(float)
    q_lo = vol.expanding(min_periods=min_periods).quantile(quantiles[0]).shift(1)
    q_hi = vol.expanding(min_periods=min_periods).quantile(quantiles[1]).shift(1)

    labels = pd.Series(index=vol.index, dtype="object")
    labels[vol <= q_lo] = "low_vol"
    labels[(vol > q_lo) & (vol <= q_hi)] = "mid_vol"
    labels[vol > q_hi] = "high_vol"
    return labels


def regime_breakdown(
    dates: Sequence,
    regime: pd.Series,
    y_true: Sequence[float],
    predictions: Mapping[str, Sequence[float]],
    min_obs: int = 20,
    overlap: int = 1,
) -> pd.DataFrame:
    """Metrics per volatility regime for each model in ``predictions``."""
    frame = pd.DataFrame(
        {"y": np.asarray(y_true, dtype=float), "regime": np.asarray(regime)},
        index=pd.Index(dates, name="date"),
    )
    for name, pred in predictions.items():
        frame[name] = np.asarray(pred, dtype=float)

    rows = []
    for label, group in frame.groupby("regime", observed=True):
        for name in predictions:
            metrics = regression_metrics(group["y"], group[name], overlap=overlap)
            if metrics.get("n_obs", 0) < min_obs:
                continue
            rows.append({"regime": label, "model": name, **metrics})
    return pd.DataFrame(rows)


def summarise_by_regime(table: pd.DataFrame, metric: str = "mae_bps") -> Optional[pd.DataFrame]:
    """Pivot a regime table to ``regime x model`` for the dashboard."""
    if table.empty or metric not in table:
        return None
    return table.pivot_table(index="regime", columns="model", values=metric)
