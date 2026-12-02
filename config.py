"""Configuration objects for the quantitative research tool (Project Track: Trade).

All tunables that could bias the out-of-sample evaluation live here, so that a
research run can be reproduced from a single serialisable object.

Reference: project plan section 1.3 "Quantitative Research Tools".
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Dict, Tuple

SUPPORTED_ASSETS: Tuple[str, ...] = ("bitcoin", "ethereum", "solana")


@dataclass
class QuantConfig:
    """Reproducible configuration for one quantitative research run.

    Attributes
    ----------
    horizon:
        Forecast horizon in *bars* for the target ``P_{t+h} / P_t - 1``. With
        the 5-minute study frame and ``horizon=1`` this is the *next-bar*
        (5-minute) forward return. On the legacy daily frame ``horizon=5`` was
        a five-day target; the bar-count semantics are unchanged.
    n_folds:
        Number of contiguous out-of-sample test blocks in the walk-forward loop.
    min_train_size:
        Minimum number of supervised samples in the first training window.
        Default 1000: sized for the 5-minute study, whose default 2500 bars
        leave ~2379 usable samples after the ~121-bar warm-up and target. 1000
        keeps >1000 out-of-sample bars (≈3.5 days of 5m data), comfortably above
        the 60-bar floor in ``prediction_validity``.
    val_size:
        Number of samples reserved at the end of each training window for
        hyper-parameter (ridge alpha) and signal-threshold selection. Default
        200 (bar counts, i.e. ~100 minutes on a 5m frame).
    embargo:
        Number of samples dropped between train / validation / test blocks.
        Must be >= ``horizon`` because the target of a sample at ``t`` is only
        realised at ``t + horizon``; overlapping targets would otherwise leak
        the future into the training fold. Default 6 bars (30 minutes on a 5m
        frame) — wider than the 1-bar horizon to give overlapping 5m targets
        a comfortable safety margin.
    model_type:
        ``"ridge"`` (primary, as required by the plan) or ``"gbm"``
        (gradient boosting, only to be used if justified by sample size).
    ridge_alphas:
        Candidate L2 penalties; selected on the validation block, never on test.
    signal_threshold_grid:
        Candidate absolute-return thresholds (in decimal, e.g. 0.0005 = 5bp)
        used to convert a point forecast into a directional signal. The winner
        is chosen on validation predictions only. Sized for the small per-bar
        moves of a 5-minute target (≈10× smaller than the legacy daily grid).
    vol_window:
        Look-back window (bars) for the realised-volatility regime classifier.
        On the 5m frame 30 bars = 2.5 hours.
    regime_quantiles:
        Lower / upper quantile cut-offs of the *expanding* realised-volatility
        distribution that define low / mid / high volatility regimes.
    regime_min_periods:
        Warm-up length before regime labels are produced.
    cost_bps:
        One-way transaction cost in basis points, applied to position changes.
    top_drivers:
        How many features to report in the "key contributing factors" list.
    annualisation:
        Bars per year used to annualise volatility / Sharpe. 105120 for a 5m
        crypto frame (365 days × 24 h × 12 bars/h); was 365 on the daily frame.
    onchain_ffill_limit:
        Maximum number of bars an on-chain observation may be forward filled.
        On the 5m frame a daily on-chain series is reindexed by timestamp, so a
        limit of 288 bars (= 24 h) carries yesterday's value for one day; beyond
        that the sample is treated as missing rather than padded with stale data.
    """

    horizon: int = 1
    n_folds: int = 5
    # Sized so the Gate B requirement (min_train + 2*embargo + val + n_folds*horizon
    # = 1000 + 12 + 200 + 5 = 1217) fits the ~2379 usable samples the default
    # 2500-bar 5m frame yields, leaving >1000 out-of-sample bars (> the 60-bar
    # floor in prediction_validity). For the legacy daily frame pass
    # QuantConfig(horizon=5, embargo=5, min_train_size=180, val_size=40,
    #            annualisation=365) explicitly.
    min_train_size: int = 1000
    val_size: int = 200
    embargo: int = 6

    model_type: str = "ridge"
    ridge_alphas: Tuple[float, ...] = (0.01, 0.1, 1.0, 10.0, 100.0)
    gbm_params: Dict[str, Any] = field(default_factory=dict)

    signal_threshold_grid: Tuple[float, ...] = (
        0.0,
        0.00025,
        0.0005,
        0.00075,
        0.001,
        0.0015,
    )

    vol_window: int = 30
    regime_quantiles: Tuple[float, float] = (0.33, 0.67)
    regime_min_periods: int = 120

    cost_bps: float = 10.0
    # 5m readability controls. Auto-enabled for the 5m design; legacy daily
    # passes 1.0 / True. conviction_scale <1 amplifies the displayed score;
    # use_signal_threshold=False publishes sign(pred) instead of gating on the
    # validation-selected threshold. Both are recorded in config -> reproducible.
    conviction_scale: float = 0.35
    use_signal_threshold: bool = False
    top_drivers: int = 5
    annualisation: int = 105120  # 365 days * 24 h * 12 five-minute bars
    onchain_ffill_limit: int = 288  # 288 five-minute bars = 24 h

    # ------------------------------------------------------------------ #
    # validation helpers
    # ------------------------------------------------------------------ #
    def __post_init__(self) -> None:
        if self.horizon < 1:
            raise ValueError("horizon must be >= 1")
        if self.embargo < self.horizon:
            # This is the single most important guard rail against leakage.
            raise ValueError(
                f"embargo ({self.embargo}) must be >= horizon ({self.horizon}); "
                "overlapping targets would leak the test period into training."
            )
        if self.model_type not in {"ridge", "gbm"}:
            raise ValueError("model_type must be 'ridge' or 'gbm'")
        if not 0 < self.regime_quantiles[0] < self.regime_quantiles[1] < 1:
            raise ValueError("regime_quantiles must be strictly increasing in (0, 1)")
        if self.cost_bps < 0:
            raise ValueError("cost_bps must be non-negative")
        if self.conviction_scale <= 0:
            raise ValueError("conviction_scale must be > 0")

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["ridge_alphas"] = list(self.ridge_alphas)
        d["signal_threshold_grid"] = list(self.signal_threshold_grid)
        d["regime_quantiles"] = list(self.regime_quantiles)
        return d

    def to_json(self, **kwargs: Any) -> str:
        kwargs.setdefault("sort_keys", True)
        kwargs.setdefault("indent", 2)
        return json.dumps(self.to_dict(), **kwargs)

    def fingerprint(self) -> str:
        """Stable short hash of the configuration, embedded in research records."""
        import hashlib

        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]

    def replace(self, **changes: Any) -> "QuantConfig":
        return replace(self, **changes)


# Default configuration used by the demo / tests.
DEFAULT_CONFIG = QuantConfig()
