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
        Forecast horizon in *daily* bars for the target ``P_{t+h} / P_t - 1``.
        The project fixes this at 5 days.
    n_folds:
        Number of contiguous out-of-sample test blocks in the walk-forward loop.
    min_train_size:
        Minimum number of supervised samples in the first training window.
        Default 180: sized for the CoinGecko demo tier, whose 365 daily bars
        leave exactly 300 usable samples after the 60-day feature warm-up and
        the 5-day target. 180 keeps the out-of-sample block at 70 bars, above
        the 60-bar floor required by ``prediction_validity``. On multi-year
        history the stricter 250 / 60 design is preferable; pass it explicitly.
    val_size:
        Number of samples reserved at the end of each training window for
        hyper-parameter (ridge alpha) and signal-threshold selection. Default
        40 (was 60): on a 300-sample panel a 60-bar validation block leaves too
        few bars for testing, so the block was trimmed and the loss is disclosed
        here rather than silently absorbed.
    embargo:
        Number of samples dropped between train / validation / test blocks.
        Must be >= ``horizon`` because the target of a sample at ``t`` is only
        realised at ``t + horizon``; overlapping targets would otherwise leak
        the future into the training fold.
    model_type:
        ``"ridge"`` (primary, as required by the plan) or ``"gbm"``
        (gradient boosting, only to be used if justified by sample size).
    ridge_alphas:
        Candidate L2 penalties; selected on the validation block, never on test.
    signal_threshold_grid:
        Candidate absolute-return thresholds (in decimal, e.g. 0.005 = 50bp)
        used to convert a point forecast into a directional signal. The winner
        is chosen on validation predictions only.
    vol_window:
        Look-back window (days) for the realised-volatility regime classifier.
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
        Bars per year used to annualise volatility / Sharpe (365 for crypto).
    onchain_ffill_limit:
        Maximum number of days an on-chain observation may be forward filled.
        Anything longer is treated as missing so the sample is not silently
        padded with stale data.
    """

    horizon: int = 5
    n_folds: int = 5
    # Sized so the Gate B requirement (min_train + 2*embargo + val + n_folds*horizon
    # = 180 + 10 + 40 + 25 = 255) fits the 300 usable samples a 365-day CoinGecko
    # demo frame yields, while still producing 70 out-of-sample bars (> the 60-bar
    # floor in prediction_validity). Long histories should use 250 / 60.
    min_train_size: int = 180
    val_size: int = 40
    embargo: int = 5

    model_type: str = "ridge"
    ridge_alphas: Tuple[float, ...] = (0.01, 0.1, 1.0, 10.0, 100.0)
    gbm_params: Dict[str, Any] = field(default_factory=dict)

    signal_threshold_grid: Tuple[float, ...] = (
        0.0,
        0.0025,
        0.005,
        0.0075,
        0.01,
        0.015,
    )

    vol_window: int = 30
    regime_quantiles: Tuple[float, float] = (0.33, 0.67)
    regime_min_periods: int = 120

    cost_bps: float = 10.0
    top_drivers: int = 5
    annualisation: int = 365
    onchain_ffill_limit: int = 2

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
