"""Models: Ridge (primary) and gradient boosting (optional), with fold-local scaling.

Two properties matter for the incremental-value claim:

1. The scaler is fitted **inside** each training block. Fitting it on the full
   history would leak the test period's mean/variance into training.
2. The baseline and the enhanced model use the *same* alpha-selection protocol
   and the *same* folds, so the only difference between them is the feature set.

``Ridge`` is the model required by the project plan (section 1.3.2). Gradient
boosting is offered but defaults to deliberately conservative hyper-parameters,
because a few hundred overlapping 5-day labels cannot support a large tree
ensemble — and an over-parameterised model would make the enhanced model look
better for the wrong reason.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from .config import QuantConfig


_FEATURE_CLIP = 1e6


def _sanitise_numeric(values: Any) -> np.ndarray:
    """Replace non-finite/extreme inputs before scaling.

    Genuine market features are many orders of magnitude below this bound.  The
    guard prevents malformed provider data from overflowing the scaler or ridge
    normal equations while keeping the estimator deterministic.
    """
    array = np.asarray(values, dtype=float)
    array = np.nan_to_num(
        array,
        nan=0.0,
        posinf=_FEATURE_CLIP,
        neginf=-_FEATURE_CLIP,
    )
    return np.clip(array, -_FEATURE_CLIP, _FEATURE_CLIP)


def make_estimator(config: QuantConfig, alpha: float = 1.0) -> Pipeline:
    """Build an unfitted, scaling-inclusive estimator."""
    if config.model_type == "ridge":
        # SVD is stable for the strongly correlated rolling features in this
        # small research design and avoids normal-equation overflow.
        model: Any = Ridge(alpha=alpha, solver="svd", random_state=None)
    elif config.model_type == "gbm":
        params = {
            "n_estimators": 200,
            "learning_rate": 0.03,
            "max_depth": 2,
            "min_samples_leaf": 20,
            "subsample": 0.8,
            "random_state": 42,
        }
        params.update(config.gbm_params)
        model = GradientBoostingRegressor(**params)
    else:  # pragma: no cover - guarded in config
        raise ValueError(f"Unknown model_type {config.model_type!r}")
    return Pipeline(
        [
            ("sanitiser", FunctionTransformer(_sanitise_numeric, validate=False)),
            ("scaler", StandardScaler()),
            ("model", model),
        ]
    )


@dataclass
class FittedFold:
    """Result of fitting one model on one fold."""

    fold_id: int
    alpha: Optional[float]
    estimator: Pipeline
    val_score: float
    train_score: float
    y_val_pred: np.ndarray
    y_test_pred: np.ndarray
    n_train: int
    n_val: int


def _mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2))


def fit_fold(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    X_test: pd.DataFrame,
    fold_id: int,
    config: QuantConfig,
) -> FittedFold:
    """Fit on train, select the penalty on validation, predict the test block."""
    best: Optional[Tuple[float, float, Pipeline, np.ndarray]] = None

    alphas: Sequence[float] = config.ridge_alphas if config.model_type == "ridge" else (1.0,)
    for alpha in alphas:
        est = make_estimator(config, alpha=alpha)
        est.fit(X_train, y_train)
        val_pred = est.predict(X_val)
        score = _mse(y_val, val_pred)
        if best is None or score < best[1]:
            best = (float(alpha), score, est, val_pred)

    assert best is not None
    alpha, val_score, _selection_model, val_pred = best

    # Refit on train + validation once the penalty is frozen: the most recent
    # information should reach the test forecast. The test block stays untouched.
    refit = make_estimator(config, alpha=alpha)
    X_refit = pd.concat([X_train, X_val], axis=0)
    y_refit = np.concatenate([np.asarray(y_train), np.asarray(y_val)])
    refit.fit(X_refit, y_refit)

    return FittedFold(
        fold_id=fold_id,
        alpha=alpha,
        estimator=refit,
        val_score=val_score,
        train_score=_mse(y_train, refit.predict(X_train)),
        # Validation predictions come from the model that never saw validation,
        # so threshold selection cannot peek at data it was fitted on.
        y_val_pred=val_pred,
        y_test_pred=refit.predict(X_test),
        n_train=len(X_train),
        n_val=len(X_val),
    )


# --------------------------------------------------------------------------- #
# Interpretation helpers
# --------------------------------------------------------------------------- #
def ridge_contributions(fitted: Pipeline, X_row: pd.DataFrame) -> pd.Series:
    """Per-observation factor contributions ``coef_j * z_j`` for a ridge model.

    Because the design matrix is standardised inside the pipeline, the product
    of the standardised value and the coefficient is directly comparable across
    features and sums (plus the intercept) to the prediction. That is exactly
    what a "key contributing factors" block in the research record needs.
    """
    scaler: StandardScaler = fitted.named_steps["scaler"]
    model = fitted.named_steps["model"]
    if not isinstance(model, Ridge):
        raise TypeError("ridge_contributions expects a Ridge estimator")
    sanitiser: FunctionTransformer = fitted.named_steps["sanitiser"]
    z = scaler.transform(sanitiser.transform(X_row))
    coefs = np.asarray(model.coef_).ravel()
    contrib = z * coefs
    return pd.Series(contrib.ravel(), index=X_row.columns, name="contribution")


def permutation_importance_series(
    fitted: Pipeline,
    X: pd.DataFrame,
    y: np.ndarray,
    n_repeats: int = 10,
    random_state: int = 42,
) -> pd.Series:
    """Model-agnostic global importance (used for the GBM option).

    Permutation importance is *global*, not per-observation; the research record
    says so explicitly instead of pretending it is a local attribution.
    """
    from sklearn.inspection import permutation_importance

    result = permutation_importance(
        fitted,
        X,
        np.asarray(y),
        n_repeats=n_repeats,
        random_state=random_state,
        scoring="neg_mean_squared_error",
    )
    return pd.Series(result.importances_mean, index=X.columns, name="importance")


def standardised_coefficients(fitted: Pipeline, columns: Sequence[str]) -> pd.Series:
    """Standardised ridge coefficients (comparable effect sizes)."""
    model = fitted.named_steps["model"]
    if not isinstance(model, Ridge):
        raise TypeError("standardised_coefficients expects a Ridge estimator")
    return pd.Series(np.asarray(model.coef_).ravel(), index=list(columns), name="coef")
