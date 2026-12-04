"""Chronological, purged walk-forward cross-validation.

Targets overlap for ``horizon`` bars (5 on the legacy daily study, 1 on the
5-minute study): the label observed at ``t`` is only realised at ``t + horizon``.
If a training sample sits within ``horizon`` samples of the test block, its label
is computed from prices that belong to the test period — a textbook leak that
inflates out-of-sample performance.

Layout produced for every fold (``=`` sample kept, ``.`` sample purged)::

    |--------- train ---------|..|-- val --|..|--- test ---|
                             ^^           ^^
                        embargo gap    embargo gap

* ``train``    fits the model coefficients
* ``val``      selects the ridge penalty and the signal threshold
* ``test``     is touched exactly once, and only by the evaluation function
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import pandas as pd

from .config import QuantConfig


@dataclass
class Fold:
    """One walk-forward split, expressed as positional indices into the panel."""

    fold_id: int
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray
    test_start: Optional[pd.Timestamp] = None
    test_end: Optional[pd.Timestamp] = None

    def summary(self) -> dict:
        return {
            "fold_id": self.fold_id,
            "n_train": int(len(self.train)),
            "n_val": int(len(self.val)),
            "n_test": int(len(self.test)),
            "test_start": None if self.test_start is None else str(self.test_start.date()),
            "test_end": None if self.test_end is None else str(self.test_end.date()),
        }


def purged_walk_forward(
    n_samples: int,
    config: QuantConfig,
    dates: Optional[pd.Index] = None,
) -> List[Fold]:
    """Build expanding-window folds with purge gaps between the three blocks.

    Raises
    ------
    ValueError
        If the sample is too short to produce at least one usable fold. The
        caller (Gate B in :mod:`crypto_quant.quant_tools`) turns this into an
        explicit "insufficient sample" research status instead of silently
        shrinking the design.
    """
    h = config.embargo
    val_size = config.val_size
    min_train = config.min_train_size

    first_test = min_train + h + val_size + h
    # Each test block must hold at least one full horizon of labels. This was a
    # hard-coded 5 on the daily study (horizon=5); on the 5m study horizon=1 so
    # a one-bar test block is a valid, non-overlapping out-of-sample observation.
    min_test = config.horizon
    if n_samples - first_test < config.n_folds * min_test:
        raise ValueError(
            f"Need at least {first_test + config.n_folds * min_test} samples for "
            f"{config.n_folds} folds (min_train={min_train}, val={val_size}, "
            f"embargo={h}, horizon={min_test}); got {n_samples}."
        )

    block = (n_samples - first_test) // config.n_folds
    folds: List[Fold] = []
    for k in range(config.n_folds):
        test_start = first_test + k * block
        test_end = n_samples if k == config.n_folds - 1 else test_start + block
        if test_end - test_start < min_test:
            continue

        val_end = test_start - h            # exclusive
        val_start = val_end - val_size
        train_end = val_start - h           # exclusive

        if train_end < min_train:
            continue

        fold = Fold(
            fold_id=k + 1,
            train=np.arange(0, train_end),
            val=np.arange(val_start, val_end),
            test=np.arange(test_start, test_end),
        )
        if dates is not None and len(dates) >= test_end:
            fold.test_start = pd.Timestamp(dates[test_start])
            fold.test_end = pd.Timestamp(dates[test_end - 1])
        folds.append(fold)

    if not folds:
        raise ValueError("No usable fold could be built; extend the history or lower min_train_size.")
    return folds


def assert_no_overlap(folds: List[Fold], horizon: int) -> None:
    """Hard check: no training/labelling index may reach into a later block.

    ``train`` labels end at ``train[-1] + horizon``; that must stay strictly
    before the validation block, and likewise for validation vs test.
    """
    for f in folds:
        if len(f.train) and len(f.val):
            gap = int(f.val[0] - f.train[-1])
            if gap <= horizon:
                raise AssertionError(
                    f"fold {f.fold_id}: train/val gap {gap} <= horizon {horizon} (leak)"
                )
        if len(f.val) and len(f.test):
            gap = int(f.test[0] - f.val[-1])
            if gap <= horizon:
                raise AssertionError(
                    f"fold {f.fold_id}: val/test gap {gap} <= horizon {horizon} (leak)"
                )


def describe_folds(folds: List[Fold]) -> pd.DataFrame:
    """Human-readable fold table for the research record / dashboard."""
    return pd.DataFrame([f.summary() for f in folds])
