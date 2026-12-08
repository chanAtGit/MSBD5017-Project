"""Test suite for the quantitative research tool.

The tests fall into three groups:

1. **Leakage tests** — the most important ones. They fail if a feature, a label
   or a fold boundary lets the future into the past. A pipeline that scores well
   because of leakage is worse than no pipeline at all.
2. **Correctness tests** — the numbers the documentation promises (target
   definition, conviction bounds, DM sign convention, metric identities).
3. **Contract tests** — the structured record always validates, hashes
   deterministically, and degrades correctly when on-chain data is missing.

Run with ``pytest -q`` from the project root.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from crypto_quant.config import QuantConfig
from crypto_quant.features import build_dataset, build_target, build_price_features
from crypto_quant.metrics import (
    diebold_mariano,
    moving_block_bootstrap,
    regime_labels,
    regression_metrics,
)
from crypto_quant.models import make_estimator
from crypto_quant.quant_tools import (
    onchain_decision_gate,
    record_hash,
    run_quant_model,
    run_quant_research,
)
from crypto_quant.strategy import backtest, conviction_score, infer_signal
from crypto_quant.validation import assert_no_overlap, purged_walk_forward

N_DAYS = 700


def test_onchain_decision_gate_rejects_unsupported_improvement() -> None:
    gate = onchain_decision_gate({
        "available": True,
        "delta_mae_bps": -0.2,
        "delta_dir_accuracy": 0.01,
        "significant_at_5pct": False,
        "bootstrap_mae": {"ci_high": 0.1},
        "bootstrap_dir_accuracy": {"ci_low": -0.01},
    })
    assert gate["approved"] is False


def test_onchain_decision_gate_approves_supported_oos_gain() -> None:
    gate = onchain_decision_gate({
        "available": True,
        "delta_mae_bps": -0.8,
        "delta_dir_accuracy": 0.04,
        "significant_at_5pct": True,
        "bootstrap_mae": {"ci_high": -0.1},
        "bootstrap_dir_accuracy": {"ci_low": 0.005},
    })
    assert gate["approved"] is True


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #
@pytest.fixture()
def market() -> pd.DataFrame:
    rng = np.random.default_rng(3)
    idx = pd.date_range("2023-01-01", periods=N_DAYS, freq="D", tz="UTC").tz_convert(None)
    ret = 0.02 * rng.standard_normal(N_DAYS)
    price = 100 * np.exp(np.cumsum(ret))
    return pd.DataFrame(
        {
            "prices": price,
            "market_caps": price * 1e6,
            "total_volumes": price * 5e4 * np.exp(rng.normal(0, 0.3, N_DAYS)),
        },
        index=idx,
    )


@pytest.fixture()
def onchain(market: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(5)
    n = len(market)
    return pd.DataFrame(
        {
            "exchange_netflow_usd": rng.normal(0, 1e8, n),
            "stablecoin_supply": 1.5e11 * np.exp(np.cumsum(rng.normal(0, 0.001, n))),
            "dex_volume_usd": market["total_volumes"].to_numpy() * 0.1,
            "whale_tx_count": rng.poisson(50, n).astype(float),
        },
        index=market.index,
    )


@pytest.fixture()
def config() -> QuantConfig:
    return QuantConfig(n_folds=4, min_train_size=200, val_size=50, embargo=5)


# --------------------------------------------------------------------------- #
# 1. Leakage
# --------------------------------------------------------------------------- #
def test_causal_smoothing_ignores_future(market: pd.DataFrame) -> None:
    """Perturbing the future must not change the smoothed past."""
    from crypto_quant.preprocessing import smooth_data_causal

    base = market["prices"]
    smoothed_base = smooth_data_causal(base, window_length=7, polyorder=2)

    cutoff = 400
    perturbed = base.copy()
    perturbed.iloc[cutoff:] *= 1.5
    smoothed_perturbed = smooth_data_causal(perturbed, window_length=7, polyorder=2)

    pd.testing.assert_series_equal(
        smoothed_base.iloc[:cutoff].dropna(),
        smoothed_perturbed.iloc[:cutoff].dropna(),
    )


def test_centred_savgol_would_leak(market: pd.DataFrame) -> None:
    """Guards the regression: the *centred* filter does move when the future moves."""
    from crypto_quant.preprocessing import smooth_data

    base = market["prices"].to_numpy()
    cutoff = 400
    perturbed = base.copy()
    perturbed[cutoff:] *= 1.5
    a = smooth_data(base, window_length=7, polyorder=2)
    b = smooth_data(perturbed, window_length=7, polyorder=2)
    # Points just before the cutoff are contaminated by the centred window.
    assert not np.allclose(a[cutoff - 3 : cutoff], b[cutoff - 3 : cutoff])


def test_features_are_point_in_time(market: pd.DataFrame, onchain: pd.DataFrame) -> None:
    """Truncating the future must not change any feature computed before the cut."""
    panel_full = build_dataset(market, onchain, horizon=5)
    cutoff = 520
    panel_cut = build_dataset(market.iloc[:cutoff], onchain.iloc[:cutoff], horizon=5)

    common = panel_cut.X.index
    assert len(common) > 100
    pd.testing.assert_frame_equal(
        panel_full.X.loc[common],
        panel_cut.X.loc[common],
        check_names=True,
    )


def test_target_is_five_day_forward_return(market: pd.DataFrame) -> None:
    prices = market["prices"]
    y = build_target(prices, horizon=5)
    expected = prices.shift(-5) / prices - 1.0
    pd.testing.assert_series_equal(y, expected, check_names=False)


def test_purge_gaps_respect_horizon(config: QuantConfig) -> None:
    folds = purged_walk_forward(N_DAYS, config)
    assert folds, "expected usable folds"
    assert_no_overlap(folds, config.horizon)

    for fold in folds:
        # 5-day labels of the last training row end before validation starts.
        assert fold.val[0] - fold.train[-1] > config.horizon
        assert fold.test[0] - fold.val[-1] > config.horizon
        # Blocks must not contain duplicated indices.
        assert len(np.unique(fold.test)) == len(fold.test)


def test_config_rejects_short_embargo() -> None:
    with pytest.raises(ValueError):
        QuantConfig(horizon=5, embargo=3)


# --------------------------------------------------------------------------- #
# 2. Correctness
# --------------------------------------------------------------------------- #
def test_regression_metrics_identities() -> None:
    y = np.array([0.01, -0.02, 0.03, -0.01, 0.005])
    perfect = regression_metrics(y, y)
    assert perfect["mae"] == 0.0
    assert perfect["rmse"] == 0.0
    assert perfect["dir_accuracy"] == 1.0

    flipped = regression_metrics(y, -y)
    assert flipped["dir_accuracy"] == 0.0


def test_diebold_mariano_sign_convention() -> None:
    rng = np.random.default_rng(0)
    y = rng.normal(0, 0.03, 400)
    good = y + rng.normal(0, 0.005, 400)
    bad = y + rng.normal(0, 0.03, 400)
    # Model A (good) vs B (bad): negative statistic means A has the lower loss.
    result = diebold_mariano(y, good, bad, horizon=5)
    assert result["dm_stat"] < 0
    assert result["dm_pvalue"] < 0.05


def test_bootstrap_interval_excludes_zero_for_large_gap() -> None:
    rng = np.random.default_rng(1)
    y = rng.normal(0, 0.02, 500)
    good = y + rng.normal(0, 0.002, 500)
    bad = y + rng.normal(0, 0.05, 500)
    result = moving_block_bootstrap(y, good, bad, horizon=5, n_boot=200)
    assert result["diff"] < 0
    assert result["ci_high"] < 0


def test_regime_labels_are_expanding() -> None:
    rng = np.random.default_rng(2)
    vol = pd.Series(np.abs(rng.normal(0, 1, 400)).cumsum())
    labels = regime_labels(vol, min_periods=100)
    assert set(labels.dropna().unique()) <= {"low_vol", "mid_vol", "high_vol"}
    # Warm-up period is not labelled.
    assert labels.iloc[:100].isna().all()


def test_signal_and_conviction_bounds() -> None:
    pred = pd.Series([0.01, -0.02, 0.0, np.nan])
    signal = infer_signal(pred, threshold=0.005)
    assert list(signal.dropna()) == [1.0, -1.0, 0.0]

    vol = pd.Series([0.02, 0.02, 0.02, 0.02])
    conv = conviction_score(pred, vol, horizon=5)
    assert conv.dropna().between(-1, 1).all()


def test_zero_forecast_is_flat_not_short() -> None:
    """``pred == 0`` at ``threshold == 0`` must be flat, matching ``np.sign``."""
    signal = infer_signal(pd.Series([0.0, 1e-12, -1e-12]), threshold=0.0)
    assert signal.iloc[0] == 0.0
    assert signal.iloc[1] == 1.0
    assert signal.iloc[2] == -1.0


def test_conviction_is_monotone_in_forecast() -> None:
    vol = pd.Series([0.02] * 5)
    pred = pd.Series([-0.10, -0.01, 0.0, 0.01, 0.10])
    conv = conviction_score(pred, vol, horizon=5).to_numpy()
    assert np.all(np.diff(conv) >= 0)


def test_backtest_has_no_look_ahead() -> None:
    """Today's position must come from *yesterday's* signal."""
    ret = pd.Series([0.10] + [0.0] * 9)
    signal = pd.Series([1.0] * 10)
    result = backtest(ret, signal, horizon=1, cost_bps=0.0)
    # The +10% day happens before any position could react to the signal.
    assert result["cumulative_return"] == pytest.approx(0.0)


def test_backtest_position_ramps_up_over_horizon() -> None:
    """One signal lasts ``h`` days at ``1/h`` exposure each, not ``1/h`` scaled up.

    A constant long signal must produce the ramp-up ``1/h, 2/h, ..., 1`` as the
    overlapping positions accumulate. Dividing by the count of live signals
    (``rolling().mean()``) would produce full exposure from day two onward.
    """
    h = 5
    n = 12
    ret = pd.Series(np.ones(n), index=pd.RangeIndex(n))  # 100% daily return
    signal = pd.Series(np.ones(n), index=pd.RangeIndex(n))
    result = backtest(ret, signal, horizon=h, cost_bps=0.0)

    # Reconstruct the position series the same way the backtest does.
    position = (
        signal.shift(1).rolling(h, min_periods=1).sum() / h
    ).fillna(0.0)
    assert position.iloc[1] == pytest.approx(1 / h)
    assert position.iloc[4] == pytest.approx(4 / h)
    assert position.iloc[5] == pytest.approx(1.0)
    assert result["exposure"] < 1.0  # the ramp-up is visible in the average


def test_model_pipeline_scales_internally() -> None:
    config = QuantConfig()
    X = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "b": [0.0, 1.0, 0.0, 1.0]})
    y = np.array([1.0, 2.0, 3.0, 4.0])
    est = make_estimator(config, alpha=1.0)
    est.fit(X, y)
    assert est.predict(X).shape == (4,)


# --------------------------------------------------------------------------- #
# 3. Contract
# --------------------------------------------------------------------------- #
def test_run_quant_research_produces_valid_record(market, onchain, config) -> None:
    from crypto_quant.onchain import OnchainBundle

    result = run_quant_research(
        market,
        asset="bitcoin",
        config=config,
        onchain_bundle=OnchainBundle(frame=onchain, sources=["test"]),
        data_version="test-v1",
        run_id="test-run",
    )
    record = result.record

    assert record["execution_status"] == "success"
    assert record["prediction"] is not None
    assert -1.0 <= record["prediction"]["conviction"] <= 1.0
    assert record["prediction"]["signal"] in (-1, 0, 1)
    assert (
        record["prediction"]["model"]["name"]
        == record["quantitative_evidence"]["primary_model"]
    )
    assert record["quantitative_evidence"]["incremental_value"]["verdict"] in {
        "positive_incremental_value",
        "negative_incremental_value",
        "no_measurable_incremental_value",
    }
    # Must be strict JSON (no NaN) so it can be hashed and anchored.
    json.loads(result.to_json())
    assert record["audit"]["record_hash"] == result.record_hash


def test_record_hash_survives_round_trip(market, onchain, config) -> None:
    """Re-hashing a stored record must reproduce the anchored hash."""
    from crypto_quant.onchain import OnchainBundle

    result = run_quant_research(
        market, "bitcoin", config=config, onchain_bundle=OnchainBundle(frame=onchain), run_id="fixed"
    )
    restored = json.loads(result.to_json())
    assert record_hash(restored) == result.record["audit"]["record_hash"]


def test_numbers_are_deterministic_across_runs(market, onchain, config) -> None:
    """Two runs on identical inputs must produce identical quantitative output."""
    from crypto_quant.onchain import OnchainBundle

    bundle = OnchainBundle(frame=onchain)
    a = run_quant_research(market, "bitcoin", config=config, onchain_bundle=bundle, run_id="a")
    b = run_quant_research(market, "bitcoin", config=config, onchain_bundle=bundle, run_id="b")

    assert a.record["prediction"]["expected_return"] == b.record["prediction"]["expected_return"]
    assert (
        a.record["quantitative_evidence"]["model_comparison"]["enhanced"]["mae_bps"]
        == b.record["quantitative_evidence"]["model_comparison"]["enhanced"]["mae_bps"]
    )
    # run_id differs, so the record hash must differ as well.
    assert a.record_hash != b.record_hash


def test_missing_onchain_degrades_gracefully(market, config) -> None:
    result = run_quant_research(market, "ethereum", config=config, data_version="no-onchain")
    record = result.record
    assert record["execution_status"] == "success"
    assert record["model_validity"]["onchain_available"] is False
    assert record["quantitative_evidence"]["incremental_value"]["available"] is False


def test_insufficient_sample_returns_status(market) -> None:
    strict = QuantConfig(n_folds=5, min_train_size=2000, val_size=500)
    result = run_quant_research(
        market, "solana", config=strict, data_version="short", auto_escalate=False
    )
    assert result.record["execution_status"] in {"insufficient_sample", "data_quality_failed"}
    assert result.record["prediction"] is None


def test_unsupported_asset_rejected(market) -> None:
    with pytest.raises(AssertionError):
        run_quant_research(market, "dogecoin")


def test_oos_predictions_cover_only_test_blocks(market, onchain, config) -> None:
    panel = build_dataset(market, onchain, horizon=5)
    run = run_quant_model(panel, config, asset="bitcoin")
    n_test = sum(len(f.test) for f in run.folds)
    assert len(run.y_true) == n_test
    # Out-of-sample dates must be strictly after the first training window.
    assert run.oos_dates.min() > panel.X.index[config.min_train_size - 1]


# --------------------------------------------------------------------------- #
# 7. Data-limit handling (the 5-minute study frame)
# --------------------------------------------------------------------------- #
def _five_minute_market(n: int, seed: int = 3) -> pd.DataFrame:
    """Synthetic 5-minute OHLCV-ish frame for sample-design tests (offline)."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-01-01", periods=n, freq="5min")
    ret = 0.0003 * rng.standard_normal(n)
    price = 100 * np.exp(np.cumsum(ret))
    return pd.DataFrame(
        {
            "prices": price,
            "market_caps": price * 1e6,
            "total_volumes": 1e6 * np.exp(rng.normal(0, 0.2, n)),
        },
        index=idx,
    )


def test_short_history_reports_remediation() -> None:
    """A short 5m frame -> honest Gate B failure with a fix."""
    short = _five_minute_market(1250)  # ~1189 usable samples, design needs 1217
    result = run_quant_research(short, "bitcoin", config=QuantConfig(), auto_escalate=False)
    assert result.record["execution_status"] == "insufficient_sample"

    suff = result.record["model_validity"]["sample_sufficiency"]
    assert suff["status"] == "insufficient"
    assert suff["n_samples"] < suff["required_samples"]
    assert suff["max_feasible_folds"] < QuantConfig().n_folds
    assert suff["remediation"] and "extend the history" in suff["remediation"]


def test_default_design_fits_2500_bar_5m_frame(monkeypatch) -> None:
    """The default 5m frame runs on the default config, no escalation."""
    import crypto_quant.quant_tools as qt

    def _no_escalation(*args, **kwargs):
        raise AssertionError("escalation must not fire on the default 2500-bar 5m frame")

    monkeypatch.setattr(qt, "get_research_5m_frame", _no_escalation)

    demo = _five_minute_market(2500)  # default 5m frame -> 2439 usable samples
    result = run_quant_research(demo, "bitcoin", config=QuantConfig())
    record = result.record

    assert record["execution_status"] == "success"
    suff = record["model_validity"]["sample_sufficiency"]
    assert suff["status"] == "pass"
    assert suff["n_samples"] == 2439
    assert suff["required_samples"] == 1217  # 1000 + 12 + 200 + 5
    assert record["config"]["horizon"] == 1
    assert record["config"]["min_train_size"] == 1000
    assert record["config"]["val_size"] == 200
    assert "data_notes" not in record["data_quality"]
    oos_bars = sum(f["n_test"] for f in record["quantitative_evidence"]["fold_design"])
    assert oos_bars > 1000


def test_daily_onchain_features_keep_daily_windows_on_five_minute_grid() -> None:
    """A seven-period daily feature must not collapse to seven 5m bars."""
    market_5m = _five_minute_market(40 * 288, seed=19)
    daily_index = pd.date_range(market_5m.index.min(), periods=40, freq="D")
    stable = pd.Series(100.0 * np.exp(np.arange(40) * 0.01), index=daily_index)
    onchain_daily = pd.DataFrame({"stablecoin_supply": stable})

    panel = build_dataset(
        market_5m,
        onchain_daily,
        horizon=1,
        annualisation=105120,
        onchain_ffill_limit=288,
    )
    at_day_35 = daily_index[35]
    expected = float(np.log(stable.iloc[35] / stable.iloc[28]))
    assert panel.X_full.loc[at_day_35, "oc_stable_chg_7"] == pytest.approx(expected)
    assert panel.X_full.loc[at_day_35 + pd.Timedelta(minutes=5), "oc_stable_chg_7"] == pytest.approx(expected)


def test_fold_reduction_is_opt_in_and_disclosed() -> None:
    """Default stays strict; the opt-in lowers folds only, and says so."""
    short = _five_minute_market(1275)  # ~1214 usable: below required 1217, but 2 folds fit
    strict = run_quant_research(short, "bitcoin", config=QuantConfig(), auto_escalate=False)
    assert strict.record["execution_status"] == "insufficient_sample"

    adaptive = run_quant_research(
        short, "bitcoin", config=QuantConfig(), allow_fold_reduction=True, auto_escalate=False
    )
    assert adaptive.record["execution_status"] == "success"

    design = adaptive.record["model_validity"]["validation_design"]
    adjustment = design["fold_adjustment"]
    assert adjustment["requested_n_folds"] == 5
    assert 2 <= adjustment["adjusted_n_folds"] < 5
    # Only the fold count moved — the purge/embargo design is untouched.
    assert adaptive.record["config"]["embargo"] == 6
    assert adaptive.record["config"]["min_train_size"] == 1000
    assert adaptive.record["config"]["val_size"] == 200
    assert adaptive.record["config_fingerprint"] == adjustment["adjusted_config_fingerprint"]
    assert adaptive.record_hash  # record still complete and hashable


def test_market_source_and_notes_are_recorded() -> None:
    result = run_quant_research(
        _five_minute_market(1800),
        "bitcoin",
        config=QuantConfig(n_folds=4, min_train_size=800, val_size=200),
        market_source="binance_5m_klines",
        data_notes=["5m klines fetched from Binance public API"],
        auto_escalate=False,
    )
    assert result.record["data_quality"]["market_source"] == "binance_5m_klines"
    assert result.record["data_quality"]["data_notes"] == ["5m klines fetched from Binance public API"]


def test_short_history_escalates_to_longer_frame(monkeypatch) -> None:
    """A clearly short frame triggers one replacement attempt, fully disclosed."""
    import crypto_quant.quant_tools as qt

    longer = _five_minute_market(2500, seed=7)
    # The default config is the 5m study, so escalation uses the 5m fetcher.
    monkeypatch.setattr(qt, "get_research_5m_frame", lambda *a, **k: longer, raising=True)

    short = _five_minute_market(1250)
    result = run_quant_research(short, "bitcoin", config=QuantConfig())  # auto_escalate default
    assert result.record["execution_status"] == "success"

    dq = result.record["data_quality"]
    assert any("covers 1250 bars" in n for n in dq["data_notes"])
    assert any("escalated to 2500 bars" in n for n in dq["data_notes"])
