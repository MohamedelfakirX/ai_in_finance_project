"""Tests for monetary policy regimes and regime-specific RMSE."""

import numpy as np
import pandas as pd
import pytest

from yieldcurve.regimes import (
    monthly_fed_funds,
    classify_monetary_regimes,
    attach_monetary_regimes,
    summarize_regime_forecasts,
    regime_rmse_by_maturity,
)


def sample_daily_fed_funds():
    months = pd.date_range("2021-01-31", periods=12, freq="ME")
    levels = [1.0, 1.0, 1.0, 1.0, 1.2, 1.3, 1.6, 1.7, 1.0, 0.8, 0.1, 0.1]
    return pd.Series(levels, index=months, name="DFF")


def test_monthly_sampling_takes_last_observed_value():
    daily = pd.Series(
        [1.0, 1.2, 1.3, np.nan, 1.5],
        index=pd.to_datetime(["2021-01-10", "2021-01-29", "2021-02-10",
                              "2021-02-28", "2021-03-15"]),
    )
    monthly = monthly_fed_funds(daily)

    assert monthly.loc["2021-01"] == 1.2
    assert monthly.loc["2021-02"] == 1.3
    assert monthly.loc["2021-03"] == 1.5


def test_regimes_follow_lagged_changes_and_thresholds():
    daily = sample_daily_fed_funds()
    months = daily.index.to_period("M")
    history = classify_monetary_regimes(daily, months, 3, 1, 0.20)

    # At August 2021, compare July (1.6) with April (1.0).
    assert np.isclose(history.loc["2021-08", "change_pp"], 0.6)
    assert history.loc["2021-08", "regime"] == "Tightening"
    # At December 2021, compare November (0.1) with August (1.7).
    assert history.loc["2021-12", "regime"] == "Easing"
    assert history.loc["2021-01", "regime"] == "Unknown"


def test_changes_at_origin_do_not_change_past_regime():
    daily = sample_daily_fed_funds()
    months = daily.index.to_period("M")
    before = classify_monetary_regimes(daily, months, 3, 1, 0.20)

    # Changing August and later must not alter the regime known at August.
    daily.loc["2021-08-31"] = 10.0
    after = classify_monetary_regimes(daily, months, 3, 1, 0.20)
    assert before.loc["2021-08", "regime"] == after.loc["2021-08", "regime"]
    assert before.loc["2021-08", "change_pp"] == after.loc["2021-08", "change_pp"]


def test_regime_rmse_counts_months_not_tenors_or_models():
    origins = [pd.Period("2021-08", freq="M"), pd.Period("2021-09", freq="M")]
    rows = []
    for origin in origins:
        for model in ["Random Walk", "DNS-VAR(1)", "XGBoost", "GRU-NS"]:
            for tenor in ["3M", "10Y"]:
                rows.append({
                    "origin": origin, "target_month": origin + 3,
                    "split": "test", "horizon": 3, "model": model,
                    "tenor": tenor, "actual": 3.0, "prediction": 2.9,
                })
    predictions = pd.DataFrame(rows)
    daily = sample_daily_fed_funds()
    history = classify_monetary_regimes(daily, daily.index.to_period("M"), 3, 1, 0.20)
    enriched = attach_monetary_regimes(predictions, history)
    metrics, counts = summarize_regime_forecasts(enriched)
    by_maturity = regime_rmse_by_maturity(enriched)

    assert set(enriched["regime"]) == {"Tightening"}
    assert counts["n_months"].iloc[0] == 2
    assert (metrics["n_months"] == 2).all()
    assert (by_maturity["n_months"] == 2).all()
    assert np.allclose(metrics["rmse_bp"], 10)


def test_unknown_regimes_are_not_silently_evaluated():
    data = pd.DataFrame({
        "origin": ["2021-01"], "target_month": ["2021-04"],
        "split": ["test"], "horizon": [3], "model": ["Random Walk"],
        "tenor": ["3M"], "actual": [2.0], "prediction": [2.1],
    })
    daily = sample_daily_fed_funds()
    history = classify_monetary_regimes(daily, daily.index.to_period("M"), 3, 1, 0.20)
    with pytest.raises(ValueError, match="Regime not available"):
        attach_monetary_regimes(data, history)
