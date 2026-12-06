"""Tests for the Random Walk benchmark and forecasting accuracy."""

import numpy as np
import pandas as pd

from yieldcurve.metrics import rmse_bp, summarize_forecasts
from yieldcurve.models.random_walk import predict, random_walk_forecasts


def sample_yields():
    months = pd.period_range("2016-01", "2024-12", freq="M")
    values = np.arange(len(months)) * 0.01
    return pd.DataFrame(
        {"3M": 1.0 + values, "10Y": 2.0 + values}, index=months
    )


def test_random_walk_copies_the_observed_curve():
    current = pd.Series({"3M": 1.2, "10Y": 3.1})
    result = predict(current)
    pd.testing.assert_series_equal(result, current)
    assert result is not current


def test_forecasts_use_only_current_yields():
    monthly = sample_yields()
    earlier = random_walk_forecasts(monthly, [3], "2019-12", "2021-12")

    # Change the observed curve three months later: today's forecast is unchanged.
    monthly.loc["2022-04", "10Y"] += 10
    changed = random_walk_forecasts(monthly, [3], "2019-12", "2021-12")

    origin = pd.Period("2022-01", freq="M")
    row = (earlier["origin"] == origin) & (earlier["tenor"] == "10Y")
    assert earlier.loc[row, "prediction"].iloc[0] == changed.loc[row, "prediction"].iloc[0]
    assert earlier.loc[row, "actual"].iloc[0] != changed.loc[row, "actual"].iloc[0]


def test_validation_never_uses_test_targets():
    monthly = sample_yields()
    forecasts = random_walk_forecasts(monthly, [3, 6], "2019-12", "2021-12")

    assert (forecasts["target_month"] == forecasts["origin"] + forecasts["horizon"]).all()
    assert (forecasts["target_month"] <= monthly.index[-1]).all()
    validation = forecasts.loc[forecasts["split"] == "validation"]
    assert (validation["target_month"] <= pd.Period("2021-12", freq="M")).all()


def test_rmse_is_measured_in_basis_points():
    observed = np.array([3.0, 4.0])
    predicted = np.array([3.1, 3.9])
    assert np.isclose(rmse_bp(observed, predicted), 10)


def test_summary_has_all_horizons_and_maturities():
    forecasts = random_walk_forecasts(sample_yields(), [3, 6], "2019-12", "2021-12")
    by_tenor, overall = summarize_forecasts(forecasts)

    assert len(overall) == 4  # Two splits times two horizons
    assert len(by_tenor) == 8  # Two maturities per split and horizon
    assert (overall["rmse_bp"] >= 0).all()
