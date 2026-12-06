"""Check VAR(1), future information and forecast alignment."""

import numpy as np
import pandas as pd

from yieldcurve.models.dns_var import dns_var_forecasts, forecast_factors
from yieldcurve.models.random_walk import random_walk_forecasts
from yieldcurve.nelson_siegel import reconstruct_yields


def sample_data():
    """Create smooth synthetic factors and consistent 10-maturity curves."""
    months = pd.period_range("2010-01", "2024-12", freq="M")
    t = np.arange(len(months))
    factors = pd.DataFrame({
        "level": 3 + 0.005 * t + 0.2 * np.sin(t / 12),
        "slope": -1.5 + 0.3 * np.cos(t / 9),
        "curvature": -0.4 + 0.4 * np.sin(t / 7),
    }, index=months)
    maturities = [3, 6, 12, 24, 36, 60, 84, 120, 240, 360]
    labels = ["3M", "6M", "1Y", "2Y", "3Y", "5Y", "7Y", "10Y", "20Y", "30Y"]
    monthly = pd.DataFrame(
        reconstruct_yields(factors.to_numpy(), maturities, 0.0609),
        index=months, columns=labels,
    )
    return monthly, factors, maturities

def test_forecast_is_finite_and_has_three_factors():
    _, factors, _ = sample_data()
    prediction = forecast_factors(factors.loc[:"2019-12"], 6)
    assert list(prediction.index) == ["level", "slope", "curvature"]
    assert np.isfinite(prediction).all()

def test_future_changes_do_not_change_a_past_forecast():
    _, factors, _ = sample_data()
    asof = pd.Period("2019-12", freq="M")
    before = forecast_factors(factors.loc[:asof], 3)
    factors.loc["2020-01":, "level"] += 100
    after = forecast_factors(factors.loc[:asof], 3)
    pd.testing.assert_series_equal(before, after)

def test_dns_and_random_walk_evaluate_exactly_the_same_dates():
    monthly, factors, maturities = sample_data()
    kwargs = {"train_end": "2017-12", "validation_end": "2021-12", "split": "validation"}
    dns = dns_var_forecasts(monthly, factors, [3, 6], maturities, 0.0609, **kwargs)
    rw = random_walk_forecasts(monthly, [3, 6], **kwargs)
    keys = ["split", "horizon", "origin", "target_month", "tenor"]
    pd.testing.assert_frame_equal(dns[keys], rw[keys])
    assert np.isfinite(dns["prediction"]).all()
    assert (dns["target_month"] <= pd.Period("2021-12", freq="M")).all()

def test_missing_factor_history_is_rejected():
    _, factors, _ = sample_data()
    factors.loc["2015-01", "slope"] = np.nan
    try:
        forecast_factors(factors.loc[:"2019-12"], 3)
        raise AssertionError("Missing values should trigger a ValueError")
    except ValueError as error:
        assert "missing" in str(error).lower()
