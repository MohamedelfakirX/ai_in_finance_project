"""Small tests for time-series preprocessing and data leakage"""

import numpy as np
import pandas as pd

from yieldcurve.features import (
    available_training_pairs,
    factor_features,
    factor_targets,
)
from yieldcurve.validation import forecasting_origins, split_of_origin


def example_factors():
    dates = pd.period_range("2010-01", periods=60, freq="M")
    values = np.arange(60, dtype=float)
    return pd.DataFrame(
        {"level": values, "slope": -values, "curvature": values / 5},
        index=dates,
    )

def test_targets_represent_the_correct_horizon():
    factors = example_factors()
    for horizon in (3, 6):
        targets = factor_targets(factors, horizon)
        assert targets.loc["2012-01", "d_level"] == horizon
        assert targets.tail(horizon).isna().all().all()

def test_features_do_not_depend_on_future_months():
    factors = example_factors()
    before = factor_features(factors)
    factors.loc["2014-12", "level"] = 9999
    after = factor_features(factors)
    pd.testing.assert_frame_equal(before.loc[:"2014-11"], after.loc[:"2014-11"])

def test_training_targets_are_known_at_forecast_time():
    factors = example_factors()
    features = factor_features(factors)
    asof = pd.Period("2013-12", freq="M")
    for horizon in (3, 6):
        x, y = available_training_pairs(features, factors, horizon, asof)
        assert len(x) > 0
        assert x.index.equals(y.index)
        assert x.index.max() + horizon <= asof
        assert not x.isna().any().any()

def test_validation_targets_do_not_cross_into_test():
    months = pd.period_range("2010-01", "2026-10", freq="M")
    for horizon in (3, 6):
        origins = forecasting_origins(months, horizon, "2017-12", "2021-12")
        validation_dates = origins[origins <= pd.Period("2021-12", freq="M")]
        assert (validation_dates + horizon <= pd.Period("2021-12", freq="M")).all()
        assert (origins + horizon <= months[-1]).all()
        assert split_of_origin(origins[0], "2017-12", "2021-12") == "validation"
        assert split_of_origin(origins[-1], "2017-12", "2021-12") == "test"
