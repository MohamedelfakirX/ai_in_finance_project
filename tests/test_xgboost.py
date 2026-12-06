"""Tests for supervised XGBoost forecasts with chronological information"""

import numpy as np
import pandas as pd

from yieldcurve.features import available_training_pairs, factor_features
from yieldcurve.models.random_walk import random_walk_forecasts
from yieldcurve.models.xgboost_model import (
    predict_changes,
    train_xgboost,
    xgboost_forecasts,
)
from yieldcurve.nelson_siegel import estimate_factors, reconstruct_yields

PARAMS = {"n_estimators": 6, "max_depth": 2, "learning_rate": 0.1}
MATURITIES = [3, 6, 12, 24, 36, 60, 84, 120, 240, 360]
TENORS = ["3M", "6M", "1Y", "2Y", "3Y", "5Y", "7Y", "10Y", "20Y", "30Y"]

def sample_data():
    months = pd.period_range("2010-01", "2024-12", freq="M")
    t = np.arange(len(months))
    factors = pd.DataFrame({
        "level": 3.0 + 0.004 * t + 0.2 * np.sin(t / 10),
        "slope": -1.5 + 0.2 * np.cos(t / 8),
        "curvature": -0.3 + 0.3 * np.sin(t / 7),
    }, index=months)
    monthly = pd.DataFrame(
        reconstruct_yields(factors.to_numpy(), MATURITIES, 0.0609),
        index=months, columns=TENORS,
    )
    return monthly, factors, factor_features(factors)

def test_three_models_predict_three_factor_changes():
    _, factors, features = sample_data()
    X, y = available_training_pairs(features, factors, 3, pd.Period("2018-01", freq="M"))
    models = train_xgboost(X, y, PARAMS)
    changes = predict_changes(models, features.loc[["2018-01"]])
    assert len(models) == 3
    assert list(changes.index) == ["d_level", "d_slope", "d_curvature"]
    assert np.isfinite(changes).all()

def test_training_labels_are_known_before_forecast():
    _, factors, features = sample_data()
    origin = pd.Period("2018-01", freq="M")
    for horizon in (3, 6):
        X, y = available_training_pairs(features, factors, horizon, origin)
        assert (X.index + horizon <= origin).all()
        assert X.index.equals(y.index)

def test_xgboost_and_random_walk_have_matching_validation_dates():
    monthly, factors, features = sample_data()
    options = {"train_end": "2017-12", "validation_end": "2021-12", "split": "validation"}
    forecasts, importance = xgboost_forecasts(
        monthly, factors, features, [3, 6], MATURITIES, 0.0609,
        params=PARAMS, refit_every=12, **options
    )
    rw = random_walk_forecasts(monthly, [3, 6], **options)
    keys = ["split", "horizon", "origin", "target_month", "tenor"]
    pd.testing.assert_frame_equal(forecasts[keys], rw[keys])
    assert np.isfinite(forecasts["prediction"]).all()
    assert set(importance["horizon"]) == {3, 6}
    assert (forecasts["target_month"] <= pd.Period("2021-12", freq="M")).all()

def test_changing_future_yields_does_not_change_a_past_prediction():
    monthly, factors, features = sample_data()
    options = {"train_end": "2017-12", "validation_end": "2021-12", "split": "validation"}
    before, _ = xgboost_forecasts(
        monthly, factors, features, [3], MATURITIES, 0.0609,
        params=PARAMS, refit_every=12, **options
    )
    monthly.loc["2018-04", "10Y"] += 10
    factors = estimate_factors(monthly, MATURITIES, 0.0609)
    features = factor_features(factors)
    after, _ = xgboost_forecasts(
        monthly, factors, features, [3], MATURITIES, 0.0609,
        params=PARAMS, refit_every=12, **options
    )
    origin = pd.Period("2018-01", freq="M")
    row = (before["origin"] == origin) & (before["tenor"] == "10Y")
    assert np.isclose(
        before.loc[row, "prediction"].iloc[0],
        after.loc[row, "prediction"].iloc[0],
        atol=1e-10,
    )
    assert before.loc[row, "actual"].iloc[0] != after.loc[row, "actual"].iloc[0]
