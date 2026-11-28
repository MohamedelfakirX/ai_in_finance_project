"""Tests for GRU sequences, scaling, reproducibility and chronological forecasts."""

import numpy as np
import pandas as pd

from yieldcurve.features import factor_sequences
from yieldcurve.models.gru_model import FactorGRU, gru_forecasts
from yieldcurve.models.random_walk import random_walk_forecasts
from yieldcurve.nelson_siegel import estimate_factors, reconstruct_yields

PARAMS = {
    "sequence_length": 12,
    "hidden_size": 8,
    "dropout": 0.1,
    "max_epochs": 12,
    "patience": 4,
    "learning_rate": 0.005,
    "weight_decay": 0.01,
    "batch_size": 16,
    "seed": 2026,
}
MATURITIES = [3, 6, 12, 24, 36, 60, 84, 120, 240, 360]
TENORS = ["3M", "6M", "1Y", "2Y", "3Y", "5Y", "7Y", "10Y", "20Y", "30Y"]

def sample_data():
    months = pd.period_range("2010-01", "2024-12", freq="M")
    t = np.arange(len(months))
    factors = pd.DataFrame({
        "level": 3 + 0.004 * t + 0.2 * np.sin(t / 10),
        "slope": -1.5 + 0.2 * np.cos(t / 8),
        "curvature": -0.3 + 0.3 * np.sin(t / 7),
    }, index=months)
    monthly = pd.DataFrame(
        reconstruct_yields(factors.to_numpy(), MATURITIES, 0.0609),
        index=months, columns=TENORS,
    )
    return monthly, factors

def test_sequences_include_only_known_targets():
    _, factors = sample_data()
    asof = pd.Period("2018-01", freq="M")
    for horizon in [3, 6]:
        x, y, dates = factor_sequences(factors, horizon, asof, 12)
        assert x.shape == (len(y), 12, 3)
        assert y.shape == (len(y), 3)
        assert (dates + horizon <= asof).all()
        np.testing.assert_allclose(x[-1, -1], factors.loc[dates[-1]].to_numpy())

def test_scalers_use_training_subset_only():
    _, factors = sample_data()
    x, y, _ = factor_sequences(factors, 6, pd.Period("2018-01", freq="M"), 12)
    x[-1] += 1000  # Simulate a very extreme internal-validation observation.
    y[-1] += 1000
    model = FactorGRU(PARAMS).fit(x, y, horizon=6)
    np.testing.assert_allclose(model.scaler_x.mean_, x[:model.n_train].reshape(-1, 3).mean(axis=0))
    np.testing.assert_allclose(model.scaler_y.mean_, y[:model.n_train].mean(axis=0))
    assert model.purge_months == 6
    assert len(model.train_losses) == len(model.validation_losses)
    assert 1 <= model.best_epoch <= len(model.train_losses)

def test_trained_weights_can_be_reloaded_without_retraining(tmp_path):
    _, factors = sample_data()
    x, y, _ = factor_sequences(factors, 3, pd.Period("2018-01", freq="M"), 12)
    model = FactorGRU(PARAMS).fit(x, y, horizon=3)
    original = model.predict_change(factors.loc[:"2018-01"].tail(12).to_numpy())
    path = model.save_checkpoint(tmp_path / "gru_h3.pt", horizon=3, trained_asof="2018-01")
    restored = FactorGRU.load_checkpoint(path)
    reloaded = restored.predict_change(factors.loc[:"2018-01"].tail(12).to_numpy())
    np.testing.assert_allclose(original, reloaded, atol=1e-6)
    assert restored.architecture()["trainable_parameters"] > 0
    assert restored.best_epoch == model.best_epoch

def test_gru_forecasts_match_random_walk_validation_dates():
    monthly, factors = sample_data()
    options = {"train_end": "2017-12", "validation_end": "2018-06", "split": "validation"}
    forecasts = gru_forecasts(
        monthly, factors, [3], MATURITIES, 0.0609,
        params=PARAMS, refit_every=12, **options,
    )
    rw = random_walk_forecasts(monthly, [3], **options)
    keys = ["split", "horizon", "origin", "target_month", "tenor"]
    pd.testing.assert_frame_equal(forecasts[keys], rw[keys])
    assert np.isfinite(forecasts["prediction"]).all()
    assert (forecasts["target_month"] <= pd.Period("2018-06", freq="M")).all()

def test_changing_future_yield_does_not_change_past_gru_forecast():
    monthly, factors = sample_data()
    options = {"train_end": "2017-12", "validation_end": "2018-06", "split": "validation"}
    before = gru_forecasts(
        monthly, factors, [3], MATURITIES, 0.0609,
        params=PARAMS, refit_every=12, **options,
    )
    monthly.loc["2018-04", "10Y"] += 10
    factors_after = estimate_factors(monthly, MATURITIES, 0.0609)
    after = gru_forecasts(
        monthly, factors_after, [3], MATURITIES, 0.0609,
        params=PARAMS, refit_every=12, **options,
    )
    origin = pd.Period("2018-01", freq="M")
    rows = (before["origin"] == origin) & (before["tenor"] == "10Y")
    np.testing.assert_allclose(before.loc[rows, "prediction"], after.loc[rows, "prediction"], atol=1e-6)
    assert before.loc[rows, "actual"].iloc[0] != after.loc[rows, "actual"].iloc[0]
