"""Final-evaluation tests: fair comparisons, RMSE units and test boundaries."""

import numpy as np
import pandas as pd
import pytest

from yieldcurve.metrics import rmse_bp, summarize_forecasts, verify_comparable_forecasts
from yieldcurve.validation import forecasting_origins, split_of_origin


MODELS = ["Random Walk", "DNS-VAR(1)", "XGBoost", "GRU-NS"]


def example_predictions():
    rows = []
    for split, origin in [("validation", "2021-06"), ("test", "2022-01")]:
        origin = pd.Period(origin, freq="M")
        for horizon in [3, 6]:
            for model in MODELS:
                for tenor in ["3M", "10Y"]:
                    rows.append({
                        "split": split, "horizon": horizon,
                        "origin": origin, "target_month": origin + horizon,
                        "tenor": tenor, "model": model,
                        "actual": 3.0, "prediction": 2.9,
                    })
    return pd.DataFrame(rows)


def test_rmse_is_in_basis_points():
    assert np.isclose(rmse_bp([3.0, 4.0], [3.1, 3.9]), 10.0)


def test_metrics_contain_rmse_only():
    frame = example_predictions()
    assert verify_comparable_forecasts(frame, MODELS)
    by_maturity, overall = summarize_forecasts(frame)

    assert "mae_bp" not in overall.columns
    assert "mae_bp" not in by_maturity.columns
    assert set(overall["split"]) == {"validation", "test"}
    assert set(overall["horizon"]) == {3, 6}
    assert np.allclose(overall["rmse_bp"], 10.0)


def test_comparison_rejects_missing_models_and_duplicate_forecasts():
    frame = example_predictions()
    with pytest.raises(ValueError, match="missing"):
        verify_comparable_forecasts(frame[frame["model"] != "XGBoost"], MODELS)

    duplicate = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="Duplicate"):
        verify_comparable_forecasts(duplicate, MODELS)


def test_comparison_rejects_inconsistent_real_yields():
    frame = example_predictions()
    row = frame.index[(frame["model"] == "XGBoost") & (frame["split"] == "test")][0]
    frame.loc[row, "actual"] = 9.0
    with pytest.raises(ValueError, match="Different observed"):
        verify_comparable_forecasts(frame, MODELS)


def test_held_out_test_origins_and_targets_are_chronological():
    months = pd.period_range("2006-01", "2026-10", freq="M")
    for horizon in [3, 6]:
        origins = forecasting_origins(months, horizon, "2017-12", "2021-12")
        validation = [t for t in origins if split_of_origin(t, "2017-12", "2021-12") == "validation"]
        test = [t for t in origins if split_of_origin(t, "2017-12", "2021-12") == "test"]

        assert max(t + horizon for t in validation) <= pd.Period("2021-12", freq="M")
        assert min(test) == pd.Period("2022-01", freq="M")
        assert max(t + horizon for t in test) <= months[-1]
        assert len(test) == 58 - horizon  # 55 dates at h=3, 52 at h=6.
