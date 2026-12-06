import numpy as np
import pandas as pd
import pytest
from yieldcurve.nelson_siegel import reconstruct_yields
from yieldcurve.lambda_calibration import (
    reconstruction_rmse, calibrate_lambda, compare_forecasts, summarize_lambda,
)


def test_calibration_recovers_known_decay():
    maturities = [3, 6, 12, 24, 36, 60, 84, 120, 240, 360]
    beta = np.array([[4., -2., 1.], [3., 1., -1.], [2., -1., 3.]])
    yields = pd.DataFrame(reconstruct_yields(beta, maturities, .04))
    decay, _ = calibrate_lambda(yields, maturities, [.03, .04, .06])
    assert decay == .04
    assert reconstruction_rmse(yields, maturities, decay) < 1e-8


def sample_predictions():
    rows = []
    for model in ['Random Walk', 'DNS-VAR(1)', 'XGBoost', 'GRU-NS']:
        variants = ['benchmark'] if model == 'Random Walk' else ['reference', 'calibrated']
        for variant in variants:
            for tenor in ['3M', '10Y']:
                rows.append(dict(split='validation', horizon=3, model=model,
                                 variant=variant, origin='2020-01', target_month='2020-04',
                                 tenor=tenor, actual=4.,
                                 prediction=3.5 if variant == 'calibrated' else 3.,
                                 decay={'benchmark': np.nan, 'reference': .0609,
                                        'calibrated': .04}[variant]))
    return pd.DataFrame(rows)


def test_rmse_and_gain_in_basis_points():
    result = summarize_lambda(sample_predictions()).set_index('model')
    assert result.loc['XGBoost', 'rmse_reference_bp'] == 100
    assert result.loc['XGBoost', 'rmse_calibrated_bp'] == 50
    assert result.loc['XGBoost', 'gain_pct'] == 50
    assert result.loc['Random Walk', 'gain_pct'] == 0


def test_reject_missing_forecast():
    with pytest.raises(ValueError):
        compare_forecasts(sample_predictions().iloc[:-1])


def test_reject_different_observed_targets():
    data = sample_predictions()
    data.loc[data.index[-1], 'actual'] = 5.
    with pytest.raises(AssertionError):
        compare_forecasts(data)


def test_reject_missing_variant():
    data = sample_predictions()
    with pytest.raises(ValueError):
        compare_forecasts(data[data.variant != 'calibrated'])
