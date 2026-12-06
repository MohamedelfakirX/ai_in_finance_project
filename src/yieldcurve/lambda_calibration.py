"""Sensitivity of yield curve forecasts to the Nelson-Siegel decay parameter."""

import numpy as np
import pandas as pd
from .nelson_siegel import estimate_factors, reconstruct_yields


def reconstruction_rmse(yields, maturities, decay):
    """Pooled reconstruction RMSE in basis points (rates in percent)."""
    factors = estimate_factors(yields, maturities, decay)
    fitted = reconstruct_yields(factors.to_numpy(), maturities, decay)
    return float(100 * np.sqrt(np.mean((yields.to_numpy() - fitted) ** 2)))


def calibrate_lambda(yields_train, maturities, grid):
    """Choose one common decay using training curves only."""
    scores = pd.DataFrame({'lambda': grid, 'rmse_bp': [
        reconstruction_rmse(yields_train, maturities, value) for value in grid
    ]})
    return float(scores.loc[scores.rmse_bp.idxmin(), 'lambda']), scores


def run_lambda_forecasts(monthly, config, decay, variant, split):
    """Reuse the original forecasting functions with only decay changed."""
    from .features import factor_features
    from .models.dns_var import dns_var_forecasts
    from .models.xgboost_model import xgboost_forecasts
    from .models.gru_model import gru_forecasts

    study, models = config['study'], config['models']
    if split not in ('validation', 'test'):
        raise ValueError('Expected validation or test')
    if split == 'validation':
        monthly = monthly.loc[:study['validation_end']]
    maturities = study['maturities_months']
    factors = estimate_factors(monthly, maturities, decay)
    features = factor_features(factors, lags=config['features']['factor_lags'],
                               volatility_window=config['features']['feature_vol_window'])
    args = (study['horizons_months'], maturities, decay,
            study['train_end'], study['validation_end'])
    dns = dns_var_forecasts(monthly, factors, *args, split=split)
    xgb, _ = xgboost_forecasts(monthly, factors, features, *args,
                              models['xgboost'], models['refit_every_months'], split=split)
    gru = gru_forecasts(monthly, factors, *args, models['gru'],
                        models['refit_every_months'], split=split)
    return pd.concat([dns, xgb, gru], ignore_index=True).assign(variant=variant, decay=decay)


def compare_forecasts(predictions):
    """Require identical dates, targets and maturities for all models."""
    keys = ['split', 'horizon', 'origin', 'target_month', 'tenor']
    expected = {(m, v) for m in ['DNS-VAR(1)', 'XGBoost', 'GRU-NS']
                for v in ['reference', 'calibrated']} | {('Random Walk', 'benchmark')}
    for split, data in predictions.groupby('split'):
        reference = data[data.model == 'Random Walk'].set_index(keys).actual.sort_index()
        if reference.empty or not reference.index.is_unique:
            raise ValueError('Missing or duplicated Random Walk predictions')
        if set(zip(data.model, data.variant)) != expected:
            raise ValueError('Missing model or variant')
        for _, part in data.groupby(['model', 'variant']):
            actual = part.set_index(keys).actual.sort_index()
            if not actual.index.equals(reference.index):
                raise ValueError('Non-comparable forecast dates or maturities')
            np.testing.assert_allclose(actual, reference, rtol=0, atol=1e-10)
            if not np.isfinite(part.prediction).all():
                raise ValueError('Invalid predicted rates')
    return True


def summarize_lambda(predictions):
    """Positive gain means lower RMSE than the original model."""
    compare_forecasts(predictions)
    data = predictions.assign(sq_error=(predictions.actual - predictions.prediction)**2)
    scores = data.groupby(['split', 'horizon', 'model', 'variant'], as_index=False).agg(
        mse=('sq_error', 'mean'), n_months=('origin', 'nunique'), decay=('decay', 'first'))
    scores['rmse_bp'] = 100 * np.sqrt(scores.pop('mse'))
    keys = ['split', 'horizon', 'model']
    ref = scores[scores.variant.isin(['reference', 'benchmark'])].set_index(keys)
    cal = scores[scores.variant == 'calibrated'].set_index(keys)
    result = ref[['n_months', 'decay', 'rmse_bp']].rename(columns={
        'decay': 'lambda_reference', 'rmse_bp': 'rmse_reference_bp'})
    result = result.join(cal[['decay', 'rmse_bp']].rename(columns={
        'decay': 'lambda_calibrated', 'rmse_bp': 'rmse_calibrated_bp'}))
    rw = result.index.get_level_values('model') == 'Random Walk'
    result.loc[rw, 'rmse_calibrated_bp'] = result.loc[rw, 'rmse_reference_bp']
    result['gain_bp'] = result.rmse_reference_bp - result.rmse_calibrated_bp
    result['gain_pct'] = 100 * result.gain_bp / result.rmse_reference_bp.replace(0, np.nan)
    return result.reset_index()
