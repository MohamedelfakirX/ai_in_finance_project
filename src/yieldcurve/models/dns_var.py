"""Dynamic Nelson-Siegel: forecast the three factors with a VAR(1)"""

import pandas as pd
from statsmodels.tsa.api import VAR

from ..nelson_siegel import reconstruct_yields
from ..validation import forecasting_origins, split_of_origin


def fit_var(history):
    """Estimate one monthly VAR(1) on the three observed factors"""

    if len(history) < 36:
        raise ValueError("VAR requires at least 36 months of history")
    if history.isna().any().any():
        raise ValueError("Nelson-Siegel factors cannot contain missing values")
    return VAR(history).fit(1, trend="c")

def forecast_factors(history, horizon):
    """Fit VAR(1) on the observed history and forecast h months ahead"""
    if horizon <= 0:
        raise ValueError("Forecast horizon must be positive")
    fitted = fit_var(history)
    future = fitted.forecast(history.to_numpy()[-1:], steps=horizon)[-1]
    return pd.Series(future, index=history.columns)

def dns_var_forecasts(monthly, factors, horizons, maturities, decay,
                      train_end, validation_end, split=None):
    """Forecast 10 yields at 3/6 months from recursively predicted factors"""

    if not monthly.index.equals(factors.index):
        raise ValueError("Monthly yields and factors must use the same dates")
    rows = []
    for horizon in horizons:
        origins = forecasting_origins(monthly.index, horizon, train_end, validation_end)
        for origin in origins:
            period = split_of_origin(origin, train_end, validation_end)
            if split is not None and period != split:
                continue
            history = factors.loc[:origin]
            predicted_factors = forecast_factors(history, horizon)
            # Convert predicted level, slope and curvature into 10 yields.
            curve = reconstruct_yields(predicted_factors.to_numpy(), maturities, decay)
            target_month = origin + horizon
            actual = monthly.loc[target_month]
            for tenor, prediction in zip(monthly.columns, curve):
                rows.append({
                    "model": "DNS-VAR(1)",
                    "split": period,
                    "horizon": horizon,
                    "origin": origin,
                    "target_month": target_month,
                    "tenor": tenor,
                    "prediction": float(prediction),
                    "actual": float(actual[tenor]),
                })
    return pd.DataFrame(rows)
