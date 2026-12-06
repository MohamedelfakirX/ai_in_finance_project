"""Random Walk benchmark: tomorrow's curve equals today's curve."""

import pandas as pd

from ..validation import forecasting_origins, split_of_origin


def predict(current_curve):
    """Predict that every maturity keeps its current yield"""
    return current_curve.copy()

def random_walk_forecasts(monthly, horizons, train_end, validation_end, split=None):
    """Prepare forecasts for validation, test, or both if split is None"""
    rows = []
    for horizon in horizons:
        origins = forecasting_origins(
            monthly.index, horizon, train_end, validation_end
        )
        for origin in origins:
            period = split_of_origin(origin, train_end, validation_end)
            if split is not None and period != split:
                continue
            future_month = origin + horizon
            forecast = predict(monthly.loc[origin])
            actual = monthly.loc[future_month]
            for tenor in monthly.columns:
                rows.append({
                    "model": "Random Walk",
                    "split": period,
                    "horizon": horizon,
                    "origin": origin,
                    "target_month": future_month,
                    "tenor": tenor,
                    "prediction": float(forecast[tenor]),
                    "actual": float(actual[tenor]),
                })
    return pd.DataFrame(rows)
