"""XGBoost forecasts of the three Nelson-Siegel factor changes."""

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from ..features import available_training_pairs
from ..nelson_siegel import reconstruct_yields
from ..validation import forecasting_origins, split_of_origin


def train_xgboost(x_train, y_train, params, seed=2026):
    """Fit one small regression model per Nelson-Siegel factor."""
    if len(x_train) < 36 or x_train.isna().any().any() or y_train.isna().any().any():
        raise ValueError("XGBoost needs at least 36 complete training observations")

    models = {}
    for target in y_train.columns:
        model = XGBRegressor(
            objective="reg:squarederror",
            random_state=seed,
            tree_method="hist",
            n_jobs=1,
            **params,
        )
        model.fit(x_train, y_train[target])
        models[target] = model

    return models


def predict_changes(models, current_features):
    """Predict the change in level, slope and curvature."""
    return pd.Series({
        name: float(model.predict(current_features)[0])
        for name, model in models.items()
    })


def feature_importance(models, features):
    """Average the feature importances across the three regressors."""
    importances = np.mean(
        [model.feature_importances_ for model in models.values()], axis=0
    )
    return pd.Series(importances, index=features).sort_values(ascending=False)


def xgboost_forecasts(monthly, factors, features, horizons, maturities, decay,
                      train_end, validation_end, params, refit_every, split=None):
    """Make direct 3/6-month forecasts using only labels known at each origin."""
    if not monthly.index.equals(factors.index) or not monthly.index.equals(features.index):
        raise ValueError("Monthly yields, factors and features must share the same dates")
    if refit_every <= 0:
        raise ValueError("Refit frequency must be positive")

    rows = []
    importance_rows = []

    for horizon in horizons:
        all_origins = forecasting_origins(monthly.index, horizon, train_end, validation_end)
        origins = [
            origin for origin in all_origins
            if split is None or split_of_origin(origin, train_end, validation_end) == split
        ]

        models = None

        for number, origin in enumerate(origins):
            if models is None or number % refit_every == 0:
                # At origin t, a label at s is usable only if s+h <= t.
                x_train, y_train = available_training_pairs(features, factors, horizon, origin)
                models = train_xgboost(x_train, y_train, params)

            # Features at origin t are known; target values after t are not used.
            current = features.loc[[origin]]
            changes = predict_changes(models, current)
            future_factors = factors.loc[origin].to_numpy() + changes.to_numpy()
            curve = reconstruct_yields(future_factors, maturities, decay)

            future_month = origin + horizon
            actual = monthly.loc[future_month]
            period = split_of_origin(origin, train_end, validation_end)

            for tenor, predicted_rate in zip(monthly.columns, curve):
                rows.append({
                    "model": "XGBoost",
                    "split": period,
                    "horizon": horizon,
                    "origin": origin,
                    "target_month": future_month,
                    "tenor": tenor,
                    "prediction": float(predicted_rate),
                    "actual": float(actual[tenor]),
                })

        # Importances from the last model fitted for this horizon.
        # Descriptive only: a high importance does not prove causality.
        if models is not None:
            for feature, importance in feature_importance(models, features.columns).items():
                importance_rows.append({
                    "horizon": horizon,
                    "feature": feature,
                    "importance": float(importance),
                })

    return pd.DataFrame(rows), pd.DataFrame(importance_rows)
