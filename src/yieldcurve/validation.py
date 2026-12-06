"""Chronological training, validation and test periods"""

import pandas as pd


def split_of_origin(month, train_end, validation_end):
    """Identify the period containing a forecasting origin"""

    if month <= pd.Period(train_end, freq="M"):
        return "train"
    if month <= pd.Period(validation_end, freq="M"):
        return "validation"
    return "test"

def forecasting_origins(index, horizon, train_end, validation_end):
    """Return valid forecast dates for validation and testing"""

    if horizon <= 0:
        raise ValueError("Forecast horizon must be positive")
    train_end = pd.Period(train_end, freq="M")
    validation_end = pd.Period(validation_end, freq="M")
    origins = index[(index > train_end) & (index + horizon <= index[-1])]
    valid_validation = (origins > validation_end) | (origins + horizon <= validation_end)
    return origins[valid_validation]
