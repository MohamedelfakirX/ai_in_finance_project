"""Build Nelson-Siegel features, targets and GRU sequences without look-ahead bias."""

import numpy as np
import pandas as pd


def factor_features(factors, lags=(1, 3, 6, 12), volatility_window=6):
    """Create features using only information available at each month."""
    features = pd.DataFrame(index=factors.index)

    for name in factors.columns:
        # Current factor and its values in previous months.
        features[f"{name}_now"] = factors[name]
        for lag in lags:
            features[f"{name}_lag{lag}"] = factors[name].shift(lag)

        # Recent changes and volatility, using past and current observations.
        features[f"{name}_delta1"] = factors[name].diff(1)
        features[f"{name}_delta3"] = factors[name].diff(3)
        features[f"{name}_vol{volatility_window}"] = (
            factors[name].diff().rolling(volatility_window).std()
        )

    # Missing values at the start are normal: we do not fill them with future data.
    return features


def factor_targets(factors, horizon):
    """Return the changes in Nelson-Siegel factors between t and t+h."""
    if horizon <= 0:
        raise ValueError("Forecast horizon must be positive")

    targets = factors.shift(-horizon) - factors
    targets.columns = [f"d_{name}" for name in factors.columns]
    return targets


def available_training_pairs(features, factors, horizon, asof):
    """Keep training examples whose future targets are known by date 'asof'."""
    targets = factor_targets(factors, horizon)

    # Example: for h=6 and asof=2022-01, 2021-12 cannot be used
    # for training because its future target (2022-06) is unknown.
    known_target = features.index + horizon <= asof
    complete_rows = features.notna().all(axis=1) & targets.notna().all(axis=1)
    valid = known_target & complete_rows

    return features.loc[valid], targets.loc[valid]


def factor_sequences(factors, horizon, asof, sequence_length):
    """Build GRU samples using only future targets known by date 'asof'."""
    if horizon <= 0 or sequence_length <= 0:
        raise ValueError("Horizon and sequence length must be positive")

    asof = pd.Period(asof, freq="M")
    values = factors.to_numpy(dtype=float)
    sequences, targets, dates = [], [], []

    for end in range(sequence_length - 1, len(factors) - horizon):
        origin = factors.index[end]
        if origin + horizon > asof:
            break  # The future target would not yet be observable.

        sequences.append(values[end - sequence_length + 1:end + 1])
        targets.append(values[end + horizon] - values[end])
        dates.append(origin)

    if not sequences:
        raise ValueError("Not enough observed history to create GRU sequences")

    return np.stack(sequences), np.stack(targets), pd.PeriodIndex(dates, freq="M")
