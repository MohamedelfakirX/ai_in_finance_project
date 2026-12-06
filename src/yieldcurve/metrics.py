"""Forecast accuracy measures, in basis points (bp)"""

import numpy as np
import pandas as pd


def rmse_bp(actual, predicted):
    """Root mean squared error in bp, with yields given in percent"""
    errors = np.asarray(actual) - np.asarray(predicted)
    return float(np.sqrt(np.mean(errors ** 2)) * 100)

def summarize_forecasts(predictions):
    """Summarize forecasts for each maturity and the whole yield curve"""
    maturity_rows = []
    for (split, horizon, tenor, model), part in predictions.groupby(
        ["split", "horizon", "tenor", "model"]
    ):
        maturity_rows.append({
            "split": split,
            "horizon": horizon,
            "tenor": tenor,
            "model": model,
            "n_months": len(part),
            "rmse_bp": rmse_bp(part["actual"], part["prediction"]),
        })
    overall_rows = []
    for (split, horizon, model), part in predictions.groupby(
        ["split", "horizon", "model"]
    ):
        overall_rows.append({
            "split": split,
            "horizon": horizon,
            "model": model,
            "n_months": part["origin"].nunique(),
            "rmse_bp": rmse_bp(part["actual"], part["prediction"]),
        })
    return pd.DataFrame(maturity_rows), pd.DataFrame(overall_rows)

def verify_comparable_forecasts(predictions, models):
    """Ensure models use exactly the same dates, maturities and actual yields."""
    keys = ["origin", "target_month", "tenor"]
    unique_keys = ["split", "horizon", "model", *keys]

    if predictions.empty or predictions[unique_keys].isna().any().any():
        raise ValueError("Missing forecast dates, maturities or model names")
    if predictions.duplicated(unique_keys).any():
        raise ValueError("Duplicate forecasts were found")
    if not np.isfinite(predictions[["actual", "prediction"]].to_numpy()).all():
        raise ValueError("Forecasts contain missing or infinite yields")

    for (split, horizon), part in predictions.groupby(["split", "horizon"]):
        if set(part["model"]) != set(models):
            raise ValueError(f"Some models are missing in {split}, h={horizon}")

        baseline = part[part["model"] == "Random Walk"].sort_values(keys)
        for model in models:
            other = part[part["model"] == model].sort_values(keys)
            if not other[keys].reset_index(drop=True).equals(baseline[keys].reset_index(drop=True)):
                raise ValueError(f"Different forecast dates or maturities for {model}")
            if not np.allclose(other["actual"], baseline["actual"], rtol=0, atol=1e-10):
                raise ValueError(f"Different observed target yields for {model}")

    return True
