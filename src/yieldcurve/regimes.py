"""Describe monetary regimes using only past effective Fed Funds rates."""

import pandas as pd

from .metrics import rmse_bp


def monthly_fed_funds(daily):
    """Keep the last published Fed Funds observation in each month"""

    if not isinstance(daily.index, pd.DatetimeIndex):
        raise ValueError("Daily Fed Funds dates must be a DatetimeIndex")  # noqa: TRY004
    monthly = daily.sort_index().resample("ME").last()
    monthly.index = monthly.index.to_period("M")
    monthly.name = "DFF"
    return monthly

def classify_monetary_regimes(daily, months, lookback, publication_lag, threshold_pp):
    """Classify each origin from rates available at least one month earlier"""

    if lookback < 1 or publication_lag < 1 or threshold_pp <= 0:
        raise ValueError("Regime parameters must be positive")
    dff = monthly_fed_funds(daily)
    known = dff.shift(publication_lag)
    change = known - known.shift(lookback)
    history = pd.DataFrame(index=months)
    history["dff_monthly"] = dff.reindex(months)
    history["dff_known_at_origin"] = known.reindex(months)
    history["change_pp"] = change.reindex(months)
    history["regime"] = "Stable"
    history.loc[history["change_pp"] > threshold_pp, "regime"] = "Tightening"
    history.loc[history["change_pp"] < -threshold_pp, "regime"] = "Easing"
    history.loc[history["change_pp"].isna(), "regime"] = "Unknown"
    history.index.name = "Month"
    return history

def attach_monetary_regimes(predictions, regime_history):
    """Add the regime known at each FORECAST ORIGIN, not at the target date"""

    enriched = predictions.copy()
    enriched["origin"] = pd.PeriodIndex(enriched["origin"].astype(str), freq="M")
    enriched["target_month"] = pd.PeriodIndex(
        enriched["target_month"].astype(str), freq="M"
    )
    enriched["regime"] = enriched["origin"].map(regime_history["regime"])

    if enriched["regime"].isna().any() or (enriched["regime"] == "Unknown").any():
        raise ValueError("Regime not available for some forecast origins")
    return enriched

def summarize_regime_forecasts(predictions):
    """Compute RMSE and sample sizes for each regime, split and horizon"""

    metric_rows = []
    for (split, horizon, regime, model), group in predictions.groupby(
        ["split", "horizon", "regime", "model"]
    ):
        metric_rows.append({
            "split": split,
            "horizon": horizon,
            "regime": regime,
            "model": model,
            "n_months": group["origin"].nunique(),
            "rmse_bp": rmse_bp(group["actual"], group["prediction"]),
        })
    # Each origin must count once, not 4 models x 10 maturities times.
    distinct = predictions[["split", "horizon", "origin", "regime"]].drop_duplicates()
    counts = (
        distinct.groupby(["split", "horizon", "regime"])
        .size()
        .rename("n_months")
        .reset_index()
    )
    return pd.DataFrame(metric_rows), counts

def regime_rmse_by_maturity(predictions):
    """Compare all ten maturities within each monetary policy regime"""

    rows = []
    for (split, horizon, regime, tenor, model), group in predictions.groupby(
        ["split", "horizon", "regime", "tenor", "model"]
    ):
        rows.append({
            "split": split,
            "horizon": horizon,
            "regime": regime,
            "tenor": tenor,
            "model": model,
            "n_months": group["origin"].nunique(),
            "rmse_bp": rmse_bp(group["actual"], group["prediction"]),
        })
    return pd.DataFrame(rows)
