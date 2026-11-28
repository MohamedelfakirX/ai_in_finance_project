"""Create and save project figures in results/figures/."""

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from .config import project_path

PALETTE = {
    "Random Walk": "#7b8597",
    "DNS-VAR(1)": "#177f76",
    "XGBoost": "#f1a742",
    "GRU-NS": "#5f6ede",
}

def _save(filename):
    """Save the current figure and close it to free memory"""
    file = project_path("results", "figures", filename)
    plt.tight_layout()
    plt.savefig(file, dpi=160, bbox_inches="tight")
    plt.close()
    return file

# ---------------------------------------------------------------------------
# 01 DATA EXPLORATION
# ---------------------------------------------------------------------------

def missing_values_chart(daily):
    """Percentage of missing observations by maturity"""
    percent = daily.isna().mean() * 100
    ax = percent.plot.bar(figsize=(10, 4), color="#2668A5")
    ax.set(title="Missing values by maturity", xlabel="Maturity", ylabel="Missing observations (%)")
    ax.tick_params(axis="x", rotation=0)
    ax.grid(axis="y", alpha=0.2)
    return _save("01_missing_values.png")

def missing_calendar_chart(daily):
    """Count dates with all yields missing, by year"""
    missing_dates = daily.index[daily.isna().all(axis=1)]
    weekdays = missing_dates[missing_dates.dayofweek < 5]
    counts = pd.Series(weekdays.year).value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(11, 4))  # noqa: RUF059
    counts.plot.bar(ax=ax, color="#2668A5")
    ax.set(title="Weekdays without published yields, by year", xlabel="Year", ylabel="Number of dates")
    ax.tick_params(axis="x", rotation=45)
    ax.grid(axis="y", alpha=0.2)
    return _save("01_missing_calendar.png")

def missing_weekday_year_chart(daily):
    """Show missing weekdays by year and day of the week"""
    missing_dates = daily.index[daily.isna().all(axis=1)]
    weekdays = missing_dates[missing_dates.dayofweek < 5]
    calendar = pd.DataFrame({
        "Year": weekdays.year,
        "Day": weekdays.day_name(),
    })
    order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
    counts = pd.crosstab(calendar["Year"], calendar["Day"])
    counts = counts.reindex(columns=order, fill_value=0)
    ax = counts.plot.bar(figsize=(13, 5), width=0.8)
    ax.set(title="Missing weekdays by year and day of the week",
           xlabel="Year", ylabel="Number of dates")
    ax.tick_params(axis="x", rotation=45)
    ax.legend(title="Day", fontsize=8)
    ax.grid(axis="y", alpha=0.2)
    return _save("01_missing_weekdays_by_year.png")

def historical_yields(monthly):
    """Plot the historical evolution of all ten maturities together"""
    fig, ax = plt.subplots(figsize=(12, 5))  # noqa: RUF059
    monthly.to_timestamp().plot(ax=ax, lw=1.2, colormap="viridis")
    ax.set(title="Historical US Treasury yields", ylabel="Yield (%)", xlabel="Date")
    ax.legend(ncol=5, fontsize=8)
    ax.grid(alpha=0.2)
    return _save("01_treasury_history.png")

def historical_yields_individual(monthly):
    """Plot ten maturities separately, with two charts per row"""
    fig, axes = plt.subplots(5, 2, figsize=(14, 15), sharex=True)
    dates = monthly.index.to_timestamp()
    for ax, maturity in zip(axes.flat, monthly.columns):
        ax.plot(dates, monthly[maturity], color="#2668A5", lw=1.4)
        ax.set(title=f"Historical yield: {maturity}", ylabel="Yield (%)")
        ax.grid(alpha=0.2)

    for ax in axes[-1]:
        ax.set_xlabel("Date")
    fig.suptitle("Historical yield evolution by maturity", fontsize=15)
    return _save("01_treasury_individual_history.png")

def yield_distributions(monthly):
    """Plot one yield histogram per maturity (two rows, five columns)"""
    fig, axes = plt.subplots(2, 5, figsize=(16, 7))
    for ax, tenor in zip(axes.flat, monthly.columns):
        ax.hist(monthly[tenor].dropna(), bins=25, color="#2668A5")
        ax.set(title=tenor, xlabel="Yield (%)", ylabel="Frequency")
    fig.suptitle("Monthly yield distributions by maturity")
    return _save("01_yield_distributions.png")

def yield_correlations(monthly):
    """Correlations of yield levels and monthly yield changes"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))  # noqa: RUF059
    changes = monthly.diff().dropna()
    for ax, data, title in [
        (axes[0], monthly, "Yield levels"),
        (axes[1], changes, "Monthly yield changes"),
    ]:
        sns.heatmap(data.corr(), ax=ax, cmap="vlag", vmin=-1, vmax=1,
                    annot=True, fmt=".2f", annot_kws={"fontsize": 7})
        ax.set_title(title)
    return _save("01_yield_correlations.png")

def daily_yield_change_correlations(daily):
    """Correlations of yield changes between complete trading days"""
    # Remove incomplete trading days before calculating differences.
    # These are yield changes, not bond investment returns.
    changes = daily.dropna().diff().dropna()
    fig, ax = plt.subplots(figsize=(8, 6))  # noqa: RUF059
    sns.heatmap(changes.corr(), ax=ax, cmap="vlag", vmin=-1, vmax=1,
                annot=True, fmt=".2f", annot_kws={"fontsize": 8})
    ax.set_title("Correlations of yield changes between trading days")
    return _save("01_daily_change_correlations.png")

def extreme_changes_chart(counts):
    """Count monthly yield changes exceeding three standard deviations"""
    ax = counts.plot.bar(figsize=(10, 4), color="#2668A5")
    ax.set(title="Extreme monthly yield changes (> 3σ)", xlabel="Maturity", ylabel="Number of events")
    ax.tick_params(axis="x", rotation=0)
    ax.grid(axis="y", alpha=0.2)
    return _save("01_extreme_changes.png")

def yield_spread(monthly):
    """10Y minus 2Y spread: negative when this part of the curve is inverted"""
    spread = monthly["10Y"] - monthly["2Y"]
    dates = monthly.index.to_timestamp()
    fig, ax = plt.subplots(figsize=(12, 4))  # noqa: RUF059
    ax.plot(dates, spread, color="#177f76", label="10Y − 2Y")
    ax.axhline(0, color="black", lw=1, ls="--")
    ax.fill_between(dates, spread, 0, where=spread < 0, color="#d45b61", alpha=0.35)
    ax.set(title="Yield curve slope (10Y − 2Y)", ylabel="Spread (percentage points)", xlabel="Date")
    ax.grid(alpha=0.2)
    ax.legend()
    return _save("01_yield_spread.png")

def fed_funds_history(dff):
    """Historical evolution of the effective Fed Funds rate"""
    fig, ax = plt.subplots(figsize=(12, 4))  # noqa: RUF059
    dff.dropna().plot(ax=ax, color="#5f6ede", lw=1.2)
    ax.set(title="Effective Fed Funds rate (DFF)", xlabel="Date", ylabel="Rate (%)")
    ax.grid(alpha=0.2)
    return _save("01_fed_funds_history.png")

# ---------------------------------------------------------------------------
# 02 NELSON SIEGEL
# ---------------------------------------------------------------------------

def factor_history(factors):
    """Plot the Nelson-Siegel level, slope, and curvature factors"""

    fig, axes = plt.subplots(3, 1, figsize=(12, 7), sharex=True) # noqa: RUF059
    labels = {"level": "Level", "slope": "Slope", "curvature": "Curvature"}
    for ax, col in zip(axes, factors.columns):
        ax.plot(factors.index.to_timestamp(), factors[col], lw=1.3)
        ax.set_ylabel(labels.get(col, col))
        ax.grid(alpha=0.2)
    axes[0].set_title("Nelson-Siegel factors")
    return _save("02_nelson_siegel_factors.png")

def nelson_siegel_reconstruction(monthly, reconstructed):
    """Compare the observed and reconstructed yield curves for the last month"""

    if reconstructed.shape != monthly.shape:
        raise ValueError("Observed and reconstructed curves must have the same shape")
    fig, ax = plt.subplots(figsize=(10, 5)) # noqa: RUF059
    maturities = list(monthly.columns)
    ax.plot(maturities, monthly.iloc[-1], marker="o", label="Observed curve")
    ax.plot(maturities, reconstructed[-1], marker="s", label="Nelson-Siegel fit")
    ax.set(title=f"Yield curve reconstruction — {monthly.index[-1]}",
           xlabel="Maturity", ylabel="Yield (%)")
    ax.grid(alpha=0.2)
    ax.legend()
    return _save("02_nelson_siegel_reconstruction.png")

# ---------------------------------------------------------------------------
# 04 RANDOM WALK
# ---------------------------------------------------------------------------

def random_walk_rmse_by_maturity(by_maturity, tenors):
    """Compare validation RMSE for 3- and 6-month Random Walk forecasts"""
    selected = by_maturity[by_maturity["split"] == "validation"]
    fig, ax = plt.subplots(figsize=(11, 5)) # noqa: RUF059
    for horizon in sorted(selected["horizon"].unique()):
        part = selected[selected["horizon"] == horizon].set_index("tenor")
        ax.plot(tenors, part.reindex(tenors)["rmse_bp"], marker="o", label=f"{horizon} months")
    ax.set(title="Random Walk validation RMSE by maturity", xlabel="Maturity", ylabel="RMSE (bp)")
    ax.grid(alpha=0.2)
    ax.legend()
    return _save("04_random_walk_validation_rmse_by_maturity.png")

def random_walk_example_curve(predictions, tenors, horizon):
    """Plot an observed future curve against its Random Walk forecast"""
    selected = predictions[
        (predictions["split"] == "validation") & (predictions["horizon"] == horizon)
    ]
    origin = min(selected["origin"].unique())
    example = selected[selected["origin"] == origin].set_index("tenor").reindex(tenors)
    fig, ax = plt.subplots(figsize=(10, 5)) # noqa: RUF059
    ax.plot(tenors, example["prediction"], marker="o", label="Random Walk")
    ax.plot(tenors, example["actual"], marker="s", label="Observed future curve")
    ax.set(
        title=f"Random Walk from {origin} to {origin + horizon} ({horizon} months)",
        xlabel="Maturity", ylabel="Yield (%)",
    )
    ax.grid(alpha=0.2)
    ax.legend()
    return _save(f"04_random_walk_validation_example_h{horizon}.png")

def random_walk_errors_10y(predictions):
    """Show validation forecast errors for the 10-year maturity"""
    selected = predictions[
        (predictions["split"] == "validation") & (predictions["tenor"] == "10Y")
    ]
    fig, ax = plt.subplots(figsize=(12, 5)) # noqa: RUF059
    for horizon in sorted(selected["horizon"].unique()):
        part = selected[selected["horizon"] == horizon].sort_values("origin")
        dates = pd.PeriodIndex(part["origin"], freq="M").to_timestamp()
        errors_bp = (part["actual"] - part["prediction"]) * 100
        ax.plot(dates, errors_bp, label=f"{horizon} months")
    ax.axhline(0, color="black", lw=1, ls="--")
    ax.set(title="Random Walk forecast errors: 10-year yield", xlabel="Forecast origin", ylabel="Error (bp)")
    ax.grid(alpha=0.2)
    ax.legend()
    return _save("04_random_walk_validation_errors_10y.png")

# ---------------------------------------------------------------------------
# 05 DNS-VAR(1) VS RANDOM WALK
# ---------------------------------------------------------------------------

def dns_var_rmse_chart(by_maturity, tenors):
    """Compare Random Walk and DNS-VAR validation RMSE for each maturity"""
    validation = by_maturity[by_maturity["split"] == "validation"]
    horizons = sorted(validation["horizon"].unique())
    fig, axes = plt.subplots(1, len(horizons), figsize=(15, 5), sharey=True)
    if len(horizons) == 1:
        axes = [axes]
    for ax, horizon in zip(axes, horizons):
        part = validation[validation["horizon"] == horizon]
        for model, color in (("Random Walk", "#7b8597"), ("DNS-VAR(1)", "#177f76")):
            rmse = part[part["model"] == model].set_index("tenor").reindex(tenors)
            ax.plot(tenors, rmse["rmse_bp"], marker="o", color=color, label=model)
        ax.set(title=f"{horizon}-month horizon", xlabel="Maturity", ylabel="RMSE (bp)")
        ax.grid(alpha=0.2)
        ax.legend()
    fig.suptitle("Validation: DNS-VAR(1) vs Random Walk")
    return _save("05_dns_var_vs_rw_rmse.png")

def dns_var_example_curve(predictions, tenors, horizon):
    """Compare one observed future curve with both model forecasts"""
    validation = predictions[
        (predictions["split"] == "validation") & (predictions["horizon"] == horizon)
    ]
    origin = min(validation["origin"].unique())
    sample = validation[validation["origin"] == origin]
    rw = sample[sample["model"] == "Random Walk"].set_index("tenor").reindex(tenors)
    dns = sample[sample["model"] == "DNS-VAR(1)"].set_index("tenor").reindex(tenors)
    fig, ax = plt.subplots(figsize=(10, 5)) # noqa: RUF059
    ax.plot(tenors, dns["actual"], marker="o", color="black", label="Observed future curve")
    ax.plot(tenors, rw["prediction"], marker="s", color="#7b8597", label="Random Walk")
    ax.plot(tenors, dns["prediction"], marker="^", color="#177f76", label="DNS-VAR(1)")
    ax.set(title=f"Forecast from {origin} to {origin + horizon} ({horizon} months)",
           xlabel="Maturity", ylabel="Yield (%)")
    ax.grid(alpha=0.2)
    ax.legend()
    return _save(f"05_dns_var_example_h{horizon}.png")

# ---------------------------------------------------------------------------
# 06 XGBOOST 
# ---------------------------------------------------------------------------

def xgboost_rmse_chart(by_maturity, tenors):
    """Compare validation RMSE of the three models for each maturity"""

    validation = by_maturity[by_maturity["split"] == "validation"]
    horizons = sorted(validation["horizon"].unique())
    fig, axes = plt.subplots(1, len(horizons), figsize=(15, 5), sharey=True)
    if len(horizons) == 1:
        axes = [axes]
    colors = {"Random Walk": "#7b8597", "DNS-VAR(1)": "#177f76", "XGBoost": "#5f6ede"}
    for ax, horizon in zip(axes, horizons):
        part = validation[validation["horizon"] == horizon]
        for model, color in colors.items():
            values = part[part["model"] == model].set_index("tenor").reindex(tenors)
            ax.plot(tenors, values["rmse_bp"], marker="o", color=color, label=model)
        ax.set(title=f"{horizon}-month horizon", xlabel="Maturity", ylabel="RMSE (bp)")
        ax.grid(alpha=0.2)
        ax.legend()
    fig.suptitle("Validation RMSE: Random Walk, DNS-VAR(1), XGBoost")
    return _save("06_xgboost_vs_benchmarks_rmse.png")

def xgboost_example_curve(predictions, tenors, horizon):
    """Compare the observed future curve and three forecasts at one origin"""

    validation = predictions[
        (predictions["split"] == "validation") & (predictions["horizon"] == horizon)
    ]
    origin = min(validation["origin"].unique())
    example = validation[validation["origin"] == origin]
    fig, ax = plt.subplots(figsize=(10, 5)) # noqa: RUF059
    colors = {"Random Walk": "#7b8597", "DNS-VAR(1)": "#177f76", "XGBoost": "#5f6ede"}
    actual = example[example["model"] == "Random Walk"].set_index("tenor").reindex(tenors)
    ax.plot(tenors, actual["actual"], color="black", marker="o", label="Observed future curve")
    for model, color in colors.items():
        values = example[example["model"] == model].set_index("tenor").reindex(tenors)
        ax.plot(tenors, values["prediction"], marker="s", color=color, label=model)
    ax.set(title=f"Forecast from {origin} to {origin + horizon} ({horizon} months)",
           xlabel="Maturity", ylabel="Yield (%)")
    ax.grid(alpha=0.2)
    ax.legend()
    return _save(f"06_xgboost_example_h{horizon}.png")

def xgboost_importance_chart(importance, horizon):
    """Display the twelve most used features in the last XGBoost fit"""

    selected = importance[importance["horizon"] == horizon]
    top = selected.nlargest(12, "importance").sort_values("importance")
    fig, ax = plt.subplots(figsize=(10, 6)) # noqa: RUF059
    ax.barh(top["feature"], top["importance"], color="#5f6ede") 
    ax.set(title=f"XGBoost feature importances — {horizon} months",
           xlabel="Mean importance across the three models")
    ax.grid(axis="x", alpha=0.2)
    return _save(f"06_xgboost_importance_h{horizon}.png")

# ---------------------------------------------------------------------------
# 07 GRU-NS
# ---------------------------------------------------------------------------

def gru_learning_curves(train_losses, validation_losses, best_epoch, horizon):
    """Plot true PyTorch training and internal-validation losses by epoch"""

    epochs = list(range(1, len(train_losses) + 1))
    fig, ax = plt.subplots(figsize=(10, 5)) # noqa: RUF059
    ax.plot(epochs, train_losses, label="Training", color="#177f76")
    ax.plot(epochs, validation_losses, label="Internal validation", color="#5f6ede")
    ax.axvline(best_epoch, ls="--", color="#d58c29", label=f"Best epoch: {best_epoch}")
    ax.set(title=f"GRU training history — {horizon}-month horizon",
           xlabel="Epoch", ylabel="MSE on standardized factor changes")
    ax.grid(alpha=0.2)
    ax.legend()
    return _save(f"07_gru_training_validation_loss_h{horizon}.png")

def gru_rmse_chart(by_maturity, tenors):
    """Compare four models on the same monthly validation sample"""

    validation = by_maturity[by_maturity["split"] == "validation"]
    horizons = sorted(validation["horizon"].unique())
    fig, axes = plt.subplots(1, len(horizons), figsize=(15, 5), sharey=True)
    if len(horizons) == 1:
        axes = [axes]
    colors = {
        "Random Walk": "#7b8597", "DNS-VAR(1)": "#177f76",
        "XGBoost": "#d58c29", "GRU-NS": "#5f6ede",
    }
    for ax, horizon in zip(axes, horizons):
        part = validation[validation["horizon"] == horizon]
        for model, color in colors.items():
            rates = part[part["model"] == model].set_index("tenor").reindex(tenors)
            ax.plot(tenors, rates["rmse_bp"], marker="o", color=color, label=model)
        ax.set(title=f"{horizon}-month horizon", xlabel="Maturity", ylabel="RMSE (bp)")
        ax.grid(alpha=0.2)
        ax.legend()
    fig.suptitle("Validation RMSE — econometrics, ML, Deep Learning and baseline")
    return _save("07_four_models_validation_rmse.png")

def gru_example_curve(predictions, tenors, horizon):
    """Compare observed future yields with GRU and other model forecasts"""

    validation = predictions[
        (predictions["split"] == "validation") & (predictions["horizon"] == horizon)
    ]
    origin = min(validation["origin"].unique())
    example = validation[validation["origin"] == origin]
    fig, ax = plt.subplots(figsize=(10, 5)) # noqa: RUF059
    observed = example[example["model"] == "GRU-NS"].set_index("tenor").reindex(tenors)
    ax.plot(tenors, observed["actual"], marker="o", color="black", label="Observed future curve")
    colors = {
        "Random Walk": "#7b8597", "DNS-VAR(1)": "#177f76",
        "XGBoost": "#d58c29", "GRU-NS": "#5f6ede",
    }
    for model, color in colors.items():
        rows = example[example["model"] == model].set_index("tenor").reindex(tenors)
        ax.plot(tenors, rows["prediction"], marker="s", color=color, label=model)
    ax.set(title=f"Yield curve forecast from {origin} to {origin + horizon}",
           xlabel="Maturity", ylabel="Yield (%)")
    ax.grid(alpha=0.2)
    ax.legend(ncol=2)
    return _save(f"07_gru_actual_vs_predicted_h{horizon}.png")

# ---------------------------------------------------------------------------
# 08 FINAL TEST
# ---------------------------------------------------------------------------

def test_rmse_by_maturity(by_maturity, tenors):
    """Compare the four models on the final test set for each maturity"""

    test = by_maturity[by_maturity["split"] == "test"]
    horizons = sorted(test["horizon"].unique())
    fig, axes = plt.subplots(1, len(horizons), figsize=(15, 5), sharey=True)
    if len(horizons) == 1:
        axes = [axes]
    colors = {
        "Random Walk": "#7b8597", "DNS-VAR(1)": "#177f76",
        "XGBoost": "#d58c29", "GRU-NS": "#5f6ede",
    }
    for ax, horizon in zip(axes, horizons):
        subset = test[test["horizon"] == horizon]
        for name, color in colors.items():
            rows = subset[subset["model"] == name].set_index("tenor").reindex(tenors)
            ax.plot(tenors, rows["rmse_bp"], marker="o", color=color, label=name)
        ax.set(title=f"{horizon}-month horizon", xlabel="Maturity", ylabel="Test RMSE (bp)")
        ax.grid(alpha=0.2)
        ax.legend()
    fig.suptitle("Final test — RMSE by maturity")
    return _save("08_test_rmse_by_maturity.png")

def validation_vs_test_rmse(overall, horizon):
    """Show how each model's RMSE changes between validation and test"""

    subset = overall[overall["horizon"] == horizon]
    pivot = subset.pivot(index="model", columns="split", values="rmse_bp")
    order = ["Random Walk", "DNS-VAR(1)", "XGBoost", "GRU-NS"]
    pivot = pivot.reindex(order)[["validation", "test"]]
    ax = pivot.plot.bar(figsize=(10, 5), color=["#177f76", "#d58c29"], width=0.7)
    ax.set(title=f"RMSE: validation vs final test — {horizon} months",
           xlabel="Model", ylabel="RMSE (bp)")
    ax.tick_params(axis="x", rotation=0)
    ax.grid(axis="y", alpha=0.2)
    return _save(f"08_validation_vs_test_h{horizon}.png")

def test_example_curve(predictions, tenors, horizon):
    """Compare four forecasts with the observed curve at the first test date"""
    
    subset = predictions[
        (predictions["split"] == "test") & (predictions["horizon"] == horizon)
    ]
    origin = min(subset["origin"].unique())
    example = subset[subset["origin"] == origin]
    rw = example[example["model"] == "Random Walk"].set_index("tenor").reindex(tenors)

    _fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(tenors, rw["actual"], marker="o", color="black", label="Observed future curve")
    colors = {
        "Random Walk": "#7b8597", "DNS-VAR(1)": "#177f76",
        "XGBoost": "#d58c29", "GRU-NS": "#5f6ede",
    }
    for name, color in colors.items():
        rows = example[example["model"] == name].set_index("tenor").reindex(tenors)
        ax.plot(tenors, rows["prediction"], marker="s", color=color, label=name)
    ax.set(title=f"Test forecast from {origin} to {origin + horizon}",
           xlabel="Maturity", ylabel="Yield (%)")
    ax.grid(alpha=0.2)
    ax.legend(ncol=2)
    return _save(f"08_test_example_curve_h{horizon}.png")

def test_errors_10y(predictions, horizon):
    """Display forecast errors through time for the ten-year yield"""

    subset = predictions[
        (predictions["split"] == "test")
        & (predictions["horizon"] == horizon)
        & (predictions["tenor"] == "10Y")
    ]
    _fig, ax = plt.subplots(figsize=(12, 5))
    colors = {
        "Random Walk": "#7b8597", "DNS-VAR(1)": "#177f76",
        "XGBoost": "#d58c29", "GRU-NS": "#5f6ede",
    }
    for name, color in colors.items():
        rows = subset[subset["model"] == name].sort_values("origin")
        dates = pd.PeriodIndex(rows["origin"], freq="M").to_timestamp()
        errors_bp = (rows["actual"] - rows["prediction"]) * 100
        ax.plot(dates, errors_bp, color=color, label=name)
    ax.axhline(0, color="black", lw=1, ls="--")
    ax.set(title=f"10Y test forecast errors — {horizon} months",
           xlabel="Forecast origin", ylabel="Observed − predicted (bp)")
    ax.grid(alpha=0.2)
    ax.legend(ncol=2)
    return _save(f"08_test_errors_10y_h{horizon}.png")

# ---------------------------------------------------------------------------
# 09 MONETARY REGIME ANALYSIS
# ---------------------------------------------------------------------------

def monetary_regime_history(history, threshold):
    """Show policy rates and the LAGGED changes used to define regimes"""

    _fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
    dates = history.index.to_timestamp()
    axes[0].plot(dates, history["dff_monthly"], color="#0f2b46", label="Monthly DFF")
    axes[0].set(title="Effective Fed Funds rate — monthly observations",
                ylabel="Rate (%)")
    axes[0].legend()
    colors = {"Tightening": "#d58c29", "Stable": "#177f76", "Easing": "#5f6ede"}
    for regime, color in colors.items():
        selected = history["regime"] == regime
        axes[1].scatter(dates[selected], history.loc[selected, "change_pp"],
                        s=13, color=color, label=regime)
    axes[1].axhline(threshold, ls="--", color="#d58c29", lw=1)
    axes[1].axhline(-threshold, ls="--", color="#5f6ede", lw=1)
    axes[1].axhline(0, color="black", lw=0.7)
    axes[1].set(title="Lagged three-month rate changes used at forecast origin",
                xlabel="Forecast origin", ylabel="Change (percentage points)")
    axes[1].legend(ncol=3)
    for ax in axes:
        ax.grid(alpha=0.2)
    return _save("09_monetary_regime_history.png")

def monetary_regime_counts(counts):
    """Count monthly forecast origins in each regime, never model rows"""

    horizons = sorted(counts["horizon"].unique())
    fig, axes = plt.subplots(1, len(horizons), figsize=(13, 5), sharey=True)
    if len(horizons) == 1:
        axes = [axes]
    for ax, horizon in zip(axes, horizons):
        subset = counts[counts["horizon"] == horizon]
        table = subset.pivot(index="regime", columns="split", values="n_months")
        table = table.reindex(["Easing", "Stable", "Tightening"]).fillna(0)
        table[["validation", "test"]].plot.bar(
            ax=ax, color=["#177f76", "#d58c29"], width=0.7
        )
        ax.set(title=f"{horizon}-month horizon",
               xlabel="Regime at forecast origin", ylabel="Number of origins")
        ax.tick_params(axis="x", rotation=0)
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle("Monetary regime composition: validation vs test")
    return _save("09_regime_counts_validation_vs_test.png")

def monetary_regime_rmse(regime_metrics, horizon):
    """Compare final-test RMSE of the four models in each regime"""

    subset = regime_metrics[
        (regime_metrics["split"] == "test") & (regime_metrics["horizon"] == horizon)
    ]
    table = subset.pivot(index="regime", columns="model", values="rmse_bp")
    table = table.reindex(["Easing", "Stable", "Tightening"])[
        ["Random Walk", "DNS-VAR(1)", "XGBoost", "GRU-NS"]
    ]
    ax = table.plot.bar(
        figsize=(12, 5), color=["#7b8597", "#177f76", "#d58c29", "#5f6ede"]
    )
    ax.set(title=f"Final-test RMSE by monetary policy regime — h={horizon}",
           xlabel="Regime at forecast origin", ylabel="RMSE (bp)")
    ax.tick_params(axis="x", rotation=0)
    ax.grid(axis="y", alpha=0.2)
    return _save(f"09_test_regime_rmse_h{horizon}.png")

def monetary_regime_gains(regime_metrics, horizon):
    """Show RMSE reduction relative to Random Walk (positive is better)"""

    subset = regime_metrics[
        (regime_metrics["split"] == "test") & (regime_metrics["horizon"] == horizon)
    ]
    table = subset.pivot(index="regime", columns="model", values="rmse_bp")
    gains = pd.DataFrame(index=table.index)
    for model in ["DNS-VAR(1)", "XGBoost", "GRU-NS"]:
        gains[model] = table["Random Walk"] - table[model]
    ax = gains.reindex(["Easing", "Stable", "Tightening"]).plot.bar(
        figsize=(11, 5), color=["#177f76", "#d58c29", "#5f6ede"]
    )
    ax.axhline(0, color="black", lw=1)
    ax.set(title=f"Test RMSE reduction vs Random Walk — h={horizon}",
           xlabel="Regime at forecast origin", ylabel="Reduction in RMSE (bp)")
    ax.tick_params(axis="x", rotation=0)
    ax.grid(axis="y", alpha=0.2)
    return _save(f"09_test_regime_gain_vs_rw_h{horizon}.png")
