"""Check the quality of FRED observations and monthly yield curves"""

import pandas as pd


def describe_data(daily, monthly):
    """Summarize the dataset and missing observations"""

    missing = daily.isna()
    missing_all = missing.all(axis=1)
    missing_any = missing.any(axis=1)

    return {
        "first_date": str(daily.index.min().date()),
        "last_date": str(daily.index.max().date()),
        "daily_rows": len(daily),
        "monthly_rows": len(monthly),
        "number_of_maturities": int(daily.shape[1]),
        "missing_daily_by_maturity": missing.sum().astype(int).to_dict(),
        "fully_missing_daily_dates": int(missing_all.sum()),
        "partly_missing_daily_dates": int((missing_any & ~missing_all).sum()),
        "monthly_start": str(monthly.index.min()),
        "monthly_end": str(monthly.index.max()),
    }

def check_monthly(monthly, required_columns):
    """Check monthly data before modeling"""

    if list(monthly.columns) != list(required_columns):
        raise ValueError("Missing or incorrectly ordered maturities")
    if not isinstance(monthly.index, pd.PeriodIndex):
        raise TypeError("The index must contain monthly periods")
    if monthly.index.has_duplicates or not monthly.index.is_monotonic_increasing:
        raise ValueError("Duplicate or incorrectly ordered monthly dates")
    if monthly.isna().any().any():
        raise ValueError("The monthly yield curve contains missing values")
    if len(monthly) <= 100:
        raise ValueError("Fewer than 101 months: check the downloaded data")
    expected = pd.period_range(
        monthly.index.min(),
        monthly.index.max(),
        freq="M"
    )
    if not monthly.index.equals(expected):
        raise ValueError("Some months have no complete yield curve")

def missing_date_overlap(daily):
    """Count common missing dates for each pair of maturities"""

    missing = daily.isna()
    overlap = pd.DataFrame(index=daily.columns, columns=daily.columns)
    for maturity_1 in daily.columns:
        for maturity_2 in daily.columns:
            common = missing[maturity_1] & missing[maturity_2]
            overlap.loc[maturity_1, maturity_2] = int(common.sum())

    return overlap.astype(int)