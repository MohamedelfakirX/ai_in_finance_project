"""Download US Treasury yields and Fed funds data from FRED"""

from io import StringIO

import pandas as pd
import requests

from .config import project_path, read_config

FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"


def download_fred(code, start, end):
    """Download one FRED series"""

    # Download the data
    response = requests.get(
        FRED_URL,
        params={"id": code, "cosd": start, "coed": end},
        timeout=60
    )
    response.raise_for_status()
    df = pd.read_csv(StringIO(response.text))

    if code not in df.columns:
        raise ValueError(f"Missing FRED series: {code}")

    # Convert dates and interest rates
    date_col = df.columns[0]
    df[date_col] = pd.to_datetime(df[date_col])
    df[code] = pd.to_numeric(df[code], errors="coerce")
    return df.set_index(date_col)[code].sort_index()

def fetch_source_data(force=False):
    """Download and save the raw data"""

    # Read the project configuration
    config = read_config()
    start = config["study"]["start"]
    end = config["study"]["end"]

    # Define the two datasets
    groups = {
        "treasury": (
            "fred_treasury_daily.csv",
            list(config["study"]["tenors"].values())
        ),
        "fed_funds": (
            "fred_fed_funds_daily.csv",
            [config["regimes"]["source"]]
        )
    }

    files = {}

    for name, (filename, codes) in groups.items():
        path = project_path("data", "raw", filename)
        files[name] = path
        if path.exists() and not force:
            print(f"{filename} already exists")
            continue

        # Download and merge the series by date
        df = pd.concat(
            [download_fred(code, start, end) for code in codes],
            axis=1
        ).sort_index()

        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index_label="Date")

        print(f"Saved: {filename}")

    return files

def load_daily_yields():
    """Load daily US Treasury yields"""

    config = read_config()
    file = project_path("data", "raw", "fred_treasury_daily.csv")
    if not file.exists():
        fetch_source_data()
    df = pd.read_csv(
        file,
        parse_dates=["Date"],
        index_col="Date"
    )

    # Rename FRED codes: DGS10 -> 10Y
    names = {
        code: tenor
        for tenor, code in config["study"]["tenors"].items()
    }
    df = df.rename(columns=names)

    # Check maturities & dates
    if list(df.columns) != list(config["study"]["tenors"]):
        raise ValueError("Incorrect maturity columns")
    if df.index.has_duplicates or not df.index.is_monotonic_increasing:
        raise ValueError("Invalid dates")

    return df.loc[
        config["study"]["start"]:config["study"]["end"]
    ].astype(float)

def monthly_end_observations(daily):
    """Keep the last complete yield curve of each month"""

    # Remove dates with missing rates
    complete = daily.dropna()

    if complete.empty:
        raise ValueError("No complete yield curves")

    # Keep the last complete observation of each month
    monthly = complete.groupby(
        complete.index.to_period("M")
    ).tail(1)

    # Convert daily dates into monthly periods
    monthly.index = monthly.index.to_period("M")
    monthly.index.name = "Month"
    return monthly

def load_monthly_yields(force=False):
    """Load or create monthly Treasury yield curves"""

    file = project_path("data", "processed", "monthly_yields.csv")
    if force or not file.exists():
        daily = load_daily_yields()
        monthly = monthly_end_observations(daily)
        file.parent.mkdir(parents=True, exist_ok=True)
        monthly.to_csv(file, index_label="Month")

    df = pd.read_csv(file, index_col="Month")
    df.index = pd.PeriodIndex(
        df.index,
        freq="M",
        name="Month"
    )

    return df

def load_daily_fed_funds():
    """Load the effective Fed funds rate"""

    config = read_config()
    file = project_path("data", "raw", "fred_fed_funds_daily.csv")

    if not file.exists():
        fetch_source_data()

    df = pd.read_csv(
        file,
        parse_dates=["Date"],
        index_col="Date"
    )

    return pd.to_numeric(
        df[config["regimes"]["source"]],
        errors="coerce"
    )

if __name__ == "__main__":
    fetch_source_data()