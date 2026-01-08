import pandas as pd
import yfinance as yf

from assets import ASSET_TICKERS


def _get_yahoo_series(asset_name, start="2010-01-01", end=None) -> pd.Series:
    """Load price series for a single asset from Yahoo Finance."""
    if asset_name not in ASSET_TICKERS:
        raise ValueError(f"Unknown asset: {asset_name}")

    ticker = ASSET_TICKERS[asset_name]
    data = yf.download(ticker, start=start, end=end, progress=False)

    if data.empty:
        raise ValueError(f"No data returned for ticker {ticker}")

    if "Adj Close" in data.columns:
        s = data["Adj Close"]
    else:
        s = data["Close"]

    s = s.dropna()
    s.name = asset_name
    return s


def get_single_asset_prices(
    asset_name,
    start="2010-01-01",
    end=None,
    source="yahoo",
):
    """
    Public function used everywhere in the project.
    For now only source='yahoo' is implemented.
    Later you can add source='bloomberg' here.
    """
    if source == "yahoo":
        return _get_yahoo_series(asset_name, start=start, end=end)
    else:
        raise NotImplementedError(f"Source '{source}' not implemented yet.")


def get_multi_asset_prices(
    asset_names,
    start="2010-01-01",
    end=None,
    source="yahoo",
):
    """
    Return a DataFrame with prices for several assets.
    Columns = logical asset names.
    """
    series_list = []

    for name in asset_names:
        s = get_single_asset_prices(
            name,
            start=start,
            end=end,
            source=source,
        )
        s.name = name
        series_list.append(s)

    prices = pd.concat(series_list, axis=1)
    prices = prices.dropna(how="all")
    return prices
