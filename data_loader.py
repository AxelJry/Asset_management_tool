# data_loader.py

import yfinance as yf
import pandas as pd

from assets import ASSET_TICKERS


def get_single_asset_prices(
    asset_name: str,
    start: str = "2015-01-01",
    end: str | None = None,
) -> pd.Series:
    """
    Récupère la série de prix (Adj Close si dispo) pour un actif donné,
    identifié par son nom logique (ex: 'Gold', 'MSCI World').
    """
    if asset_name not in ASSET_TICKERS:
        raise ValueError(f"Unknown asset: {asset_name}")

    ticker = ASSET_TICKERS[asset_name]

    data = yf.download(ticker, start=start, end=end, progress=False)

    if data.empty:
        raise ValueError(f"No data returned for ticker {ticker}")

    if "Adj Close" in data.columns:
        prices = data["Adj Close"]
    else:
        prices = data["Close"]

    prices.name = asset_name
    return prices.dropna()


def get_multi_asset_prices(
    asset_names: list[str],
    start: str = "2015-01-01",
    end: str | None = None,
) -> pd.DataFrame:
    """
    Récupère un DataFrame de prix pour plusieurs actifs.
    Colonnes = noms logiques ('Gold', 'MSCI World', etc.).
    """
    series_list: list[pd.Series] = []

    for asset in asset_names:
        s = get_single_asset_prices(asset, start=start, end=end)
        s.name = asset
        series_list.append(s)

    prices = pd.concat(series_list, axis=1)
    prices = prices.dropna(how="all")

    return prices
