# =========================================================
# data_loader.py
# Data fetching & preprocessing
# =========================================================

import pandas as pd
import yfinance as yf
from assets import ASSET_TICKERS


def _safe_download(ticker, **kwargs):
    try:
        df = yf.download(ticker, progress=False, auto_adjust=True, **kwargs)
        if df is None or df.empty:
            return None
        return df
    except Exception:
        return None


def get_single_asset_prices(
    asset_name: str,
    start: str | None = "2015-01-01",
    end: str | None = None,
    period: str | None = None,
    source: str = "yahoo",
) -> pd.DataFrame:
    """
    Returns a DataFrame with a single column (price)
    """
    if asset_name not in ASSET_TICKERS:
        raise ValueError("Unknown asset")

    ticker = ASSET_TICKERS[asset_name]

    if period:
        df = _safe_download(ticker, period=period)
    else:
        df = _safe_download(ticker, start=start, end=end)

    if df is None or df.empty:
        raise RuntimeError("Failed to load data")

    price = df["Close"] if "Close" in df else df.iloc[:, 0]
    return pd.DataFrame({"Price": price}).dropna()


def get_multi_asset_prices(
    assets: list[str],
    start: str = "2015-01-01",
    end: str | None = None,
    source: str = "yahoo",
) -> pd.DataFrame:
    """
    Returns a DataFrame of aligned prices for multiple assets
    """
    frames = []

    for asset in assets:
        try:
            df = get_single_asset_prices(asset, start=start, end=end)
            frames.append(df.rename(columns={"Price": asset}))
        except Exception:
            continue

    if not frames:
        raise RuntimeError("No asset data available")

    prices = pd.concat(frames, axis=1)
    return prices.dropna(how="all")
