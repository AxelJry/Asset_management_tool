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
    Returns a DataFrame with a single column: Price (indexed by date).
    Robust to yfinance returning unexpected shapes.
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

    # --- Robustly extract a 1D price series
    # yfinance usually returns a DataFrame; sometimes shapes can be odd depending on tickers/periods.
    if isinstance(df, pd.Series):
        s = df.copy()
    else:
        # If MultiIndex columns ever appear, try to grab a "Close" column anyway
        if isinstance(df.columns, pd.MultiIndex):
            # Try common patterns
            # Prefer Close level if present
            if "Close" in df.columns.get_level_values(0):
                tmp = df["Close"]
                s = tmp.iloc[:, 0] if isinstance(tmp, pd.DataFrame) else tmp
            else:
                s = df.iloc[:, 0]
        else:
            if "Close" in df.columns:
                s = df["Close"]
            else:
                s = df.iloc[:, 0]

    # If we somehow still have a DataFrame, take the first column
    if isinstance(s, pd.DataFrame):
        s = s.iloc[:, 0]

    # If we somehow have a scalar, force it into a Series with an index
    if not isinstance(s, pd.Series):
        idx = df.index
        if idx is None or len(idx) == 0:
            idx = pd.DatetimeIndex([pd.Timestamp.today()])
        s = pd.Series([float(s)], index=[idx[-1]])

    s = s.dropna()
    if s.empty:
        raise RuntimeError("No price points after cleaning")

    return s.rename("Price").to_frame()



def get_multi_asset_prices(
    assets: list[str],
    start: str = "2015-01-01",
    end: str | None = None,
    period: str | None = None,
    source: str = "yahoo",
) -> pd.DataFrame:
    """
    Returns a DataFrame of aligned prices for multiple assets.
    Robust: does not crash if some assets fail.
    """
    frames = []

    for asset in assets:
        try:
            if period:
                df = get_single_asset_prices(asset, period=period)
            else:
                df = get_single_asset_prices(asset, start=start, end=end)
            if df is None or df.empty:
                continue
            frames.append(df.rename(columns={"Price": asset}))
        except Exception:
            continue

    if not frames:
        # IMPORTANT: return empty DF instead of raising -> UI will handle
        return pd.DataFrame()

    prices = pd.concat(frames, axis=1)
    prices = prices.dropna(how="all")
    return prices

