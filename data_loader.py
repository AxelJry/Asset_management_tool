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
    Returns a DataFrame with a single column 'Price' indexed by date.
    Robust to yfinance MultiIndex columns & odd returns.
    """
    if asset_name not in ASSET_TICKERS:
        raise ValueError("Unknown asset")

    ticker = ASSET_TICKERS[asset_name]

    # Download
    if period:
        df = _safe_download(ticker, period=period)
    else:
        df = _safe_download(ticker, start=start, end=end)

    if df is None or df.empty:
        raise RuntimeError("Failed to load data")

    # Extract a close-like series robustly
    s = None

    # yfinance can return MultiIndex columns (field, ticker)
    if isinstance(df, pd.DataFrame) and isinstance(df.columns, pd.MultiIndex):
        # try exact match first
        for field in ("Close", "Adj Close"):
            if (field, ticker) in df.columns:
                s = df[(field, ticker)]
                break

        # otherwise try extracting field level then pick the first column
        if s is None:
            for field in ("Close", "Adj Close"):
                if field in df.columns.get_level_values(0):
                    tmp = df.xs(field, level=0, axis=1)
                    if isinstance(tmp, pd.DataFrame) and tmp.shape[1] >= 1:
                        s = tmp.iloc[:, 0]
                        break

        # fallback
        if s is None:
            s = df.iloc[:, 0]

    else:
        # Normal DataFrame
        if isinstance(df, pd.DataFrame):
            if "Close" in df.columns:
                s = df["Close"]
            elif "Adj Close" in df.columns:
                s = df["Adj Close"]
            else:
                s = df.iloc[:, 0]
        else:
            # Series or other
            s = df

    # At this point s must be a Series-like
    if isinstance(s, (float, int)) or s is None:
        raise RuntimeError("Bad price series returned by data source (scalar)")

    s = pd.to_numeric(s, errors="coerce")
    out = pd.DataFrame({"Price": s}).dropna()

    # Ensure datetime index if possible
    if not isinstance(out.index, pd.DatetimeIndex):
        try:
            out.index = pd.to_datetime(out.index)
        except Exception:
            pass

    return out



def get_multi_asset_prices(
    assets: list[str],
    start: str = "2015-01-01",
    end: str | None = None,
    source: str = "yahoo",
) -> pd.DataFrame:
    """
    Returns a DataFrame of aligned prices for multiple assets.
    Robust: does not crash if some assets fail.
    """
    frames = []

    for asset in assets:
        try:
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

