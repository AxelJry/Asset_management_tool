# =========================================================
# DeVinci Fund Management — Data Loader (Yahoo Finance)
# =========================================================

from __future__ import annotations

import time
from typing import List, Optional

import pandas as pd
import streamlit as st
import yfinance as yf

from assets import ASSET_TICKERS, get_asset_category


# -----------------------------
# Internal helpers (cache + retry)
# -----------------------------

@st.cache_data(ttl=300, show_spinner=False)  # cache 5 minutes
def _yf_download_cached(
    tickers_str: str,
    period: str,
    interval: Optional[str] = None,
):
    kwargs = dict(
        period=period,
        auto_adjust=True,
        group_by="ticker",
        progress=False,
        threads=False,   # réduit le risque de throttling
        timeout=10,      # évite blocage EB
    )
    if interval:
        kwargs["interval"] = interval

    return yf.download(tickers_str, **kwargs)


def _download_with_retry(
    tickers_str: str,
    period: str,
    interval: Optional[str] = None,
    attempts: int = 3,
) -> pd.DataFrame:
    last_err = None
    for i in range(attempts):
        try:
            df = _yf_download_cached(tickers_str, period, interval)
            if df is not None and not df.empty:
                return df
        except Exception as e:
            last_err = e
        time.sleep(2 ** i)  # backoff: 1s, 2s, 4s
    # si tout échoue, on renvoie vide (et l'app gère le fallback)
    return pd.DataFrame()


# -----------------------------
# Public API
# -----------------------------

def get_single_asset_prices(ticker: str, period: str = "1mo", interval: str = "1d") -> pd.DataFrame:
    """
    Robust single-asset loader compatible with AWS throttling + yfinance inconsistencies.
    Always returns a DataFrame with a 'Close' column if any data exists.
    """
    if not ticker:
        return pd.DataFrame()

    df = _download_with_retry(ticker, period=period, interval=interval, attempts=3)
    if df is None or df.empty:
        return pd.DataFrame()

    df = df.copy()

    # --- Handle MultiIndex columns (AWS often returns this) ---
    if isinstance(df.columns, pd.MultiIndex):
        # case: (ticker, field)
        if ticker in df.columns.get_level_values(0):
            df = df[ticker]
        else:
            df = df.xs(df.columns.get_level_values(0)[0], axis=1, level=0)

    # --- Normalize column names ---
    df.columns = [str(c).strip() for c in df.columns]

    # Some Yahoo responses use "Adj Close" instead of "Close"
    if "Close" not in df.columns:
        if "Adj Close" in df.columns:
            df["Close"] = df["Adj Close"]
        else:
            # nothing usable
            return pd.DataFrame()

    df.index = pd.to_datetime(df.index, errors="coerce")
    df = df.dropna(subset=["Close"])

    keep = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
    return df[keep]



def get_multi_asset_prices(
    tickers: List[str],
    period: str = "1mo",
) -> pd.DataFrame:
    """
    Return wide DataFrame of Close prices (columns=tickers).
    Handles yfinance MultiIndex output when multiple tickers.
    """
    tickers = [t for t in tickers if t]
    if not tickers:
        return pd.DataFrame()

    df = _download_with_retry(" ".join(tickers), period=period, interval=None, attempts=3)
    if df.empty:
        return pd.DataFrame()

    # For multiple tickers, yf returns MultiIndex columns (ticker, OHLCV)
    # We want Close prices only.
    if isinstance(df.columns, pd.MultiIndex):
        # Prefer "Close" if present
        if ("Close" in df.columns.get_level_values(1)):
            close = df.xs("Close", axis=1, level=1, drop_level=True)
        else:
            # fallback: try Adj Close / something else if structure differs
            try:
                close = df.xs("Adj Close", axis=1, level=1, drop_level=True)
            except Exception:
                return pd.DataFrame()
    else:
        # Single ticker case returned flat columns
        if "Close" in df.columns:
            close = df[["Close"]].rename(columns={"Close": tickers[0]})
        else:
            return pd.DataFrame()

    close = close.copy()
    if not isinstance(close.index, pd.DatetimeIndex):
        close.index = pd.to_datetime(close.index, errors="coerce")
    close = close.dropna(axis=0, how="all")

    # Drop tickers that are fully NaN (failed downloads inside batch)
    close = close.dropna(axis=1, how="all")

    return close


def get_watchlist_snapshots(asset_names: List[str], period: str = "1mo") -> pd.DataFrame:
    """
    Batch-download watchlist once, compute last price and % change over period.
    Returns columns: Asset, Ticker, Last, Change_%, Category
    """
    tickers = [ASSET_TICKERS[a] for a in asset_names if a in ASSET_TICKERS]
    valid_assets = [a for a in asset_names if a in ASSET_TICKERS]

    if not tickers:
        return pd.DataFrame()

    df = _download_with_retry(" ".join(tickers), period=period, interval=None, attempts=3)
    if df.empty:
        return pd.DataFrame()

    rows = []
    for asset in valid_assets:
        t = ASSET_TICKERS[asset]
        try:
            # df is MultiIndex for multiple tickers
            if isinstance(df.columns, pd.MultiIndex):
                close = df[(t, "Close")].dropna()
            else:
                # single ticker fallback
                close = df["Close"].dropna()

            if len(close) < 2:
                continue

            first = float(close.iloc[0])
            last = float(close.iloc[-1])
            ret = (last / first - 1.0) * 100.0

            rows.append(
                {
                    "Asset": asset,
                    "Ticker": t,
                    "Last": round(last, 2),
                    "Change_%": round(ret, 2),
                    "Category": get_asset_category(asset),
                }
            )
        except Exception:
            continue

    return pd.DataFrame(rows)
