# =========================================================
# metrics.py
# Performance & risk metrics (Single asset + Portfolio)
# =========================================================

from __future__ import annotations

import numpy as np
import pandas as pd


# ---------------------------
# Generic helpers
# ---------------------------

def equity_curve(returns: pd.Series, start: float = 100.0) -> pd.Series:
    """Cumulative equity curve from periodic returns."""
    returns = returns.fillna(0.0)
    return start * (1.0 + returns).cumprod()


def resample_price(price: pd.Series, periodicity: str) -> pd.Series:
    """Resample a price series to Daily / Weekly / Monthly."""
    p = price.dropna().copy()
    if p.empty:
        return p

    periodicity = (periodicity or "Daily").lower()

    if periodicity.startswith("week"):
        # Prefer a Friday close; otherwise last available during the week.
        return p.resample("W-FRI").last().dropna()
    if periodicity.startswith("month"):
        return p.resample("M").last().dropna()

    return p


# ---------------------------
# Single strategy metrics
# ---------------------------

def max_drawdown(equity: pd.Series) -> float:
    if equity is None or len(equity) == 0:
        return 0.0
    peak = equity.cummax()
    dd = equity / peak - 1.0
    return float(dd.min())


def annualized_vol(returns: pd.Series, periods_per_year: int = 252) -> float:
    if returns is None or len(returns) == 0:
        return 0.0
    vol = returns.std(ddof=0)
    if np.isnan(vol):
        return 0.0
    return float(vol * np.sqrt(periods_per_year))


def sharpe_ratio(returns: pd.Series, rf: float = 0.0, periods_per_year: int = 252) -> float:
    """Sharpe ratio; rf is an *annual* risk-free rate."""
    if returns is None or len(returns) == 0:
        return 0.0

    excess = returns - (rf / periods_per_year)
    vol = returns.std(ddof=0)

    if vol == 0 or np.isnan(vol):
        return 0.0

    return float(excess.mean() / vol * np.sqrt(periods_per_year))


def cagr(equity: pd.Series, periods_per_year: int = 252) -> float:
    if equity is None or len(equity) < 2:
        return 0.0

    total_return = equity.iloc[-1] / equity.iloc[0]
    n_periods = len(equity) - 1
    years = n_periods / periods_per_year

    if years <= 0 or total_return <= 0:
        return 0.0

    return float(total_return ** (1.0 / years) - 1.0)


# ---------------------------
# Simple strategies (Quant A)
# ---------------------------

def strategy_buy_and_hold(price: pd.Series, start: float = 100.0) -> tuple[pd.Series, pd.Series]:
    """Buy & Hold strategy."""
    p = price.dropna()
    rets = p.pct_change().dropna()
    eq = equity_curve(rets, start=start)
    return rets, eq


def strategy_ma_crossover(
    price: pd.Series,
    fast: int = 20,
    slow: int = 100,
    start: float = 100.0,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """MA crossover: long when SMA(fast) > SMA(slow), else cash."""
    p = price.dropna()
    if p.empty:
        empty = pd.Series(dtype=float)
        return empty, empty, empty

    fast = int(max(2, fast))
    slow = int(max(fast + 1, slow))

    sma_fast = p.rolling(fast).mean()
    sma_slow = p.rolling(slow).mean()

    # shift to avoid look-ahead bias
    signal = (sma_fast > sma_slow).astype(float).shift(1).fillna(0.0)

    rets = p.pct_change().fillna(0.0)
    strat_rets = (signal * rets).dropna()

    eq = equity_curve(strat_rets, start=start)
    return strat_rets, eq, signal


# ---------------------------
# Portfolio metrics (Quant B)
# ---------------------------

def correlation_matrix(returns: pd.DataFrame) -> pd.DataFrame:
    return returns.corr()


def portfolio_volatility(returns: pd.DataFrame, weights: pd.Series, periods_per_year: int = 252) -> float:
    cov = returns.cov()
    w = weights.reindex(returns.columns).fillna(0.0).values.reshape(-1, 1)
    vol = float(np.sqrt((w.T @ cov.values @ w).item()) * np.sqrt(periods_per_year))
    return vol


def portfolio_expected_return(returns: pd.DataFrame, weights: pd.Series, periods_per_year: int = 252) -> float:
    mu = returns.mean() * periods_per_year
    w = weights.reindex(returns.columns).fillna(0.0)
    return float((mu * w).sum())


def diversification_ratio(returns: pd.DataFrame, weights: pd.Series) -> float:
    """Diversification Ratio = (w' * sigma_i) / sqrt(w' Σ w)."""
    cov = returns.cov()
    w = weights.reindex(returns.columns).fillna(0.0).values
    indiv_vol = returns.std(ddof=0).values

    num = float((w * indiv_vol).sum())
    denom = float(np.sqrt(w.T @ cov.values @ w))

    if denom == 0 or np.isnan(denom):
        return 0.0
    return float(num / denom)
