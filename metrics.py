# =========================================================
# metrics.py
# Performance & risk metrics
# =========================================================

import numpy as np
import pandas as pd


def sharpe_ratio(returns: pd.Series, rf: float = 0.0) -> float:
    if returns.empty or returns.std() == 0:
        return 0.0
    return np.sqrt(252) * (returns.mean() - rf) / returns.std()


def annualized_vol(returns: pd.Series) -> float:
    if returns.empty:
        return 0.0
    return np.sqrt(252) * returns.std()


def max_drawdown(equity: pd.Series) -> float:
    if equity.empty:
        return 0.0
    cum_max = equity.cummax()
    drawdown = equity / cum_max - 1.0
    return drawdown.min()
