import numpy as np
import pandas as pd

def max_drawdown(equity: pd.Series) -> float:
    peak = equity.cummax()
    dd = equity / peak - 1.0
    return float(dd.min())

def annualized_vol(returns: pd.Series, periods_per_year: int = 252) -> float:
    return float(returns.std() * np.sqrt(periods_per_year))

def sharpe_ratio(returns: pd.Series, rf: float = 0.0, periods_per_year: int = 252) -> float:
    # rf : taux sans risque annualisé (ex: 0.02 = 2%)
    excess = returns - rf / periods_per_year
    vol = returns.std()
    if vol == 0 or np.isnan(vol):
        return np.nan
    return float(excess.mean() / vol * np.sqrt(periods_per_year))

def cagr(equity: pd.Series, periods_per_year: int = 252) -> float:
    if len(equity) < 2:
        return np.nan
    total_return = equity.iloc[-1] / equity.iloc[0]
    years = (len(equity) - 1) / periods_per_year
    if years <= 0:
        return np.nan
    return float(total_return ** (1 / years) - 1)


