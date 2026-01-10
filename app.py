from __future__ import annotations

# =========================================================
# DeVinci Fund Management — Quant Dashboard
# =========================================================

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from pathlib import Path

import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from assets import ASSET_TICKERS, assets_by_category, get_asset_category
from data_loader import get_watchlist_snapshots
from data_loader import get_single_asset_prices, get_multi_asset_prices

from metrics import (
    sharpe_ratio,
    max_drawdown,
    annualized_vol,
    historical_var_cvar,
    parametric_var_cvar,
    gbm_forecast,
    stress_test_portfolio_simple,
)

# Optional: autorefresh every 5 minutes (safe fallback if not installed)
try:
    from streamlit_autorefresh import st_autorefresh  # type: ignore

    st_autorefresh(interval=5 * 60 * 1000, key="autorefresh")
except Exception:
    pass

# =========================================================
# Period options (user-friendly -> yfinance)
# =========================================================
PERIODS_MAP: dict[str, str] = {
    "1d": "1d",
    "3d": "3d",
    "1w": "5d",  # trading week
    "1month": "1mo",
    "3 months": "3mo",
    "6 months": "6mo",
    "1year": "1y",
    "3year": "3y",
    "5year": "5y",
}

# =========================================================
# Page config
# =========================================================
st.set_page_config(
    page_title="DeVinci Fund Management",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# =========================================================
# Disk cache (AWS-friendly fallback when Yahoo throttles)
# =========================================================
CACHE_DIR = Path("data_cache")
CACHE_DIR.mkdir(exist_ok=True)

WATCHLIST_CACHE = CACHE_DIR / "watchlist_snapshot.csv"

def _save_df_csv(df: pd.DataFrame, path: Path) -> None:
    try:
        df.to_csv(path, index=False)
    except Exception:
        pass

def _load_df_csv(path: Path) -> pd.DataFrame:
    try:
        if path.exists():
            return pd.read_csv(path)
    except Exception:
        pass
    return pd.DataFrame()

def _save_prices_csv(df: pd.DataFrame, path: Path) -> None:
    try:
        # Keep index in a column for reload
        tmp = df.copy()
        tmp.insert(0, "Date", tmp.index.astype(str))
        tmp.to_csv(path, index=False)
    except Exception:
        pass

def _load_prices_csv(path: Path) -> pd.DataFrame:
    try:
        if path.exists():
            df = pd.read_csv(path)
            if "Date" in df.columns:
                df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
                df = df.set_index("Date")
            return df
    except Exception:
        pass
    return pd.DataFrame()

# =========================================================
# STYLE (dark, clean, readable)
# =========================================================
st.markdown(
    """
<style>
#MainMenu, footer, header {visibility: hidden;}

[data-testid="stAppViewContainer"] { background: #0B0F1A; color: #E5E7EB; }
.block-container{ padding: 1.2rem 1.2rem 2.0rem 1.2rem; }

.pos { color:#22C55E; font-weight:900; }
.neg { color:#EF4444; font-weight:900; }

.card {
  background: rgba(255,255,255,0.06);
  border: 1px solid rgba(255,255,255,0.10);
  border-radius: 18px;
  padding: 14px 16px;
  box-shadow: 0 16px 40px rgba(0,0,0,0.22);
}

.metricgrid { display:grid; grid-template-columns: repeat(4, 1fr); gap:12px; }
.m-title { font-size:12px; color: rgba(229,231,235,0.65); font-weight:700; }
.m-val { font-size:22px; font-weight:900; margin-top:6px; }

/* Inputs - avoid white unreadable boxes */
div[data-baseweb="select"] > div {
  background: rgba(17, 24, 39, 0.90) !important;
  color: #E5E7EB !important;
  border: 1px solid rgba(255,255,255,0.10) !important;
  border-radius: 12px !important;
}
div[data-baseweb="select"] span { color: #E5E7EB !important; }
div[data-baseweb="slider"] { color: #E5E7EB !important; }

/* Topbar */
.topnav {
  position: sticky; top: 0; z-index: 999;
  background: rgba(11,15,26,0.80);
  backdrop-filter: blur(14px);
  border: 1px solid rgba(255,255,255,0.06);
  padding: 12px 18px;
  margin-bottom: 14px;
  border-radius: 16px;
}
.topbar { display:flex; align-items:center; justify-content:space-between; gap:16px; }
.brand { display:flex; align-items:center; gap:10px; font-weight:900; letter-spacing:-0.02em; }
.logo {
  width: 38px; height: 38px; border-radius: 12px;
  display:flex; align-items:center; justify-content:center;
  font-weight:900;
  background: linear-gradient(135deg, #22c55e 0%, #3b82f6 100%);
  color: #0B0F1A;
  box-shadow: 0 10px 30px rgba(0,0,0,0.35);
}
.brand-subtitle { font-size: 12px; font-weight: 700; color: rgba(229,231,235,0.55); margin-top: 2px; }

/* Radio nav pills */
div[role="radiogroup"] { gap: 10px; }
div[role="radiogroup"] > label {
  background: rgba(255,255,255,0.06);
  border: 1px solid rgba(255,255,255,0.10);
  border-radius: 999px;
  padding: 6px 12px;
}
div[role="radiogroup"] > label:hover { border-color: rgba(59,130,246,0.45); }
div[role="radiogroup"] > label span { color: #E5E7EB !important; font-weight: 800; }

/* Watchlist cards */
.grid-card{
  background: rgba(255,255,255,0.06);
  border: 1px solid rgba(255,255,255,0.10);
  border-radius: 18px;
  padding: 14px 14px;
  box-shadow: 0 16px 40px rgba(0,0,0,0.22);
  min-height: 118px;
}
.card-kicker{
  font-size: 11px;
  color: rgba(229,231,235,0.55);
  font-weight: 800;
  text-transform: uppercase;
  letter-spacing: 0.06em;
}
.card-title{ margin-top: 6px; font-size: 14px; font-weight: 900; color: #F9FAFB; }
.card-price{ margin-top: 8px; font-size: 22px; font-weight: 900; letter-spacing: -0.01em; }
.card-change{ margin-top: 6px; font-size: 13px; font-weight: 900; }

/* Movers cards */
.mover-card {
  display:flex; justify-content:space-between; align-items:center;
  background: rgba(255,255,255,0.05);
  border:1px solid rgba(255,255,255,0.08);
  border-radius:14px;
  padding:10px 14px;
  margin-bottom:8px;
}
.mover-left { display:flex; flex-direction:column; }
.mover-asset { font-weight:900; }
.mover-cat { font-size:11px; opacity:.55; }
.mover-price { font-weight:900; }

/* Tabs spacing */
div[data-testid="stTabs"] button { font-weight: 800; }
</style>
""",
    unsafe_allow_html=True,
)

# =========================================================
# Session state defaults
# =========================================================
pages = ["Home", "Single Asset", "Portfolio Strategy"]
st.session_state.setdefault("page", "Home")
st.session_state.setdefault("selected_asset", list(ASSET_TICKERS.keys())[0])

# =========================================================
# Top bar + Navigation
# =========================================================
st.markdown(
    """
<div class="topnav">
  <div class="topbar">
    <div class="brand">
      <div class="logo">D</div>
      <div>
        <div>DeVinci Fund Management</div>
        <div class="brand-subtitle">Quant Dashboard</div>
      </div>
    </div>
  </div>
</div>
""",
    unsafe_allow_html=True,
)

current_idx = pages.index(st.session_state["page"]) if st.session_state["page"] in pages else 0
selected_page = st.radio("Navigation", pages, index=current_idx, horizontal=True, label_visibility="collapsed")
st.session_state["page"] = selected_page


# =========================================================
# Helpers
# =========================================================
def _fmt_price(x: float) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "-"
    if abs(x) >= 1000:
        return f"${x:,.2f}"
    if abs(x) >= 1:
        return f"${x:,.4f}"
    return f"${x:,.6f}"


def _epure_line(fig: go.Figure) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=10, t=40, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    fig.update_xaxes(showgrid=True, gridcolor="rgba(255,255,255,0.06)", zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="rgba(255,255,255,0.06)", zeroline=False)
    return fig


def _norm_ppf(p: float) -> float:
    if p <= 0.0 or p >= 1.0:
        raise ValueError("p must be in (0,1)")
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
         3.754408661907416e+00]
    plow = 0.02425
    phigh = 1 - plow

    if p < plow:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) / \
               ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1)
    if p > phigh:
        q = math.sqrt(-2 * math.log(1 - p))
        return -(((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) / \
                ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1)

    q = p - 0.5
    r = q*q
    return (((((a[0]*r + a[1])*r + a[2])*r + a[3])*r + a[4])*r + a[5]) * q / \
           (((((b[0]*r + b[1])*r + b[2])*r + b[3])*r + b[4])*r + 1)


@dataclass
class ForecastResult:
    fitted: pd.Series
    forecast: pd.Series
    lower: pd.Series
    upper: pd.Series


def _simple_es(series: pd.Series, alpha: float) -> pd.Series:
    s = series.astype(float).copy()
    out = np.empty(len(s))
    out[0] = s.iloc[0]
    for i in range(1, len(s)):
        out[i] = alpha * s.iloc[i] + (1 - alpha) * out[i - 1]
    return pd.Series(out, index=s.index, name="ES")


def _forecast_price(price: pd.Series, model: str, horizon: int, conf: float) -> ForecastResult:
    price = price.dropna().astype(float)
    if len(price) < 30:
        raise RuntimeError("Not enough data for forecasting (need >= 30 points).")

    idx = pd.RangeIndex(len(price))
    future_idx = pd.RangeIndex(len(price), len(price) + horizon)

    if model == "Moving Average":
        window = min(20, max(5, len(price)//10))
        fitted = price.rolling(window).mean()
        last_level = float(fitted.dropna().iloc[-1])
        fc_values = np.full(horizon, last_level)
        resid = (price - fitted).dropna()

    elif model == "Exponential Smoothing":
        alpha = 0.25
        fitted = _simple_es(price, alpha=alpha)
        last_level = float(fitted.iloc[-1])
        fc_values = np.full(horizon, last_level)
        resid = (price - fitted).dropna()

    elif model == "Linear Trend":
        x = idx.to_numpy()
        y = price.to_numpy()
        b1, b0 = np.polyfit(x, y, 1)
        fitted_vals = b1 * x + b0
        fitted = pd.Series(fitted_vals, index=price.index, name="Trend")
        fc_values = b1 * future_idx.to_numpy() + b0
        resid = price - fitted

    else:
        raise ValueError("Unknown model")

    sigma = float(resid.std(ddof=1)) if len(resid) > 5 else float(price.pct_change().dropna().std() * price.iloc[-1])
    z = _norm_ppf(0.5 + conf / 2.0)
    h = np.arange(1, horizon + 1, dtype=float)
    band = z * sigma * np.sqrt(h)

    last_dt = price.index[-1]
    try:
        future_dates = pd.bdate_range(last_dt + pd.Timedelta(days=1), periods=horizon)
    except Exception:
        future_dates = pd.date_range(last_dt + pd.Timedelta(days=1), periods=horizon)

    fc = pd.Series(fc_values, index=future_dates, name="Forecast")
    lower = pd.Series(fc_values - band, index=future_dates, name="Lower")
    upper = pd.Series(fc_values + band, index=future_dates, name="Upper")
    fitted = fitted.reindex(price.index)

    return ForecastResult(fitted=fitted, forecast=fc, lower=lower, upper=upper)


# =========================================================
# HOME
# =========================================================
if st.session_state["page"] == "Home":
    st.markdown("# Market Overview")

    left, right = st.columns([1.2, 1])
    with left:
        period_label = st.selectbox("Period", list(PERIODS_MAP.keys()), index=3)
        period = PERIODS_MAP[period_label]
    with right:
        st.caption("Data source: Yahoo Finance (may fail sometimes)")

    watchlist = [
        "SP500", "NASDAQ", "Apple", "Microsoft", "Nvidia",
        "Tesla", "Gold", "Oil WTI", "Bitcoin", "Ethereum"
    ]
    watchlist = [a for a in watchlist if a in ASSET_TICKERS]

    if not watchlist:
        st.error("Watchlist is empty: none of the names match ASSET_TICKERS keys.")
        st.write("ASSET_TICKERS keys sample:", list(ASSET_TICKERS.keys())[:20])
        st.stop()

    snaps = get_watchlist_snapshots(watchlist, period=period)

    if snaps.empty:
        st.warning("Live data unavailable (Yahoo throttling). Loading cached snapshot...")
        snaps = _load_df_csv(WATCHLIST_CACHE)

        if snaps.empty:
            st.error("No cached snapshot available yet. Please try again later.")
            st.stop()
    else:
        _save_df_csv(snaps, WATCHLIST_CACHE)

    st.caption("Mode: Live" if snaps is not None and not snaps.empty else "Mode: Cached")




    st.markdown("### Main Watchlist")
    if snaps.empty:
        st.warning("No market data available right now. Try again later.")
        st.stop()

    snaps_ok = snaps.dropna(subset=["Last", "Change_%"]).copy()
    if snaps_ok.empty:
        st.warning("No valid market data available right now. Try again later.")
        st.stop()

    cols = st.columns(5)
    for i, row in snaps_ok.reset_index(drop=True).iterrows():
        c = cols[i % 5]
        change = float(row["Change_%"])
        cls = "pos" if change >= 0 else "neg"
        sign = "+" if change >= 0 else ""
        with c:
            st.markdown(
                f"""
                <div class="grid-card">
                  <div class="card-kicker">{row["Category"]}</div>
                  <div class="card-title">{row["Asset"]} <span style="opacity:.6">({row["Ticker"]})</span></div>
                  <div class="card-price">{_fmt_price(float(row["Last"]))}</div>
                  <div class="card-change {cls}">{sign}{change:.2f}%</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("")
    st.markdown("### Top Movers")

    movers = snaps_ok.sort_values("Change_%", ascending=False).reset_index(drop=True)
    winners = movers.head(5)
    losers = movers.tail(5).sort_values("Change_%")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Top 5 Winners")
        for _, r in winners.iterrows():
            st.markdown(
                f"""
                <div class="mover-card">
                  <div class="mover-left">
                    <div class="mover-asset">{r['Asset']} <span style="opacity:.5">({r['Ticker']})</span></div>
                    <div class="mover-cat">{r['Category']}</div>
                  </div>
                  <div style="text-align:right">
                    <div class="mover-price">{_fmt_price(float(r['Last']))}</div>
                    <div class="pos">+{float(r['Change_%']):.2f}%</div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    with c2:
        st.markdown("#### Top 5 Losers")
        for _, r in losers.iterrows():
            st.markdown(
                f"""
                <div class="mover-card">
                  <div class="mover-left">
                    <div class="mover-asset">{r['Asset']} <span style="opacity:.5">({r['Ticker']})</span></div>
                    <div class="mover-cat">{r['Category']}</div>
                  </div>
                  <div style="text-align:right">
                    <div class="mover-price">{_fmt_price(float(r['Last']))}</div>
                    <div class="neg">{float(r['Change_%']):.2f}%</div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )


# =========================================================
# SINGLE ASSET
# =========================================================
elif st.session_state["page"] == "Single Asset":
    st.markdown("## Single Asset")

    cats = assets_by_category()
    cat_names = list(cats.keys())

    left, right = st.columns([1.2, 2.8])

    with left:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        category = st.selectbox("Category", cat_names, index=0)
        asset_list = [a for a in cats.get(category, []) if a in ASSET_TICKERS]
        if not asset_list:
            asset_list = list(ASSET_TICKERS.keys())
        asset = st.selectbox("Asset", asset_list, index=0)
        st.session_state["selected_asset"] = asset

        period_label = st.selectbox("Period", list(PERIODS_MAP.keys()), index=5)
        period = PERIODS_MAP[period_label]
        st.markdown("</div>", unsafe_allow_html=True)

    try:
        # ✅ convertit le nom d'asset ("Apple") en ticker Yahoo ("AAPL")
        ticker = ASSET_TICKERS[asset]

        asset_cache = CACHE_DIR / f"single_{ticker}_{period}_1d.csv"

        prices = get_single_asset_prices(ticker, period=period, interval="1d")

        # Fallback if Yahoo fails on AWS
        if prices is None or prices.empty:
            prices = _load_prices_csv(asset_cache)

            if prices.empty:
                raise RuntimeError("No live data and no cached data for this asset.")
        else:
            _save_prices_csv(prices, asset_cache)


        # ✅ le loader renvoie Close (pas "Price")
        price = prices["Close"].dropna()
        returns = price.pct_change().dropna()
        equity = (1 + returns).cumprod()

    except Exception as e:
        st.error(f"Unable to load asset data: {e}")
        st.stop()


    tabs = st.tabs(["Indicators", "Predictions", "Metrics", "Data"])

    with tabs[0]:
        short_w = st.slider("Short MA (days)", 5, 60, 20, 1)
        long_w = st.slider("Long MA (days)", 20, 250, 80, 5)

        ma_s = price.rolling(short_w).mean()
        ma_l = price.rolling(long_w).mean()

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=price.index, y=price, name="Price"))
        fig.add_trace(go.Scatter(x=ma_s.index, y=ma_s, name="Short MA"))
        fig.add_trace(go.Scatter(x=ma_l.index, y=ma_l, name="Long MA"))
        fig.update_layout(height=520)
        st.plotly_chart(_epure_line(fig), use_container_width=True)

    with tabs[1]:
        st.markdown("### Price Prediction")

        mode = st.radio("Mode", ["Simple models", "GBM forecast (fan chart)"], horizontal=True)

        if mode == "Simple models":
            cA, cB, cC = st.columns([1.3, 1.7, 1.7])
            with cA:
                model = st.selectbox("Model", ["Moving Average", "Exponential Smoothing", "Linear Trend"], index=0)
            with cB:
                horizon = st.slider("Forecast periods", 5, 60, 20, 1)
            with cC:
                conf = st.slider("Confidence level", 0.80, 0.99, 0.95, 0.01)

            run = st.button("Run Prediction", use_container_width=False)

            if run:
                try:
                    res = _forecast_price(price, model=model, horizon=int(horizon), conf=float(conf))

                    fig = go.Figure()
                    fig.add_trace(go.Scatter(x=price.index, y=price, name="Price"))
                    fig.add_trace(go.Scatter(x=res.fitted.index, y=res.fitted, name="Model", opacity=0.7))
                    fig.add_trace(go.Scatter(x=res.forecast.index, y=res.forecast, name="Forecast"))
                    fig.add_trace(
                        go.Scatter(
                            x=list(res.lower.index) + list(res.upper.index[::-1]),
                            y=list(res.lower.values) + list(res.upper.values[::-1]),
                            fill="toself",
                            name=f"{int(conf*100)}% CI",
                            line=dict(width=0),
                            opacity=0.25,
                            showlegend=True,
                        )
                    )
                    fig.update_layout(height=560)
                    st.plotly_chart(_epure_line(fig), use_container_width=True)

                except Exception as e:
                    st.error(f"Forecast failed: {e}")

        else:
            fc1, fc2, fc3 = st.columns([1.2, 1.2, 1.6])
            with fc1:
                horizon_days = st.selectbox("Horizon (days)", [30, 60, 120], index=1)
            with fc2:
                n_sims = st.selectbox("Simulations", [200, 300, 500, 1000], index=1)
            with fc3:
                st.caption("GBM forecast based on daily log-returns.")

            run2 = st.button("Run GBM Forecast", use_container_width=False)
            if run2:
                try:
                    fc = gbm_forecast(price, horizon_days=int(horizon_days), n_sims=int(n_sims), conf_levels=(0.10, 0.90))
                    future_index = pd.date_range(start=price.index[-1], periods=int(horizon_days) + 1, freq="D")
                    fan = pd.DataFrame(
                        {"Low(10%)": fc["low"], "Median": fc["median"], "High(90%)": fc["high"]},
                        index=future_index,
                    )

                    fig_fc = go.Figure()
                    fig_fc.add_trace(go.Scatter(x=fan.index, y=fan["High(90%)"], line=dict(width=0), name="90%"))
                    fig_fc.add_trace(go.Scatter(x=fan.index, y=fan["Low(10%)"], line=dict(width=0), fill="tonexty", name="10%"))
                    fig_fc.add_trace(go.Scatter(x=fan.index, y=fan["Median"], name="Median"))
                    fig_fc.update_layout(height=520, title="Forecast Fan Chart (10%–90%)")
                    st.plotly_chart(_epure_line(fig_fc), use_container_width=True)
                except Exception as e:
                    st.error(f"GBM Forecast failed: {e}")

    with tabs[2]:
        mdd = max_drawdown(equity)
        vol = annualized_vol(returns)
        sr = sharpe_ratio(returns)
        total_ret = float(equity.iloc[-1] - 1.0)

        st.markdown(
            f"""
            <div class="metricgrid">
              <div class="card"><div class="m-title">Max Drawdown</div><div class="m-val">{mdd*100:.2f}%</div></div>
              <div class="card"><div class="m-title">Volatility (ann.)</div><div class="m-val">{vol*100:.2f}%</div></div>
              <div class="card"><div class="m-title">Sharpe</div><div class="m-val">{sr:.2f}</div></div>
              <div class="card"><div class="m-title">Total Return</div><div class="m-val">{total_ret*100:.2f}%</div></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("### Risk (VaR / CVaR)")
        v1, v2 = st.columns(2)
        h_var, h_cvar = historical_var_cvar(returns, level=0.95)
        p_var, p_cvar = parametric_var_cvar(returns, level=0.95)
        with v1:
            st.metric("Hist VaR 95% (daily)", f"{h_var*100:.2f}%")
            st.metric("Hist CVaR 95% (daily)", f"{h_cvar*100:.2f}%")
        with v2:
            st.metric("Param VaR 95% (daily)", f"{p_var*100:.2f}%")
            st.metric("Param CVaR 95% (daily)", f"{p_cvar*100:.2f}%")

        eq_base = equity * 100.0
        dd = (eq_base / eq_base.cummax() - 1.0) * 100.0

        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08, row_heights=[0.68, 0.32])
        fig.add_trace(go.Scatter(x=price.index, y=price, name="Price"), row=1, col=1)
        fig.add_trace(go.Scatter(x=eq_base.index, y=eq_base, name="Equity (Base 100)"), row=1, col=1)
        fig.add_trace(go.Scatter(x=dd.index, y=dd, name="Drawdown", fill="tozeroy"), row=2, col=1)
        fig.update_layout(height=620)
        fig.update_yaxes(title_text="Price / Equity", row=1, col=1)
        fig.update_yaxes(title_text="DD %", row=2, col=1)
        st.plotly_chart(_epure_line(fig), use_container_width=True)

    with tabs[3]:
        st.dataframe(prices.tail(300), use_container_width=True)


# =========================================================
# PORTFOLIO STRATEGY
# =========================================================
elif st.session_state["page"] == "Portfolio Strategy":
    st.markdown("## Portfolio Strategy")

    col1, col2, col3 = st.columns([2.2, 1.4, 1.4])
    with col1:
        assets = st.multiselect(
            "Assets (min 3 recommended)",
            options=list(ASSET_TICKERS.keys()),
            default=list(ASSET_TICKERS.keys())[:3],
        )
    with col2:
        weight_mode = st.selectbox("Weights", ["Equal Weight", "Custom Weights"], index=0)
    with col3:
        rebalance = st.selectbox("Rebalancing", ["None", "Weekly", "Monthly"], index=1)

    s1, s2 = st.columns([1, 1])
    with s1:
        period_label = st.selectbox("Period", list(PERIODS_MAP.keys()), index=6)
        period = PERIODS_MAP[period_label]
    with s2:
        initial_capital = st.number_input(
            "Initial Capital",
            min_value=1000.0,
            value=100000.0,
            step=1000.0,
            format="%.0f",
        )

    if len(assets) < 2:
        st.info("Select at least two assets.")
        st.stop()

    # ✅ Convert assets (names) -> tickers (Yahoo)
    tickers = [ASSET_TICKERS[a] for a in assets if a in ASSET_TICKERS]

    def _load_prices_for_ticker(t: str) -> pd.Series:
        # cache par ticker + période
        single_cache = CACHE_DIR / f"single_{t}_{period}_1d.csv"

        df = get_single_asset_prices(t, period=period, interval="1d")

        # si Yahoo fail -> fallback sur cache disque
        if df is None or df.empty:
            df = _load_prices_csv(single_cache)
        else:
            _save_prices_csv(df, single_cache)

        if df is None or df.empty:
            return pd.Series(dtype=float, name=t)

        # normalise la colonne
        col = "Close" if "Close" in df.columns else ("Adj Close" if "Adj Close" in df.columns else None)
        if col is None:
            return pd.Series(dtype=float, name=t)

        s = df[col].astype(float).dropna()
        s.name = t
        return s

    series_list = [_load_prices_for_ticker(t) for t in tickers]
    prices = pd.concat(series_list, axis=1).dropna(how="all")


    st.caption(f"Tickers requested: {tickers}")
    st.caption(f"Prices shape: {None if prices is None else prices.shape}")

    key = "-".join(sorted(tickers))

    
    # 🔁 map ticker -> asset name for display
    ticker_to_name = {ASSET_TICKERS[name]: name for name in ASSET_TICKERS}
    prices_named = prices.rename(columns=ticker_to_name)

    assets_ok = list(prices.columns)
    if len(assets_ok) < 2:
        st.warning("Not enough assets returned valid data.")
        st.stop()

    if weight_mode == "Equal Weight":
        w = np.ones(len(assets_ok), dtype=float)
        w = w / w.sum()
    else:
        st.markdown("### Custom weights (auto-normalized)")
        w_inputs = []
        wcols = st.columns(min(4, len(assets_ok)))
        for i, a in enumerate(assets_ok):
            with wcols[i % len(wcols)]:
                w_inputs.append(
                    st.number_input(
                        f"{a}",
                        min_value=0.0,
                        value=1.0,
                        step=0.1,
                        key=f"w_{a}",
                    )
                )
        w = np.array(w_inputs, dtype=float)
        w = (w / w.sum()) if w.sum() != 0 else np.ones(len(assets_ok), dtype=float) / len(assets_ok)

    def _portfolio_returns(prices_df: pd.DataFrame, weights: np.ndarray, rebalance_mode: str) -> pd.Series:
        rets = prices_df.pct_change().dropna()

        if rebalance_mode == "Monthly":
            reb_dates = set(rets.resample("MS").first().index)
        elif rebalance_mode == "Weekly":
            reb_dates = set(rets.resample("W-MON").first().index)
        else:
            reb_dates = set()

        w_curr = weights.copy()
        w_curr = w_curr / w_curr.sum()

        out = []
        for dt, r in rets.iterrows():
            if dt in reb_dates:
                w_curr = weights.copy()
                w_curr = w_curr / w_curr.sum()

            port_r = float(np.dot(w_curr, r.values))
            out.append(port_r)

            w_curr = w_curr * (1.0 + r.values)
            s = w_curr.sum()
            if s != 0:
                w_curr = w_curr / s

        return pd.Series(out, index=rets.index, name="Portfolio Return")

    prices = prices.dropna(how="all")
    returns_assets = prices[assets_ok].pct_change().dropna()
    if returns_assets.empty:
        st.warning("Not enough return points for the selected period.")
        st.stop()

    port_ret = _portfolio_returns(prices[assets_ok], w, rebalance).reindex(returns_assets.index).dropna()
    if port_ret.empty:
        st.warning("Portfolio returns are empty (data issue).")
        st.stop()

    equity = (1.0 + port_ret).cumprod() * float(initial_capital)
    equity.name = "Portfolio Equity"

    assets_base = (1.0 + returns_assets).cumprod()
    port_base = (1.0 + port_ret).cumprod()
    base_df = assets_base.copy()
    base_df["Portfolio"] = port_base

    tabs = st.tabs(["Allocation", "Correlation", "Metrics", "Data"])

    with tabs[0]:
        w_df = pd.DataFrame({"Asset": assets_ok, "Weight_%": w * 100.0}).sort_values("Weight_%", ascending=False)

        left, right = st.columns([1.2, 1.2])

        fig_donut = px.pie(w_df, names="Asset", values="Weight_%", hole=0.55, title="⚖️ Portfolio Allocation")
        fig_donut.update_layout(template="plotly_dark", height=420, margin=dict(l=10, r=10, t=60, b=10))
        fig_donut.update_traces(textposition="outside", textinfo="label+percent")

        fig_bar = px.bar(
            w_df.sort_values("Weight_%"),
            x="Weight_%",
            y="Asset",
            orientation="h",
            title="📊 Weight Distribution",
            template="plotly_dark",
        )
        fig_bar.update_layout(height=420, margin=dict(l=10, r=10, t=60, b=10))
        fig_bar.update_xaxes(title="Weight (%)")
        fig_bar.update_yaxes(title="")

        with left:
            st.plotly_chart(_epure_line(fig_donut), use_container_width=True)
        with right:
            st.plotly_chart(_epure_line(fig_bar), use_container_width=True)

    with tabs[1]:
        st.markdown("### Correlation Matrix")
        corr = returns_assets.corr()
        fig_corr = px.imshow(
            corr,
            text_auto=".2f",
            aspect="auto",
            title="Correlation",
        )
        fig_corr.update_layout(template="plotly_dark", height=520, margin=dict(l=10, r=10, t=60, b=10))
        st.plotly_chart(_epure_line(fig_corr), use_container_width=True)

    with tabs[2]:
        ann_vol = float(port_ret.std() * np.sqrt(252))
        ann_ret = float((1.0 + port_ret).prod() ** (252.0 / len(port_ret)) - 1.0) if len(port_ret) > 10 else float(equity.iloc[-1] / equity.iloc[0] - 1.0)
        sharpe = float((port_ret.mean() / (port_ret.std() if port_ret.std() != 0 else 1.0)) * np.sqrt(252))

        running_max = equity.cummax()
        dd = equity / running_max - 1.0
        max_dd = float(dd.min())

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("ANNUAL RETURN", f"{ann_ret*100:.1f}%")
        c2.metric("VOLATILITY", f"{ann_vol*100:.1f}%")
        c3.metric("SHARPE RATIO", f"{sharpe:.2f}")
        c4.metric("MAX DRAWDOWN", f"{max_dd*100:.1f}%")

        fig_base = px.line(base_df, title="📈 Portfolio vs Individual Assets (Base=1.0)", template="plotly_dark")
        fig_base.update_layout(height=620, margin=dict(l=10, r=10, t=60, b=10))
        fig_base.update_yaxes(title="Normalized Value (Base=1.0)")
        st.plotly_chart(_epure_line(fig_base), use_container_width=True)

        fig_eq = px.line(equity, title=f"💰 Portfolio Equity (Initial={initial_capital:,.0f})", template="plotly_dark")
        fig_eq.update_layout(height=420, margin=dict(l=10, r=10, t=60, b=10))
        fig_eq.update_yaxes(title="Equity")
        st.plotly_chart(_epure_line(fig_eq), use_container_width=True)

        st.markdown("### Portfolio Risk (VaR / CVaR)")
        v1, v2 = st.columns(2)
        h_var, h_cvar = historical_var_cvar(port_ret, level=0.95)
        p_var, p_cvar = parametric_var_cvar(port_ret, level=0.95)
        with v1:
            st.metric("Hist VaR 95% (daily)", f"{h_var*100:.2f}%")
            st.metric("Hist CVaR 95% (daily)", f"{h_cvar*100:.2f}%")
        with v2:
            st.metric("Param VaR 95% (daily)", f"{p_var*100:.2f}%")
            st.metric("Param CVaR 95% (daily)", f"{p_cvar*100:.2f}%")

        st.markdown("### Stress Tests")
        sc = st.selectbox(
            "Scenario",
            [
                "Equity crash (-20% on all selected assets)",
                "Crypto crash (-30% on crypto only)",
                "Rates shock (proxy: -10% on equities-like assets)",
            ],
            index=0,
        )

        if sc == "Equity crash (-20% on all selected assets)":
            shocks = {a: -0.20 for a in assets_ok}
        elif sc == "Crypto crash (-30% on crypto only)":
            shocks = {a: (-0.30 if ("Bitcoin" in a or "Ethereum" in a) else 0.0) for a in assets_ok}
        else:
            proxy_equities = {"SP500", "NASDAQ", "Apple", "Microsoft", "Nvidia", "Tesla"}
            shocks = {a: (-0.10 if a in proxy_equities else 0.0) for a in assets_ok}

        out = stress_test_portfolio_simple(prices[assets_ok], w, shocks)
        st.metric("Portfolio impact (approx)", f"{out['impact_pct']:+.2f}%")

        st.markdown("### Download Report")
        report_md = f"""# DeVinci Fund Management — Report

## Portfolio Strategy
Period: {period_label}
Initial capital: {initial_capital:,.0f}

### Metrics
- Annual return (approx): {ann_ret*100:.2f}%
- Volatility (ann.): {ann_vol*100:.2f}%
- Sharpe: {sharpe:.2f}
- Max drawdown: {max_dd*100:.2f}%

### Risk (daily)
- Hist VaR 95%: {h_var*100:.2f}%
- Hist CVaR 95%: {h_cvar*100:.2f}%
- Param VaR 95%: {p_var*100:.2f}%
- Param CVaR 95%: {p_cvar*100:.2f}%

### Stress Test
- Scenario: {sc}
- Impact: {out['impact_pct']:+.2f}%
"""
        st.download_button(
            "Download report (.md)",
            data=report_md.encode("utf-8"),
            file_name="devinci_report.md",
            mime="text/markdown",
        )

    with tabs[3]:
        st.markdown("### Prices (tail)")
        st.dataframe(prices_named.tail(60), use_container_width=True)

        st.markdown("### Returns (tail)")
        st.dataframe(returns_assets.tail(60), use_container_width=True)

        st.markdown("### Portfolio (tail)")
        st.dataframe(pd.DataFrame({"PortfolioReturn": port_ret, "Equity": equity}).tail(60), use_container_width=True)
