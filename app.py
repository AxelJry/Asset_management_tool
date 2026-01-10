# =========================================================
# DeVinci Fund Management — Quant Dashboard
# =========================================================

import streamlit as st
import pandas as pd
import numpy as np

import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from assets import ASSET_TICKERS, assets_by_category, get_asset_category
from data_loader import (
    get_single_asset_prices,
    get_multi_asset_prices,
)
from metrics import (
    sharpe_ratio,
    max_drawdown,
    annualized_vol,
)

# =========================================================
# Page config
# =========================================================

st.set_page_config(
    page_title="DeVinci Fund Management",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# =========================================================
# STYLE
# =========================================================

st.markdown(
    """
    <style>
    #MainMenu, footer, header {visibility: hidden;}

    [data-testid="stAppViewContainer"] {
        background: #0B0F1A;
        color: #E5E7EB;
    }

    .block-container {
        padding-top: 0.6rem;
        padding-left: 1.4rem;
        padding-right: 1.4rem;
    }

    .topnav {
        position: sticky;
        top: 0;
        z-index: 999;
        background: rgba(11,15,26,0.85);
        backdrop-filter: blur(14px);
        border-bottom: 1px solid rgba(255,255,255,0.06);
        padding: 12px 20px;
        margin-bottom: 18px;
    }

    .topbar {
        display:flex;
        align-items:center;
        justify-content:space-between;
        gap:24px;
    }

    .brand {
        display:flex;
        align-items:center;
        gap:12px;
        font-weight:900;
        font-size:16px;
        letter-spacing:-0.03em;
    }

    .logo {
        width:34px;
        height:34px;
        border-radius:10px;
        background: linear-gradient(135deg,#2563EB,#7C3AED,#DB2777);
        display:flex;
        align-items:center;
        justify-content:center;
        font-weight:900;
        color:white;
    }

    .nav-tabs {
        display:flex;
        gap:24px;
    }

    .nav-tab {
        cursor:pointer;
        padding:6px 12px;
        border-radius:999px;
        font-weight:700;
        color:#CBD5E1;
    }

    .nav-tab-active {
        background: rgba(37,99,235,0.18);
        border: 1px solid rgba(37,99,235,0.35);
        color:#F9FAFB;
    }

    .card {
        background: rgba(255,255,255,0.04);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius:18px;
        padding:14px 16px;
        box-shadow:0 16px 40px rgba(0,0,0,0.28);
    }

    .metricgrid {
        display:grid;
        grid-template-columns: repeat(4, 1fr);
        gap:12px;
    }

    .m-title {
        font-size:12px;
        color:rgba(229,231,235,0.6);
        font-weight:700;
    }

    .m-val {
        font-size:22px;
        font-weight:900;
        margin-top:6px;
    }

    .pos { color:#22C55E; font-weight:900; }
    .neg { color:#EF4444; font-weight:900; }

    </style>
    """,
    unsafe_allow_html=True,
)

# =========================================================
# Navigation state
# =========================================================

if "page" not in st.session_state:
    st.session_state["page"] = "Home"

if "selected_asset" not in st.session_state:
    st.session_state["selected_asset"] = list(ASSET_TICKERS.keys())[0]

# =========================================================
# Top navigation bar
# =========================================================

pages = ["Home", "Single Asset", "Multi-Asset", "Strategies"]

st.markdown('<div class="topnav">', unsafe_allow_html=True)
st.markdown('<div class="topbar">', unsafe_allow_html=True)

st.markdown(
    """
    <div class="brand">
        <div class="logo">D</div>
        DeVinci Fund Management
    </div>
    """,
    unsafe_allow_html=True,
)

cols = st.columns(len(pages))
for i, p in enumerate(pages):
    with cols[i]:
        active = st.session_state["page"] == p
        cls = "nav-tab nav-tab-active" if active else "nav-tab"
        if st.button(p, key=f"nav_{p}"):
            st.session_state["page"] = p

st.markdown("</div></div>", unsafe_allow_html=True)

# =========================================================
# HOME
# =========================================================

if st.session_state["page"] == "Home":
    st.markdown("## Market Overview")

    cats = assets_by_category()

    for cat, assets in cats.items():
        st.markdown(f"### {cat}")
        row = st.columns(min(4, len(assets)))

        for i, asset in enumerate(assets[:4]):
            with row[i]:
                try:
                    pxs = get_single_asset_prices(asset, period="6mo")
                    s = pxs.iloc[:, 0]
                    ret = (s.iloc[-1] / s.iloc[0] - 1) * 100
                    st.markdown(
                        f"""
                        <div class="card">
                            <b>{asset}</b><br>
                            {s.iloc[-1]:,.2f}<br>
                            <span class="{ 'pos' if ret>=0 else 'neg' }">
                                {ret:+.2f}%
                            </span>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                except Exception:
                    st.markdown(f"<div class='card'>{asset}<br>n/a</div>", unsafe_allow_html=True)

# =========================================================
# SINGLE ASSET — Quant A
# =========================================================

elif st.session_state["page"] == "Single Asset":
    st.markdown(f"## {st.session_state['selected_asset']}")

    left, right = st.columns([1.2, 2.8])

    with left:
        st.markdown('<div class="card">', unsafe_allow_html=True)

        cats = assets_by_category()
        category = st.selectbox("Category", list(cats.keys()))

        asset = st.selectbox(
            "Asset",
            cats.get(category, list(ASSET_TICKERS.keys())),
            index=0,
        )

        st.session_state["selected_asset"] = asset

        periodicity = st.selectbox("Periodicity", ["Daily", "Weekly", "Monthly"])
        strategy = st.selectbox("Strategy", ["Buy & Hold"])

        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        try:
            prices = get_single_asset_prices(asset)
            price = prices.iloc[:, 0]

            returns = price.pct_change().dropna()
            equity = (1 + returns).cumprod()

            mdd = max_drawdown(equity)
            vol = annualized_vol(returns)
            sr = sharpe_ratio(returns)

            st.markdown(
                f"""
                <div class="metricgrid">
                    <div class="card"><div class="m-title">Max Drawdown</div><div class="m-val">{mdd*100:.2f}%</div></div>
                    <div class="card"><div class="m-title">Volatility</div><div class="m-val">{vol*100:.2f}%</div></div>
                    <div class="card"><div class="m-title">Sharpe Ratio</div><div class="m-val">{sr:.2f}</div></div>
                    <div class="card"><div class="m-title">Total Return</div><div class="m-val">{equity.iloc[-1]-1:.2%}</div></div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            fig = make_subplots(specs=[[{"secondary_y": True}]])
            fig.add_trace(go.Scatter(x=price.index, y=price, name="Price"), secondary_y=False)
            fig.add_trace(go.Scatter(x=equity.index, y=equity, name="Equity"), secondary_y=True)

            fig.update_layout(template="plotly_dark", height=560)
            st.plotly_chart(fig, use_container_width=True)

        except Exception as e:
            st.error("Unable to load asset data.")

# =========================================================
# MULTI-ASSET — Quant B
# =========================================================

elif st.session_state["page"] == "Multi-Asset":
    st.markdown("## Multi-Asset Portfolio")

    assets = st.multiselect(
        "Assets",
        options=list(ASSET_TICKERS.keys()),
        default=list(ASSET_TICKERS.keys())[:3],
    )

    if len(assets) >= 2:
        prices = get_multi_asset_prices(assets)
        returns = prices.pct_change().dropna()

        weights = np.ones(len(assets)) / len(assets)
        port_ret = returns.dot(weights)
        equity = (1 + port_ret).cumprod()

        fig = px.line(prices, template="plotly_dark")
        fig.add_scatter(x=equity.index, y=equity, name="Portfolio Equity", yaxis="y2")

        fig.update_layout(
            height=600,
            yaxis2=dict(overlaying="y", side="right"),
        )

        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(returns.corr().style.format("{:.2f}"))

    else:
        st.info("Select at least two assets.")

# =========================================================
# STRATEGIES
# =========================================================

elif st.session_state["page"] == "Strategies":
    st.markdown("## Strategies & Extensions")
    st.info("Additional strategies and ML forecasts can be added here.")
