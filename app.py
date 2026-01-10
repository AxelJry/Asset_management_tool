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
    resample_price,
    strategy_buy_and_hold,
    strategy_ma_crossover,
    portfolio_volatility,
    portfolio_expected_return,
    diversification_ratio,
)

# =========================================================
# Page config
# =========================================================

st.set_page_config(
    page_title="DeVinci Fund Management",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Auto-refresh the app every 5 minutes (required)
try:
    from streamlit_autorefresh import st_autorefresh

    st_autorefresh(interval=5 * 60 * 1000, key="data_refresh")
except Exception:
    # If dependency not installed, the app still works; user can refresh manually.
    pass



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
        padding-top: 1.6rem;
        padding-left: 1.4rem;
        padding-right: 1.4rem;
        padding-bottom: 2.0rem;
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
        background: rgba(255,255,255,0.06);
        border: 1px solid rgba(255,255,255,0.10);
        border-radius:18px;
        padding:14px 16px;
        box-shadow:0 16px 40px rgba(0,0,0,0.22);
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

    # --- Controls
    colA, colB = st.columns([1, 1])
    with colA:
        period = st.selectbox("Period", ["5d", "1mo", "3mo", "6mo", "1y"], index=1)
    with colB:
        st.caption("Data source: Yahoo Finance (may fail sometimes)")

    # --- Helper: compute return + last price (+ volume if available)
    def _fetch_snapshot(asset_name: str):
        try:
            px = get_single_asset_prices(asset_name, period=period)  # Price column
            s = px.iloc[:, 0]
            last_price = float(s.iloc[-1])
            ret = float((s.iloc[-1] / s.iloc[0] - 1.0) * 100.0)
            return {"asset": asset_name, "price": last_price, "ret": ret}
        except Exception as e:
            st.write(f"DEBUG {asset_name}: {e}")
            return None


    # --- Build snapshots for ALL assets
    all_assets = list(ASSET_TICKERS.keys())
    snaps = []
    for a in all_assets:
        out = _fetch_snapshot(a)
        if out:
            snaps.append(out)

    if not snaps:
        st.error("No market data available right now. Try again later.")
        st.stop()

    df = pd.DataFrame(snaps).sort_values("ret", ascending=False)

    # --- Top 5 / Worst 5
    st.markdown("### Top Movers")
    c1, c2 = st.columns(2)

    with c1:
        st.markdown("#### Top 5 Gainers")
        for _, r in df.head(5).iterrows():
            st.markdown(
                f"""
                <div class="card">
                    <div class="m-title">{r['asset']}</div>
                    <div class="m-val">{r['price']:,.2f}</div>
                    <div class="{ 'pos' if r['ret']>=0 else 'neg' }">{r['ret']:+.2f}%</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with c2:
        st.markdown("#### Top 5 Losers")
        for _, r in df.tail(5).sort_values("ret").iterrows():
            st.markdown(
                f"""
                <div class="card">
                    <div class="m-title">{r['asset']}</div>
                    <div class="m-val">{r['price']:,.2f}</div>
                    <div class="{ 'pos' if r['ret']>=0 else 'neg' }">{r['ret']:+.2f}%</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # --- Categories view (clean)
    st.markdown("### By Category")
    cats = assets_by_category()
    for cat, assets in cats.items():
        st.markdown(f"#### {cat}")
        cols = st.columns(4)
        shown = 0

        for asset in assets:
            # Only show assets that exist in ASSET_TICKERS
            if asset not in ASSET_TICKERS:
                continue

            row = df[df["asset"] == asset]
            if row.empty:
                continue

            r = row.iloc[0]
            with cols[shown % 4]:
                st.markdown(
                    f"""
                    <div class="card">
                        <div class="m-title">{asset}</div>
                        <div class="m-val">{r['price']:,.2f}</div>
                        <div class="{ 'pos' if r['ret']>=0 else 'neg' }">{r['ret']:+.2f}%</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            shown += 1
            if shown >= 8:  # limite par catégorie pour rester épuré
                break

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

        periodicity = st.selectbox("Periodicity", ["Daily", "Weekly", "Monthly"], index=0)

        strategy = st.selectbox("Strategy", ["Buy & Hold", "MA Crossover (Momentum)"], index=0)
        fast = slow = None
        if strategy.startswith("MA"):
            fast = st.number_input("Fast MA window", min_value=2, value=20, step=1)
            slow = st.number_input("Slow MA window", min_value=3, value=100, step=1)
            if slow <= fast:
                st.warning("Slow window must be > Fast window")

        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        try:
            prices = get_single_asset_prices(asset)
            price_raw = prices.iloc[:, 0]

            # Apply periodicity (Daily/Weekly/Monthly)
            price = resample_price(price_raw, periodicity)

            if strategy == "Buy & Hold":
                strat_rets, equity = strategy_buy_and_hold(price, start=100.0)
            else:
                strat_rets, equity, _signal = strategy_ma_crossover(
                    price, fast=int(fast or 20), slow=int(slow or 100), start=100.0
                )

            mdd = max_drawdown(equity)
            vol = annualized_vol(strat_rets)
            sr = sharpe_ratio(strat_rets)

            st.markdown(
                f"""
                <div class="metricgrid">
                    <div class="card"><div class="m-title">Max Drawdown</div><div class="m-val">{mdd*100:.2f}%</div></div>
                    <div class="card"><div class="m-title">Volatility</div><div class="m-val">{vol*100:.2f}%</div></div>
                    <div class="card"><div class="m-title">Sharpe Ratio</div><div class="m-val">{sr:.2f}</div></div>
                    <div class="card"><div class="m-title">Total Return</div><div class="m-val">{(equity.iloc[-1]/100.0 - 1.0):.2%}</div></div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            fig = make_subplots(specs=[[{"secondary_y": True}]])
            fig.add_trace(go.Scatter(x=price.index, y=price, name="Price"), secondary_y=False)
            fig.add_trace(go.Scatter(x=equity.index, y=equity, name="Strategy Equity (Base 100)"), secondary_y=True)

            fig.update_layout(template="plotly_dark", height=560)
            st.plotly_chart(fig, use_container_width=True)

        except Exception as e:
            st.error("Unable to load asset data.")

# =========================================================
# MULTI-ASSET — Quant B
# =========================================================

# =========================================================
# MULTI-ASSET — Quant B
# =========================================================

elif st.session_state["page"] == "Multi-Asset":
    st.markdown("## Multi-Asset Portfolio (Quant B)")

    # --- Controls
    col1, col2, col3 = st.columns([2.2, 1.4, 1.4])

    with col1:
        assets = st.multiselect(
            "Assets (min 3 recommended)",
            options=list(ASSET_TICKERS.keys()),
            default=list(ASSET_TICKERS.keys())[:3],
        )

    with col2:
        weight_mode = st.selectbox(
            "Weights",
            ["Equal Weight", "Custom Weights"],
            index=0,
        )

    with col3:
        rebalance = st.selectbox(
            "Rebalancing",
            ["None", "Weekly", "Monthly"],
            index=1,
        )

    if len(assets) < 2:
        st.info("Select at least two assets.")
        st.stop()

    # --- Load prices
    prices = get_multi_asset_prices(assets)

    if prices is None or prices.empty:
        st.warning("No data returned for the selected assets. Try other assets or change the dates.")
        st.stop()

    # IMPORTANT: keep only assets that returned data (in case 1 fails)
    assets_ok = list(prices.columns)
    if len(assets_ok) < 2:
        st.warning("Not enough assets returned valid data. Try other selections.")
        st.stop()

    # --- Normalize assets to Base 100
    prices_norm = prices / prices.iloc[0] * 100.0

    # --- Build weights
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
                    st.number_input(f"{a}", min_value=0.0, value=1.0, step=0.1, key=f"w_{a}")
                )
        w = np.array(w_inputs, dtype=float)
        if w.sum() == 0:
            w = np.ones(len(assets_ok), dtype=float) / len(assets_ok)
        else:
            w = w / w.sum()

    # --- Portfolio simulation (Base 100) with optional rebalancing
    def _portfolio_equity_base100(prices_base100: pd.DataFrame, weights: np.ndarray, rebalance_mode: str) -> pd.Series:
        rets = prices_base100.pct_change().fillna(0.0)

        if rebalance_mode == "Monthly":
            reb_dates = set(rets.resample("MS").first().index)
        elif rebalance_mode == "Weekly":
            reb_dates = set(rets.resample("W-MON").first().index)
        else:
            reb_dates = set()

        w_curr = weights.copy()
        w_curr = w_curr / w_curr.sum()

        value = 100.0
        equity = []

        for dt, r in rets.iterrows():
            # rebalance at the start of the period
            if dt in reb_dates:
                w_curr = weights.copy()
                w_curr = w_curr / w_curr.sum()

            port_r = float(np.dot(w_curr, r.values))
            value *= (1.0 + port_r)
            equity.append(value)

            # drift weights
            w_curr = w_curr * (1.0 + r.values)
            s = w_curr.sum()
            if s != 0:
                w_curr = w_curr / s

        return pd.Series(equity, index=rets.index, name="Portfolio (Base 100)")

    equity_pf = _portfolio_equity_base100(prices_norm[assets_ok], w, rebalance)

    # --- Plot: assets + portfolio on the same axis (clean)
    plot_df = prices_norm.copy()
    plot_df["Portfolio (Base 100)"] = equity_pf

    fig = px.line(plot_df, template="plotly_dark")
    fig.update_layout(height=600, legend_title="Series")
    fig.update_yaxes(title="Base 100")

    st.plotly_chart(fig, use_container_width=True)

    # --- Metrics / correlations
    returns = prices[assets_ok].pct_change().dropna()

    # Portfolio-level metrics (annualized)
    w_ser = pd.Series(w, index=assets_ok, name="weight")
    pf_vol = portfolio_volatility(returns, w_ser)
    pf_mu = portfolio_expected_return(returns, w_ser)
    pf_dr = diversification_ratio(returns, w_ser)

    st.markdown("### Portfolio Metrics")
    st.markdown(
        f"""
        <div class="metricgrid">
            <div class="card"><div class="m-title">Expected Return (ann.)</div><div class="m-val">{pf_mu*100:.2f}%</div></div>
            <div class="card"><div class="m-title">Volatility (ann.)</div><div class="m-val">{pf_vol*100:.2f}%</div></div>
            <div class="card"><div class="m-title">Diversification Ratio</div><div class="m-val">{pf_dr:.2f}</div></div>
            <div class="card"><div class="m-title">Assets</div><div class="m-val">{len(assets_ok)}</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### Correlation Matrix")
    st.dataframe(returns.corr().style.format("{:.2f}"))


# =========================================================
# STRATEGIES
# =========================================================

elif st.session_state["page"] == "Strategies":
    st.markdown("## Strategies & Extensions")
    st.info("Additional strategies and ML forecasts can be added here.")
