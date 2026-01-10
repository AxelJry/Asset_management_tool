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
from data_loader import get_single_asset_prices, get_multi_asset_prices
from metrics import sharpe_ratio, max_drawdown, annualized_vol

# Optional: autorefresh every 5 minutes (fallback-safe)
try:
    from streamlit_autorefresh import st_autorefresh
    st_autorefresh(interval=5 * 60 * 1000, key="autorefresh")
except Exception:
    pass

st.set_page_config(
    page_title="DeVinci Fund Management",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
<style>
#MainMenu, footer, header {visibility: hidden;}

[data-testid="stAppViewContainer"] {
  background: #0B0F1A;
  color: #E5E7EB;
}

.block-container{
  padding-top: 1.2rem;
  padding-left: 1.2rem;
  padding-right: 1.2rem;
  padding-bottom: 2.0rem;
}

.pos { color:#22C55E; font-weight:900; }
.neg { color:#EF4444; font-weight:900; }

.card {
  background: rgba(255,255,255,0.06);
  border: 1px solid rgba(255,255,255,0.10);
  border-radius: 18px;
  padding: 14px 16px;
  box-shadow: 0 16px 40px rgba(0,0,0,0.22);
}

.metricgrid {
  display:grid;
  grid-template-columns: repeat(4, 1fr);
  gap:12px;
}
.m-title {
  font-size:12px;
  color: rgba(229,231,235,0.65);
  font-weight:700;
}
.m-val {
  font-size:22px;
  font-weight:900;
  margin-top:6px;
}

/* Inputs */
div[data-baseweb="select"] > div {
  background: rgba(17, 24, 39, 0.90) !important;
  color: #E5E7EB !important;
  border: 1px solid rgba(255,255,255,0.10) !important;
  border-radius: 12px !important;
}
div[data-baseweb="select"] span { color: #E5E7EB !important; }

/* Topbar */
.topnav {
  position: sticky;
  top: 0;
  z-index: 999;
  background: rgba(11,15,26,0.80);
  backdrop-filter: blur(14px);
  border-bottom: 1px solid rgba(255,255,255,0.06);
  padding: 12px 18px;
  margin-bottom: 14px;
  border-radius: 16px;
}
.topbar {
  display:flex;
  align-items:center;
  justify-content:space-between;
  gap:16px;
}
.brand {
  display:flex;
  align-items:center;
  gap:10px;
  font-weight:900;
  letter-spacing:-0.02em;
}
.logo {
  width: 38px;
  height: 38px;
  border-radius: 12px;
  display:flex;
  align-items:center;
  justify-content:center;
  font-weight:900;
  background: linear-gradient(135deg, #22c55e 0%, #3b82f6 100%);
  color: #0B0F1A;
  box-shadow: 0 10px 30px rgba(0,0,0,0.35);
}
.brand-subtitle {
  font-size: 12px;
  font-weight: 700;
  color: rgba(229,231,235,0.55);
  margin-top: 2px;
}

/* Radio nav pills */
div[role="radiogroup"] { gap: 10px; }
div[role="radiogroup"] > label {
  background: rgba(255,255,255,0.06);
  border: 1px solid rgba(255,255,255,0.10);
  border-radius: 999px;
  padding: 6px 12px;
}
div[role="radiogroup"] > label:hover {
  border-color: rgba(59,130,246,0.45);
}
div[role="radiogroup"] > label span {
  color: #E5E7EB !important;
  font-weight: 800;
}

/* Watchlist cards */
.grid-card{
  background: rgba(255,255,255,0.06);
  border: 1px solid rgba(255,255,255,0.10);
  border-radius: 18px;
  padding: 14px 14px;
  box-shadow: 0 16px 40px rgba(0,0,0,0.22);
  min-height: 120px;
}
.card-kicker{
  font-size: 11px;
  color: rgba(229,231,235,0.55);
  font-weight: 800;
  text-transform: uppercase;
  letter-spacing: 0.06em;
}
.card-title{
  margin-top: 6px;
  font-size: 14px;
  font-weight: 900;
  color: #F9FAFB;
}
.card-price{
  margin-top: 8px;
  font-size: 22px;
  font-weight: 900;
  letter-spacing: -0.01em;
}
.card-change{
  margin-top: 6px;
  font-size: 13px;
  font-weight: 900;
}
</style>
""",
    unsafe_allow_html=True,
)

pages = ["Home", "Single Asset", "Multi-Asset", "Strategies"]
if "page" not in st.session_state:
    st.session_state["page"] = "Home"
if "selected_asset" not in st.session_state:
    st.session_state["selected_asset"] = list(ASSET_TICKERS.keys())[0]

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
selected_page = st.radio(
    "Navigation",
    pages,
    index=current_idx,
    horizontal=True,
    label_visibility="collapsed",
)
st.session_state["page"] = selected_page


def _fmt_price(x: float) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "-"
    if abs(x) >= 1000:
        return f"${x:,.2f}"
    if abs(x) >= 1:
        return f"${x:,.4f}"
    return f"${x:,.6f}"


if st.session_state["page"] == "Home":
    st.markdown("# Market Overview")

    left, right = st.columns([1.2, 1])
    with left:
        period = st.selectbox("Period", ["5d", "1mo", "3mo", "6mo", "1y"], index=1)
    with right:
        st.caption("Data source: Yahoo Finance (may fail sometimes)")

    watchlist = [
        "SP500", "NASDAQ", "Apple", "Microsoft", "Nvidia",
        "Tesla", "Gold", "Oil WTI", "Bitcoin", "Ethereum",
    ]
    watchlist = [a for a in watchlist if a in ASSET_TICKERS]

    @st.cache_data(ttl=300, show_spinner=False)
    def _snapshots(period_: str) -> pd.DataFrame:
        rows = []
        for asset_name in watchlist:
            try:
                df = get_single_asset_prices(asset_name, period=period_)
                s = df["Price"].dropna()
                if len(s) < 2:
                    continue
                last = float(s.iloc[-1])
                first = float(s.iloc[0])
                ret = (last / first - 1.0) * 100.0
                rows.append(
                    {
                        "Asset": asset_name,
                        "Ticker": ASSET_TICKERS[asset_name],
                        "Last": last,
                        "Change_%": ret,
                        "Category": get_asset_category(asset_name),
                    }
                )
            except Exception:
                continue
        return pd.DataFrame(rows)

    snaps = _snapshots(period)

    st.markdown("### Main Watchlist")
    if snaps.empty:
        st.warning("No market data available right now (Yahoo Finance may be throttling). Try again later.")
        st.stop()

    cols = st.columns(5)
    for i, row in snaps.reset_index(drop=True).iterrows():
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
    movers = snaps.sort_values("Change_%", ascending=False).reset_index(drop=True)
    winners = movers.head(5)[["Asset", "Ticker", "Last", "Change_%", "Category"]].copy()
    losers = movers.tail(5).sort_values("Change_%")[["Asset", "Ticker", "Last", "Change_%", "Category"]].copy()

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Top 5 Winners")
        st.dataframe(winners, use_container_width=True)
    with c2:
        st.markdown("#### Top 5 Losers")
        st.dataframe(losers, use_container_width=True)

    st.markdown("### Performance by Category")
    cat = snaps.groupby("Category")["Change_%"].mean().sort_values(ascending=False).reset_index()
    fig = px.bar(cat, x="Category", y="Change_%")
    fig.update_layout(
        template="plotly_dark",
        height=360,
        margin=dict(l=10, r=10, t=20, b=10),
        yaxis_title="Return over period (%)",
    )
    st.plotly_chart(fig, use_container_width=True)

elif st.session_state["page"] == "Single Asset":
    st.markdown("## Single Asset (Quant A)")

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
        period = st.selectbox("Period", ["1mo", "3mo", "6mo", "1y", "5y"], index=2)
        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        try:
            prices = get_single_asset_prices(asset, period=period)
            price = prices["Price"].dropna()
            returns = price.pct_change().dropna()
            equity = (1 + returns).cumprod()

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

            fig = make_subplots(specs=[[{"secondary_y": True}]])
            fig.add_trace(go.Scatter(x=price.index, y=price, name="Price"), secondary_y=False)
            fig.add_trace(go.Scatter(x=equity.index, y=equity * 100.0, name="Equity (Base 100)"), secondary_y=True)
            fig.update_layout(template="plotly_dark", height=560, margin=dict(l=10, r=10, t=30, b=10))
            st.plotly_chart(fig, use_container_width=True)

        except Exception:
            st.error("Unable to load asset data.")

elif st.session_state["page"] == "Multi-Asset":
    st.markdown("## Multi-Asset Portfolio (Quant B)")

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

    if len(assets) < 2:
        st.info("Select at least two assets.")
        st.stop()

    prices = get_multi_asset_prices(assets)
    if prices is None or prices.empty:
        st.warning("No data returned for the selected assets.")
        st.stop()

    assets_ok = list(prices.columns)
    if len(assets_ok) < 2:
        st.warning("Not enough assets returned valid data.")
        st.stop()

    prices_norm = prices / prices.iloc[0] * 100.0

    if weight_mode == "Equal Weight":
        w = np.ones(len(assets_ok), dtype=float)
        w = w / w.sum()
    else:
        st.markdown("### Custom weights (auto-normalized)")
        w_inputs = []
        wcols = st.columns(min(4, len(assets_ok)))
        for i, a in enumerate(assets_ok):
            with wcols[i % len(wcols)]:
                w_inputs.append(st.number_input(f"{a}", min_value=0.0, value=1.0, step=0.1, key=f"w_{a}"))
        w = np.array(w_inputs, dtype=float)
        w = (w / w.sum()) if w.sum() != 0 else np.ones(len(assets_ok), dtype=float) / len(assets_ok)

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
            if dt in reb_dates:
                w_curr = weights.copy()
                w_curr = w_curr / w_curr.sum()

            port_r = float(np.dot(w_curr, r.values))
            value *= (1.0 + port_r)
            equity.append(value)

            w_curr = w_curr * (1.0 + r.values)
            s = w_curr.sum()
            if s != 0:
                w_curr = w_curr / s

        return pd.Series(equity, index=rets.index, name="Portfolio (Base 100)")

    equity_pf = _portfolio_equity_base100(prices_norm[assets_ok], w, rebalance)

    plot_df = prices_norm.copy()
    plot_df["Portfolio (Base 100)"] = equity_pf

    fig = px.line(plot_df, template="plotly_dark")
    fig.update_layout(height=600, legend_title="Series", margin=dict(l=10, r=10, t=30, b=10))
    fig.update_yaxes(title="Base 100")
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Correlation Matrix")
    returns = prices[assets_ok].pct_change().dropna()
    st.dataframe(returns.corr().style.format("{:.2f}"), use_container_width=True)

else:
    st.markdown("## Strategies & Extensions")
    st.info("Additional strategies and ML forecasts can be added here.")
