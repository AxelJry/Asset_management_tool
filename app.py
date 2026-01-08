import numpy as np
import pandas as pd
import plotly.express as px

import streamlit as st
from streamlit_autorefresh import st_autorefresh

from assets import ASSET_TICKERS
from data_loader import get_single_asset_prices
from data_loader import get_multi_asset_prices
from metrics import max_drawdown, sharpe_ratio, annualized_vol, cagr


# =========================================================
#  BACKTEST HELPERS
# =========================================================

def compute_portfolio_equity_from_returns(port_ret, initial_capital):
    equity = (1.0 + port_ret).cumprod() * initial_capital
    return equity


def backtest_buy_hold_equal_weight(prices, initial_capital=10000.0):
    """Buy & Hold, equal weight, pas de rebalancement."""
    rets = prices.pct_change().dropna()
    n = rets.shape[1]
    if n == 0:
        raise ValueError("Aucun actif pour la strategie Buy & Hold.")
    w = np.ones(n) / float(n)
    port_ret = rets.dot(w)
    equity = compute_portfolio_equity_from_returns(port_ret, initial_capital)
    equity.name = "Buy & Hold (EW)"
    return equity


def backtest_buy_hold_60_40(prices, initial_capital=10000.0):
    """
    60% actions / 40% obligations.
    Classe les actifs selon leur nom.
    """

    equity_assets = {
        "MSCI World", "MSCI EM", "S&P 500", "Nasdaq 100", "Dow Jones",
        "EuroStoxx 50", "CAC 40", "DAX", "FTSE 100 Index",
        "Japan Index ETF", "UK Index ETF", "Korea Index ETF",
        "NVIDIA", "Apple", "Microsoft", "LVMH", "BNP Paribas", "Societe Generale"
    }

    bond_assets = {
        "US 20Y Treasury", "US 10Y Treasury", "US 1-3Y Treasury",
        "FR Gov Short", "FR Gov Mid", "FR Gov Long",
        "Corp IG", "High Yield"
    }

    cols = list(prices.columns)
    eq_cols = [c for c in cols if c in equity_assets]
    bd_cols = [c for c in cols if c in bond_assets]

    if len(eq_cols) == 0 or len(bd_cols) == 0:
        raise ValueError("Besoin d'au moins un actif actions et un actif obligataire pour le 60/40.")

    rets = prices.pct_change().dropna()

    w_eq = np.ones(len(eq_cols)) / float(len(eq_cols))
    w_bd = np.ones(len(bd_cols)) / float(len(bd_cols))

    port_ret = (
        0.60 * rets[eq_cols].dot(w_eq) +
        0.40 * rets[bd_cols].dot(w_bd)
    )

    equity = compute_portfolio_equity_from_returns(port_ret, initial_capital)
    equity.name = "60/40 (Actions/Obligations)"
    return equity


def backtest_equal_weight_monthly_rebal(prices, initial_capital=10000.0):
    """Equal weight avec rebalancement mensuel."""
    monthly_prices = prices.resample("M").last().dropna(how="all")
    m_rets = monthly_prices.pct_change().dropna()
    n = m_rets.shape[1]
    if n == 0:
        raise ValueError("Aucun actif pour la strategie EW monthly rebal.")
    w = np.ones(n) / float(n)
    port_ret = m_rets.dot(w)
    equity = compute_portfolio_equity_from_returns(port_ret, initial_capital)
    equity.name = "Equal Weight (monthly rebalance)"
    return equity


def backtest_momentum_top1_monthly(prices, lookback_months=6, initial_capital=10000.0):
    """Momentum simple : chaque mois, investit dans l'actif avec la meilleure perf sur 6/12 mois."""
    monthly_prices = prices.resample("M").last().dropna(how="all")
    if len(monthly_prices) < lookback_months + 2:
        raise ValueError("Pas assez de donnees pour le momentum.")

    perf_lb = monthly_prices / monthly_prices.shift(lookback_months) - 1.0
    scores = perf_lb.shift(1)
    m_rets = monthly_prices.pct_change()

    idx = scores.index.intersection(m_rets.index)
    scores = scores.loc[idx]
    m_rets = m_rets.loc[idx]

    best = scores.idxmax(axis=1)

    cols = list(m_rets.columns)
    col_map = {c: i for i, c in enumerate(cols)}
    row_indices = np.arange(len(m_rets))
    chosen_indices = np.array([col_map[a] for a in best])
    chosen_rets = m_rets.to_numpy()[row_indices, chosen_indices]

    port_ret = pd.Series(chosen_rets, index=m_rets.index)
    equity = compute_portfolio_equity_from_returns(port_ret, initial_capital)
    return equity


def backtest_momentum_6m(prices, initial_capital=10000.0):
    equity = backtest_momentum_top1_monthly(prices, lookback_months=6, initial_capital=initial_capital)
    equity.name = "Momentum 6M Top1"
    return equity


def backtest_momentum_12m(prices, initial_capital=10000.0):
    equity = backtest_momentum_top1_monthly(prices, lookback_months=12, initial_capital=initial_capital)
    equity.name = "Momentum 12M Top1"
    return equity


def backtest_trend_ma200(prices, initial_capital=10000.0, ma_window=200):
    """
    Trend following : investi sur les actifs dont le prix > MA200 (egal-weight),
    sinon cash (rendement 0).
    """
    ma = prices.rolling(ma_window).mean()
    signal = (prices > ma).astype(float)

    rets = prices.pct_change().fillna(0.0)

    signal_sum = signal.sum(axis=1).replace(0.0, np.nan)
    weights = signal.div(signal_sum, axis=0).fillna(0.0)

    port_ret = (rets * weights).sum(axis=1)
    port_ret = port_ret.loc[rets.index]
    port_ret = port_ret.fillna(0.0)

    equity = compute_portfolio_equity_from_returns(port_ret, initial_capital)
    equity.name = "Trend Following MA200"
    return equity


# =========================================================
#  UI CONFIG - DARK & MINIMAL
# =========================================================

st.set_page_config(
    page_title="Asset Dashboard",
    layout="wide",
)

# Fond sombre + padding leger
st.markdown(
    """
    <style>
    [data-testid="stAppViewContainer"] {
        background-color: #050816;
        color: #F9FAFB;
    }
    [data-testid="stSidebar"] {
        background-color: #020617;
    }
    .block-container {
        padding-top: 1.2rem;
        padding-left: 2rem;
        padding-right: 2rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("📈 Multi-Asset Dashboard")
st_autorefresh(interval=5 * 60 * 1000, key="refresh_5min")


tabs = st.tabs(["🎯 Single Asset", "🌍 Marché", "📊 Stratégies", "🧺 Portefeuille"])


# =========================================================
#  ONGLET SINGLE ASSET
# =========================================================
with tabs[0]:
    st.subheader("Single Asset Analysis")

    all_assets = list(ASSET_TICKERS.keys())
    asset = st.selectbox("Actif", options=all_assets, index=0)

    c1, c2 = st.columns(2)
    with c1:
        sa_start = st.date_input("Date de début", value=pd.to_datetime("2015-01-01"), key="sa_start")
    with c2:
        sa_end = st.date_input("Date de fin", value=pd.to_datetime("today"), key="sa_end")

    sa_capital = st.number_input(
        "Capital initial",
        min_value=1000.0,
        max_value=1_000_000.0,
        value=10000.0,
        step=1000.0,
        key="sa_capital",
    )

    strat = st.selectbox(
        "Stratégie (single asset)",
        ["Buy & Hold", "Momentum (N jours)", "Trend MA (N jours)"],
        key="sa_strat_choice",
    )

    if sa_end <= sa_start:
        st.error("La date de fin doit être après la date de début.")
    else:
        price = get_single_asset_prices(
            asset,
            start=sa_start.strftime("%Y-%m-%d"),
            end=sa_end.strftime("%Y-%m-%d"),
            source="yahoo",
        )

        if price is None or price.empty:
            st.warning("Aucune donnée pour cet actif / cette période.")
        else:
            rets = price.pct_change().dropna()

            if strat == "Buy & Hold":
                equity = (1.0 + rets).cumprod() * sa_capital
                equity_name = "Equity - Buy&Hold"

            elif strat == "Momentum (N jours)":
                lookback = st.slider("Lookback (jours)", 10, 252, 60, key="sa_mom_lb")
                mom = price / price.shift(lookback) - 1.0
                signal = (mom > 0).shift(1).fillna(False).astype(float)
                strat_ret = rets * signal.loc[rets.index]
                equity = (1.0 + strat_ret).cumprod() * sa_capital
                equity_name = f"Equity - Momentum {lookback}j"

            else:
                ma_window = st.slider("MA window (jours)", 20, 400, 200, key="sa_ma_w")
                ma = price.rolling(ma_window).mean()
                signal = (price > ma).shift(1).fillna(False).astype(float)
                strat_ret = rets * signal.loc[rets.index]
                equity = (1.0 + strat_ret).cumprod() * sa_capital
                equity_name = f"Equity - Trend MA{ma_window}"

            df_plot = pd.DataFrame(
                {"Date": equity.index, "Price": price.loc[equity.index].values, equity_name: equity.values}
            )

            fig = px.line(
                df_plot.melt(id_vars="Date", var_name="Series", value_name="Value"),
                x="Date",
                y="Value",
                color="Series",
                template="plotly_dark",
            )
            fig.update_layout(height=520, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig, use_container_width=True)

            strat_returns = equity.pct_change().dropna()
            cA, cB, cC, cD = st.columns(4)
            cA.metric("Max Drawdown", f"{max_drawdown(equity)*100:.1f}%")
            cB.metric("Vol annualisée", f"{annualized_vol(strat_returns)*100:.1f}%")
            shrp = sharpe_ratio(strat_returns, rf=0.0)
            cC.metric("Sharpe (rf=0)", f"{shrp:.2f}" if shrp == shrp else "NA")
            growth = cagr(equity)
            cD.metric("CAGR", f"{growth*100:.1f}%" if growth == growth else "NA")


# =========================================================
#  ONGLET MARCHÉ
# =========================================================
with tabs[1]:
    st.subheader("Vue Marché")

    all_assets = list(ASSET_TICKERS.keys())

    col_filtres, col_vide = st.columns([3, 1])

    with col_filtres:
        assets_market = st.multiselect(
            "Actifs à afficher",
            options=all_assets,
            default=["MSCI World", "S&P 500", "Bitcoin"],
        )

        c1, c2 = st.columns(2)
        with c1:
            start_date = st.date_input("Date de début", value=pd.to_datetime("2010-01-01"), key="mkt_start")
        with c2:
            end_date = st.date_input("Date de fin", value=pd.to_datetime("today"), key="mkt_end")

        scale_mode = st.radio("Échelle", ["Linéaire", "Logarithmique"], index=0, horizontal=True, key="mkt_scale")
        normalize = st.checkbox("Normaliser (Base 100)", value=True, key="mkt_norm")

    if not assets_market:
        st.info("Choisis au moins un actif.")
    else:
        if end_date <= start_date:
            st.error("La date de fin doit être après la date de début.")
        else:
            with st.spinner("Chargement des données..."):
                prices = get_multi_asset_prices(
                    assets_market,
                    start=start_date.strftime("%Y-%m-%d"),
                    end=end_date.strftime("%Y-%m-%d"),
                    source="yahoo",
                )

            prices = prices.loc[:, ~prices.columns.duplicated()]
            prices = prices.dropna(how="all")

            if prices.empty:
                st.warning("Aucune donnée pour cette période.")
            else:
                if normalize:
                    data = prices / prices.iloc[0] * 100.0
                    y_label = "Index (Base 100)"
                else:
                    data = prices
                    y_label = "Prix"

                df_plot = data.reset_index()
                date_col = df_plot.columns[0]
                df_plot = df_plot.melt(id_vars=date_col, var_name="Asset", value_name="Value")

                fig = px.line(
                    df_plot,
                    x=date_col,
                    y="Value",
                    color="Asset",
                    template="plotly_dark",
                )

                if scale_mode == "Logarithmique":
                    fig.update_yaxes(type="log")

                fig.update_layout(
                    height=600,
                    margin=dict(l=10, r=10, t=40, b=10),
                    xaxis_title="Date",
                    yaxis_title=y_label,
                    legend_title="Actifs",
                )

                st.plotly_chart(fig, use_container_width=True)

                with st.expander("Dernières lignes des données"):
                    st.dataframe(prices.tail().reset_index(names="Date"))


# =========================================================
#  ONGLET STRATEGIES
# =========================================================
with tabs[2]:
    st.subheader("Backtests de stratégies")

    strat_assets = st.multiselect(
        "Univers d'actifs pour la stratégie",
        options=list(ASSET_TICKERS.keys()),
        default=["MSCI World", "S&P 500", "US 10Y Treasury"],
        key="bt_universe",
    )

    col1, col2 = st.columns(2)
    with col1:
        bt_start = st.date_input("Début du backtest", value=pd.to_datetime("2010-01-01"), key="bt_start")
    with col2:
        bt_end = st.date_input("Fin du backtest", value=pd.to_datetime("today"), key="bt_end")

    initial_capital = st.number_input(
        "Capital initial",
        min_value=1000.0,
        max_value=1_000_000.0,
        value=10000.0,
        step=1000.0,
        key="bt_capital",
    )

    strat_choice = st.selectbox(
        "Stratégie",
        [
            "Buy & Hold (Equal Weight)",
            "Buy & Hold 60/40",
            "Equal Weight Monthly Rebalance",
            "Momentum 6M Top1",
            "Momentum 12M Top1",
            "Trend Following MA200",
        ],
        key="bt_choice",
    )

    if not strat_assets:
        st.info("Choisis au moins un actif.")
    elif bt_end <= bt_start:
        st.error("La date de fin doit être après la date de début.")
    else:
        with st.spinner("Chargement des données..."):
            prices_bt = get_multi_asset_prices(
                strat_assets,
                start=bt_start.strftime("%Y-%m-%d"),
                end=bt_end.strftime("%Y-%m-%d"),
                source="yahoo",
            )

        prices_bt = prices_bt.loc[:, ~prices_bt.columns.duplicated()]
        prices_bt = prices_bt.dropna(how="all")

        if prices_bt.empty:
            st.warning("Pas de données pour cette période / univers.")
        else:
            try:
                if strat_choice == "Buy & Hold (Equal Weight)":
                    equity = backtest_buy_hold_equal_weight(prices_bt, initial_capital)
                elif strat_choice == "Buy & Hold 60/40":
                    equity = backtest_buy_hold_60_40(prices_bt, initial_capital)
                elif strat_choice == "Equal Weight Monthly Rebalance":
                    equity = backtest_equal_weight_monthly_rebal(prices_bt, initial_capital)
                elif strat_choice == "Momentum 6M Top1":
                    equity = backtest_momentum_6m(prices_bt, initial_capital)
                elif strat_choice == "Momentum 12M Top1":
                    equity = backtest_momentum_12m(prices_bt, initial_capital)
                elif strat_choice == "Trend Following MA200":
                    equity = backtest_trend_ma200(prices_bt, initial_capital)
                else:
                    equity = None
            except ValueError as e:
                st.error(str(e))
                equity = None

            if equity is not None:
                df_eq = equity.rename("Equity").reset_index()
                df_eq.columns = ["Date", "Equity"]

                fig_eq = px.line(
                    df_eq,
                    x="Date",
                    y="Equity",
                    template="plotly_dark",
                )
                fig_eq.update_layout(
                    title=f"Performance de la stratégie : {strat_choice}",
                    height=500,
                    margin=dict(l=10, r=10, t=50, b=10),
                )

                st.plotly_chart(fig_eq, use_container_width=True)

                final_val = float(equity.iloc[-1])
                total_ret = (final_val / initial_capital - 1.0) * 100.0

                st.metric(
                    "Valeur finale du portefeuille",
                    f"{final_val:,.0f} €",
                    f"{total_ret:.1f} %",
                )


# =========================================================
#  ONGLET PORTEFEUILLE
# =========================================================
with tabs[3]:
    st.subheader("Configuration du portefeuille")

    if "portfolio_cfg" not in st.session_state:
        st.session_state["portfolio_cfg"] = {}

    cfg = st.session_state["portfolio_cfg"]

    col_a, col_b = st.columns(2)

    with col_a:
        cfg["capital"] = st.number_input(
            "Montant cible du portefeuille",
            min_value=1000.0,
            max_value=1_000_000.0,
            value=cfg.get("capital", 20000.0),
            step=1000.0,
            key="pf_capital",
        )

        cfg["risk_level"] = st.slider(
            "Niveau de risque (1 = très prudent, 10 = très agressif)",
            min_value=1,
            max_value=10,
            value=cfg.get("risk_level", 5),
            key="pf_risk",
        )

    with col_b:
        cfg["name"] = st.text_input(
            "Nom de la stratégie",
            value=cfg.get("name", "Core Global Multi-Asset"),
            key="pf_name",
        )

    cfg["description"] = st.text_area(
        "Description détaillée",
        value=cfg.get(
            "description",
            "Exemple : portefeuille diversifié global avec actions, obligations, devises et crypto.",
        ),
        height=160,
        key="pf_desc",
    )

    cfg["universe"] = st.multiselect(
        "Univers d'actifs considérés",
        options=list(ASSET_TICKERS.keys()),
        default=cfg.get(
            "universe",
            ["MSCI World", "MSCI EM", "US 10Y Treasury", "Gold", "EURUSD", "Bitcoin"],
        ),
        key="pf_universe",
    )

    st.success("Configuration de portefeuille sauvegardée dans la session.")
    st.json(cfg)
