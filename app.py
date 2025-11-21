import pandas as pd
import streamlit as st

from assets import ASSET_TICKERS
from data_loader import get_multi_asset_prices, get_single_asset_prices

# ---------- CONFIG GÉNÉRALE ----------
st.set_page_config(
    page_title="Projet Finance – Dashboard",
    layout="wide",
)

st.title("📈 Projet Finance – Dashboard Streamlit")

st.write(
    "Ce dashboard affiche des données de marché (indices, matières premières, obligations, crypto...) "
    "récupérées automatiquement via yfinance."
)

# ---------- SIDEBAR / MENU ----------
st.sidebar.header("Navigation")

page = st.sidebar.radio(
    "Choisis une section :",
    ["Vue des actifs", "Single asset (à venir)", "Portfolio (à venir)"]
)

# ---------- PAGE 1 : VUE DES ACTIFS ----------
if page == "Vue des actifs":
    st.subheader("📊 Vue des actifs")

    all_assets = list(ASSET_TICKERS.keys())

    selected_assets = st.multiselect(
        "Choisis un ou plusieurs actifs :",
        options=all_assets,
        default=["MSCI World", "S&P 500", "Bitcoin"],
    )

    col1, col2 = st.columns(2)
    with col1:
        start = st.date_input("Date de début", value=pd.to_datetime("2020-01-01"))
    with col2:
        end = st.date_input("Date de fin (optionnel)", value=None)

    if selected_assets:
        with st.spinner("Récupération des données..."):
            prices = get_multi_asset_prices(
                selected_assets,
                start=start.strftime("%Y-%m-%d"),
                end=None if not end else end.strftime("%Y-%m-%d"),
            )

        st.subheader("Courbes de prix")
        st.line_chart(prices)

        st.subheader("Aperçu des données")
        st.dataframe(prices.tail())
    else:
        st.info("Sélectionne au moins un actif dans la liste pour afficher les données.")

# ---------- PAGE 2 : SINGLE ASSET (PLACEHOLDER) ----------
elif page == "Single asset (à venir)":
    st.subheader("Single asset – à développer")
    st.write("Ici on mettra : rendements, Sharpe, drawdown, stratégie Moving Average, etc.")

# ---------- PAGE 3 : PORTFOLIO (PLACEHOLDER) ----------
else:
    st.subheader("Portfolio – à développer")
    st.write("Ici on mettra : portefeuille multi-actifs, corrélation, volatilité, etc.")
