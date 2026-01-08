# assets.py

ASSET_TICKERS = {
    # === Global indices / equity ETFs ===
    "MSCI World": "URTH",
    "MSCI EM": "EEM",
    "S&P 500": "^GSPC",
    "Nasdaq 100": "^NDX",
    "Dow Jones": "^DJI",
    "EuroStoxx 50": "^STOXX50E",
    "CAC 40": "^FCHI",
    "DAX": "^GDAXI",
    "FTSE 100 Index": "^FTSE",

    # Country index ETFs
    "Japan Index ETF": "EWJ",   # iShares MSCI Japan
    "UK Index ETF": "EWU",      # iShares MSCI United Kingdom
    "Korea Index ETF": "EWY",   # iShares MSCI Korea

    # === Commodities ===
    "Gold": "GC=F",
    "Silver": "SI=F",
    "Oil WTI": "CL=F",

    # === Government bonds (US) ===
    "US 20Y Treasury": "TLT",
    "US 10Y Treasury": "IEF",
    "US 1-3Y Treasury": "SHY",

    # === Euro gov bonds (proxy for French curve) ===
    # Short, medium, long euro gov bond ETFs (EUR) - used as proxy for FR curve
    "FR Gov Short": "IEGE.AS",  # iShares € Govt Bond 0-1yr
    "FR Gov Mid":   "IBGX.AS",  # iShares € Govt Bond 3-5yr
    "FR Gov Long":  "IBGM.AS",  # iShares € Govt Bond 7-10yr


    # === FX pairs (vs USD) ===
    "EURUSD": "EURUSD=X",
    "GBPUSD": "GBPUSD=X",
    "USDJPY": "USDJPY=X",
    "USDCNY": "USDCNY=X",
    "USDKRW": "USDKRW=X",
    "USDBRL": "USDBRL=X",

    # === Crypto ===
    "Bitcoin": "BTC-USD",
    "Ethereum": "ETH-USD",
    "Solana": "SOL-USD",
    "BNB": "BNB-USD",

    # === Single stocks ===
    # US tech
    "NVIDIA": "NVDA",
    "Apple": "AAPL",
    "Microsoft": "MSFT",

    # French large caps
    "LVMH": "MC.PA",
    "BNP Paribas": "BNP.PA",
    "Societe Generale": "GLE.PA",
}
