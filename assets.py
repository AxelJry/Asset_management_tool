# assets.py

ASSET_TICKERS = {
    # Indices / ETFs actions
    "MSCI World": "URTH",          # iShares MSCI World
    "MSCI EM": "EEM",              # Emerging Markets
    "S&P 500": "^GSPC",            # Index direct
    "Nasdaq 100": "^NDX",
    "Dow Jones": "^DJI",
    "EuroStoxx 50": "^STOXX50E",
    "CAC 40": "^FCHI",
    "DAX": "^GDAXI",
    "FTSE 100": "^FTSE",
    "Japan ETF": "EWJ",
    "Korea ETF": "EWY",

    # Matières premières
    "Gold": "GC=F",
    "Silver": "SI=F",
    "Oil WTI": "CL=F",

    # Obligations (bond ETFs)
    "US 20Y Treasury": "TLT",
    "US 10Y Treasury": "IEF",
    "US 1-3Y Treasury": "SHY",
    "Corp IG": "LQD",
    "High Yield": "HYG",

    # Immobilier
    "Global REIT": "VNQ",

    # Forex
    "EURUSD": "EURUSD=X",
    "GBPUSD": "GBPUSD=X",

    # Crypto
    "Bitcoin": "BTC-USD",
    "Ethereum": "ETH-USD",
}
