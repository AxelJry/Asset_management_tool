# =========================================================
# assets.py
# Asset universe & categories
# =========================================================

ASSET_TICKERS = {
    # Equities
    "Apple": "AAPL",
    "Microsoft": "MSFT",
    "Nvidia": "NVDA",
    "Tesla": "TSLA",
    "SP500": "^GSPC",
    "NASDAQ": "^NDX",
    "CAC 40": "^FCHI",
    "EURO STOXX 50": "^STOXX50E",

    # ETFs
    "World ETF": "URTH",
    "Emerging Markets ETF": "EEM",
    "SPY": "SPY",

    # Commodities
    "Gold": "GC=F",
    "Oil WTI": "CL=F",

    # Crypto
    "Bitcoin": "BTC-USD",
    "Ethereum": "ETH-USD",
    "Solana": "SOL-USD",
    "BNB": "BNB-USD",

}


def assets_by_category():
    return {
        "Equities": [
            "Apple", "Microsoft", "Nvidia", "Tesla",
            "SP500", "NASDAQ", "CAC 40", "EURO STOXX 50"
        ],
        "ETFs": [
            "World ETF", "Emerging Markets ETF", "SPY"
        ],
        "Commodities": [
            "Gold", "Oil WTI"
        ],
        "Crypto": [
            "Bitcoin", "Ethereum","Solana", "BNB"
        ],
    }


def get_asset_category(asset_name: str) -> str:
    for cat, assets in assets_by_category().items():
        if asset_name in assets:
            return cat
    return "Other"
