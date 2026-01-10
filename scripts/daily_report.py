# =========================================================
# Daily report generator
# =========================================================

import pandas as pd
from datetime import datetime

from assets import ASSET_TICKERS
from data_loader import get_single_asset_prices
from metrics import sharpe_ratio, annualized_vol, max_drawdown


OUTPUT_PATH = "reports/daily_report.csv"


def generate_daily_report(start="2020-01-01"):
    rows = []

    for asset in ASSET_TICKERS.keys():
        try:
            price = get_single_asset_prices(asset, start=start)
            returns = price["Price"].pct_change().dropna()

            row = {
                "date": datetime.now().strftime("%Y-%m-%d"),
                "asset": asset,
                "last_price": price["Price"].iloc[-1],
                "daily_return": returns.iloc[-1],
                "volatility": annualized_vol(returns),
                "sharpe": sharpe_ratio(returns),
                "max_drawdown": max_drawdown(price["Price"]),
            }
            rows.append(row)

        except Exception as e:
            # Robustness: log error but continue
            rows.append({
                "date": datetime.now().strftime("%Y-%m-%d"),
                "asset": asset,
                "error": str(e),
            })

    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Daily report saved to {OUTPUT_PATH}")


if __name__ == "__main__":
    generate_daily_report()
