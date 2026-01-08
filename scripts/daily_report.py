import os
import pandas as pd
from data_loader import get_multi_asset_prices

def main():
    assets = ["MSCI World", "S&P 500", "Bitcoin", "US 10Y Treasury"]

    prices = get_multi_asset_prices(
        assets,
        start="2015-01-01",
        end=None,
        source="yahoo",
    )

    rows = []
    for a in assets:
        if a not in prices.columns:
            continue
        s = prices[a].dropna()
        if len(s) < 3:
            continue

        ret = s.pct_change()
        vol = ret.std() * (252 ** 0.5)

        open_px = float(s.iloc[-2])
        close_px = float(s.iloc[-1])

        peak = s.cummax()
        dd = s / peak - 1.0
        mdd = float(dd.min())

        rows.append({
            "asset": a,
            "open": open_px,
            "close": close_px,
            "annual_vol": float(vol),
            "max_drawdown": mdd,
        })

    df = pd.DataFrame(rows)

    os.makedirs("reports", exist_ok=True)
    today = pd.Timestamp.today().strftime("%Y-%m-%d")
    out = f"reports/daily_report_{today}.csv"
    df.to_csv(out, index=False)
    print(f"Saved {out}")

if __name__ == "__main__":
    main()



