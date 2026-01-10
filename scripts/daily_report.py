"""Daily report generator (to be run via cron).

Creates a simple text report with key metrics for each asset:
- last price
- daily return (today vs previous close)
- open/close (if available)
- volatility (annualized, based on last N returns)
- max drawdown (over last N days)
- Sharpe ratio (rf=0 by default)

Output file example:
  reports/2026-01-10_report.txt

Usage (from repo root):
  python scripts/daily_report.py --period 6mo
"""
from __future__ import annotations

import os
import sys
import argparse
from datetime import datetime
from pathlib import Path

import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from assets import ASSET_TICKERS
from data_loader import get_single_asset_prices
from metrics import annualized_vol, max_drawdown, sharpe_ratio, equity_curve



def build_report(period: str = "6mo") -> str:
    lines: list[str] = []
    now = datetime.now()
    lines.append("DeVinci Fund Management — Daily Report")
    lines.append(f"Generated: {now:%Y-%m-%d %H:%M:%S}")
    lines.append(f"Period: {period}")
    lines.append("".ljust(80, "-"))

    for asset_name in ASSET_TICKERS.keys():
        try:
            df = get_single_asset_prices(asset_name, period=period)
            price = df["Price"].dropna()
            if len(price) < 3:
                raise RuntimeError("Not enough data")

            rets = price.pct_change().dropna()
            eq = equity_curve(rets, start=100.0)

            last_price = float(price.iloc[-1])
            prev_price = float(price.iloc[-2])
            daily_ret = (last_price / prev_price - 1.0) * 100.0

            vol = annualized_vol(rets)
            mdd = max_drawdown(eq)
            sr = sharpe_ratio(rets)

            # Best-effort open/close approximation from our adjusted close series
            open_like = float(price.iloc[-2])
            close_like = float(price.iloc[-1])

            lines.append(f"{asset_name} ({ASSET_TICKERS[asset_name]})")
            lines.append(f"  Last: {last_price:,.4f}")
            lines.append(f"  Daily ret: {daily_ret:+.2f}%")
            lines.append(f"  Open/Close (approx): {open_like:,.4f} / {close_like:,.4f}")
            lines.append(f"  Vol (ann.): {vol*100:.2f}%")
            lines.append(f"  Max DD: {mdd*100:.2f}%")
            lines.append(f"  Sharpe: {sr:.2f}")
            lines.append("".ljust(80, "-"))

        except Exception as e:
            lines.append(f"{asset_name}: FAILED to fetch/compute ({e})")
            lines.append("".ljust(80, "-"))

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--period", default="6mo", help="yfinance period (e.g., 1mo, 3mo, 6mo, 1y)")
    parser.add_argument("--outdir", default="reports", help="output directory")
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    today = datetime.now().strftime("%Y-%m-%d")
    outpath = outdir / f"{today}_report.txt"

    outpath.write_text(build_report(period=args.period), encoding="utf-8")
    print(f"Wrote report: {outpath}")


if __name__ == "__main__":
    main()
