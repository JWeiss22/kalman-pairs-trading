"""Price loading with a local CSV cache (data/*.csv is git-ignored)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def load_prices(
    tickers=("MA", "V"),
    start: str = "2010-01-01",
    end: str = "2026-09-01",
    cache: bool = True,
) -> pd.DataFrame:
    """Daily adjusted close prices, one column per ticker, rows with any gap dropped."""
    path = DATA_DIR / f"prices_{'_'.join(tickers)}_{start}_{end}.csv"
    if cache and path.exists():
        return pd.read_csv(path, index_col=0, parse_dates=True)

    import yfinance as yf

    raw = yf.download(list(tickers), start=start, end=end, auto_adjust=True, progress=False)
    prices = raw["Close"][list(tickers)].dropna()
    prices.index.name = "date"
    if cache:
        DATA_DIR.mkdir(exist_ok=True)
        prices.to_csv(path)
    return prices
