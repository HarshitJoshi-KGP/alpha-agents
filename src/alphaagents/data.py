"""Loading a ticker's inputs from a folder.

Folder layout (see data/sample/ACME):
    prices.csv         date,close[,volume]
    fundamentals.json  {"revenue_growth": 0.12, "net_margin": 0.09, ...}
    report*.txt        annual / quarterly report text
    news.json          [{"date": "2026-11-18", "headline": "...", "body": "..."}]

`yfinance` is optional: `fetch_prices_yfinance` downloads prices into this format.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd


@dataclass
class MarketContext:
    ticker: str
    prices: pd.DataFrame
    fundamentals: dict
    news: list
    reports: list
    as_of: pd.Timestamp
    notes: list = field(default_factory=list)


def load_ticker_dir(path, ticker: str | None = None, as_of=None) -> MarketContext:
    p = Path(path)
    prices = pd.read_csv(p / "prices.csv", parse_dates=["date"]).sort_values("date")
    as_of = pd.Timestamp(as_of) if as_of is not None else prices["date"].max()
    prices = prices[prices["date"] <= as_of].reset_index(drop=True)
    if prices.empty:
        raise ValueError(f"no price rows on or before {as_of.date()}")

    fpath = p / "fundamentals.json"
    fundamentals = json.loads(fpath.read_text(encoding="utf-8")) if fpath.exists() else {}

    news = []
    npath = p / "news.json"
    if npath.exists():
        for item in json.loads(npath.read_text(encoding="utf-8")):
            d = pd.Timestamp(item["date"])
            if d <= as_of:  # no look-ahead on news
                news.append({**item, "date": d})
    reports = [f.read_text(encoding="utf-8") for f in sorted(p.glob("report*.txt"))]

    notes = []
    if fundamentals or reports:
        notes.append("fundamentals/reports are static snapshots (not point-in-time): possible look-ahead in backtests")
    return MarketContext(ticker or p.name, prices, fundamentals, news, reports, as_of, notes)


def fetch_prices_yfinance(ticker: str, out_csv: str, period: str = "2y"):  # pragma: no cover
    """Optional helper (needs `pip install yfinance` and network access)."""
    import yfinance as yf

    df = yf.Ticker(ticker).history(period=period).reset_index()
    df = df.rename(columns={"Date": "date", "Close": "close", "Volume": "volume"})[["date", "close", "volume"]]
    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
    df.to_csv(out_csv, index=False)
    return df
