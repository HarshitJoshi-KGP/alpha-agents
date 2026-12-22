"""Technical indicators (pure pandas/numpy)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def sma(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n, min_periods=n).mean()


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    rs = up / dn.replace(0, np.nan)
    out = 100 - 100 / (1 + rs)
    out[(dn == 0) & (up > 0)] = 100.0
    return out


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    line = close.ewm(span=fast, adjust=False).mean() - close.ewm(span=slow, adjust=False).mean()
    sig = line.ewm(span=signal, adjust=False).mean()
    return line, sig, line - sig


def bollinger(close: pd.Series, n: int = 20, k: float = 2.0):
    mid = sma(close, n)
    sd = close.rolling(n, min_periods=n).std()
    upper, lower = mid + k * sd, mid - k * sd
    pct_b = (close - lower) / (upper - lower).replace(0, np.nan)
    return lower, mid, upper, pct_b


def max_drawdown(close: pd.Series) -> float:
    """Most negative peak-to-trough return (e.g. -0.32)."""
    return float((close / close.cummax() - 1.0).min())


def annualised_vol(close: pd.Series, window: int = 252) -> float:
    r = close.pct_change().dropna().tail(window)
    return float(r.std() * np.sqrt(252)) if len(r) > 2 else float("nan")


def _last(s: pd.Series) -> float:
    v = s.dropna()
    return float(v.iloc[-1]) if len(v) else float("nan")


def technical_snapshot(close: pd.Series) -> dict:
    _, _, hist = macd(close)
    return {
        "close": float(close.iloc[-1]),
        "sma20": _last(sma(close, 20)),
        "sma50": _last(sma(close, 50)),
        "sma200": _last(sma(close, 200)),
        "rsi14": _last(rsi(close)),
        "macd_hist": _last(hist),
        "pct_b": _last(bollinger(close)[3]),
        "vol_ann": annualised_vol(close),
        "max_drawdown": max_drawdown(close.tail(252)),
        "ret_1m": float(close.iloc[-1] / close.iloc[-22] - 1) if len(close) > 22 else float("nan"),
    }


def snapshot_text(ticker: str, snap: dict, as_of) -> str:
    """Natural-language rendering of the snapshot so it can be chunked and retrieved like any document."""

    def ok(x):
        return x == x  # not NaN

    parts = [f"Technical indicators for {ticker} as of {pd.Timestamp(as_of).date()}."]
    parts.append(f"The latest close is {snap['close']:.2f}.")
    for key, label in (("sma20", "20-day"), ("sma50", "50-day"), ("sma200", "200-day")):
        if ok(snap[key]):
            rel = "above" if snap["close"] > snap[key] else "below"
            parts.append(f"Price is {rel} the {label} moving average ({snap[key]:.2f}).")
    if ok(snap["rsi14"]):
        zone = "overbought" if snap["rsi14"] > 70 else "oversold" if snap["rsi14"] < 30 else "neutral"
        parts.append(f"RSI(14) is {snap['rsi14']:.1f}, which is {zone}.")
    if ok(snap["macd_hist"]):
        tone = "bullish" if snap["macd_hist"] > 0 else "bearish"
        parts.append(f"The MACD histogram is {snap['macd_hist']:+.3f}, indicating {tone} momentum.")
    if ok(snap["vol_ann"]):
        parts.append(
            f"Annualised volatility is {snap['vol_ann']:.0%} and the one-year maximum drawdown is "
            f"{snap['max_drawdown']:.0%}."
        )
    if ok(snap["ret_1m"]):
        parts.append(f"The one-month return is {snap['ret_1m']:+.1%}.")
    return " ".join(parts)
