"""Evaluating recommendations against realised prices.

Compares the call
(BUY=+1, HOLD=0, SELL=-1) with the forward return over `horizon` trading days and, crucially,
reports the naive baselines (always-BUY accuracy, mean forward return) next to it.

HOLD calls make no directional claim, so directional accuracy covers only some of the dates.
The baseline to beat is therefore always-BUY on those SAME dates.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

POSITION = {"BUY": 1, "HOLD": 0, "SELL": -1}


def score_recommendations(recs: pd.DataFrame, prices: pd.DataFrame, horizon: int = 5) -> dict:
    """recs: columns [date, rating]; prices: columns [date, close]. Returns a metrics dict."""
    px = prices.sort_values("date").reset_index(drop=True)
    idx = {d: i for i, d in enumerate(px["date"])}
    rows = []
    for _, r in recs.iterrows():
        i = idx.get(pd.Timestamp(r["date"]))
        if i is None or i + horizon >= len(px):
            continue  # unknown date or no full forward window yet
        fwd = px["close"].iloc[i + horizon] / px["close"].iloc[i] - 1.0
        rows.append((POSITION[r["rating"]], fwd))
    if not rows:
        return {"n_calls": 0}
    pos = np.array([p for p, _ in rows])
    fwd = np.array([f for _, f in rows])
    directional = pos != 0
    out = {
        "horizon_days": horizon,
        "n_calls": int(len(rows)),
        "n_directional_calls": int(directional.sum()),
        "directional_accuracy": float(np.mean(np.sign(fwd[directional]) == pos[directional])) if directional.any() else None,
        # baseline to beat: always-BUY on exactly the dates the accuracy above covers
        "always_buy_accuracy_same_dates": float(np.mean(fwd[directional] > 0)) if directional.any() else None,
        "always_buy_accuracy_all_dates": float(np.mean(fwd > 0)),
        "mean_return_following_calls": float(np.mean(pos * fwd)),
        "mean_return_buy_and_hold": float(np.mean(fwd)),
    }
    out["excess_vs_buy_and_hold"] = out["mean_return_following_calls"] - out["mean_return_buy_and_hold"]
    return out


def walk_forward(pipeline, data_dir, dates, ticker=None) -> pd.DataFrame:
    """Run the pipeline as of each date (prices/news truncated to that date) and collect the calls.

    CAVEAT: fundamentals.json and report*.txt are static, so they leak future information into
    earlier dates unless you supply point-in-time files per date.
    """
    rows = []
    for d in dates:
        rec = pipeline.run(data_dir, ticker=ticker, as_of=d)
        rows.append({"date": pd.Timestamp(d), "rating": rec.rating, "score": rec.score, "agreement": rec.agreement})
    return pd.DataFrame(rows)
