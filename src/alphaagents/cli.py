"""Command line:

    python -m alphaagents.cli analyze  --data data/sample/ACME
    python -m alphaagents.cli backtest --data data/sample/ACME --n-dates 20 --horizon 5
    python -m alphaagents.cli analyze  --data data/sample/ACME --provider anthropic --model claude-sonnet-5-6
"""

from __future__ import annotations

import argparse
import json

import pandas as pd

from .evaluate import score_recommendations, walk_forward
from .llm import make_client
from .pipeline import AlphaAgentsPipeline


def main(argv=None):
    ap = argparse.ArgumentParser(prog="alphaagents")
    ap.add_argument("command", choices=["analyze", "backtest"])
    ap.add_argument("--data", required=True, help="folder with prices.csv, fundamentals.json, report*.txt, news.json")
    ap.add_argument("--ticker")
    ap.add_argument("--as-of")
    ap.add_argument("--provider", default="mock", choices=["mock", "anthropic", "openai"])
    ap.add_argument("--model")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--n-dates", type=int, default=20)
    ap.add_argument("--step", type=int, default=5, help="trading days between backtest dates")
    ap.add_argument("--horizon", type=int, default=5)
    a = ap.parse_args(argv)

    pipe = AlphaAgentsPipeline(make_client(a.provider, a.model), max_rounds=a.rounds)
    if a.command == "analyze":
        print(pipe.run(a.data, ticker=a.ticker, as_of=a.as_of).to_markdown())
        return

    prices = pd.read_csv(f"{a.data}/prices.csv", parse_dates=["date"]).sort_values("date").reset_index(drop=True)
    last_start = len(prices) - a.horizon - 1
    picks = list(range(last_start - a.step * (a.n_dates - 1), last_start + 1, a.step))
    picks = [i for i in picks if i >= 60]  # need history for indicators
    recs = walk_forward(pipe, a.data, prices["date"].iloc[picks], a.ticker)
    print(recs.to_string(index=False))
    print(json.dumps(score_recommendations(recs, prices, a.horizon), indent=2))
    if a.provider == "mock":
        print("\n[mock LLM + sample data: this only demonstrates the plumbing, not any predictive skill]")


if __name__ == "__main__":
    main()
