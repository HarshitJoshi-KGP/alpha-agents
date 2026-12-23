# AlphaAgents: multi-agent equity research with structured debate

[![tests](https://github.com/HarshitJoshi-KGP/alpha-agents/actions/workflows/tests.yml/badge.svg)](https://github.com/HarshitJoshi-KGP/alpha-agents/actions/workflows/tests.yml)
[![Live demo](https://img.shields.io/badge/demo-Streamlit-ff4b4b.svg)](https://crmmjt3sjqmd3ns9bwfwpu.streamlit.app/)

Five analyst agents study a stock from different angles, debate over several rounds, and a
portfolio manager turns the result into an explained **BUY / HOLD / SELL**.

Independent implementation inspired by the paper
[AlphaAgents](https://arxiv.org/abs/2508.11152) (Zhao et al., 2025). It is not the authors'
code. The paper uses fundamental, sentiment and valuation agents. This project adds
technical, risk and portfolio-manager agents, numeric pre-scores, and a numeric stopping rule
for the debate.

> **No claim of predictive skill.** The bundled demo uses a fictional company, random-walk
> prices and a mock LLM. It shows that the system works, not that it can pick stocks.
> Not investment advice.

## How it works

```
prices, fundamentals, reports, news
      │  semantic chunking → embeddings → vector store
      ▼
5 analysts: numeric pre-score + retrieved context → LLM → {score, confidence, rationale, evidence}
      │  debate: each sees the others' stances and may revise
      ▼
portfolio manager: weighted vote → BUY / HOLD / SELL, with evidence and dissent
```

| Agent | Looks at | Pre-score from |
|---|---|---|
| fundamental | growth, margins, leverage, ROE | `fundamentals.json` |
| valuation | P/E against sector, PEG, free cash flow yield | `fundamentals.json` |
| technical | trend, RSI, MACD | `prices.csv` |
| sentiment | news tone, weighted by recency | `news.json` |
| risk (devil's advocate) | volatility, drawdown, event risk | `prices.csv` |
| portfolio manager | the five stances | none |

* **Debate.** Round 1 is independent. From round 2 every analyst sees the others' previous
  stances. It stops when at least 80% share a rating and no score moved more than 0.05, or at
  the round limit (default 3).
* **Retrieval.** Documents are split where neighbouring sentences are least similar. The top
  20 chunks are re-ranked to 4 with MMR to remove near-duplicates.
* **Bad LLM output.** If a reply is not valid JSON, or its numbers are not finite, the agent
  falls back to its pre-score and the stance is flagged.
* **No look-ahead on prices or news.** Backtests cut both off at each date.

## Dashboard

```
pip install -r requirements.txt
streamlit run app.py
```

Watch the agents change their minds round by round, open each one's evidence, and run a backtest. It works
offline on the sample company. Visitors can paste their own Groq or Anthropic key to use a real model;
it is kept for that session only. To host it on Streamlit Community Cloud, set the main file to `app.py`. No secrets needed.

![Dashboard](docs/dashboard.png)

## Run

```
pip install -e .
python -m alphaagents.cli analyze  --data data/sample/ACME      # offline, no API key
python -m alphaagents.cli backtest --data data/sample/ACME --n-dates 20 --horizon 5
```

Sample output: [analysis](examples/ACME_demo_output.md),
[backtest](examples/ACME_demo_backtest.txt).

### With a real LLM

```
pip install -e ".[llm]"

# Anthropic: set ANTHROPIC_API_KEY
python -m alphaagents.cli analyze --data data/sample/ACME --provider anthropic

# OpenAI, or any OpenAI-compatible API: set OPENAI_API_KEY, and OPENAI_BASE_URL if needed
python -m alphaagents.cli analyze --data data/sample/ACME --provider openai --model MODEL_NAME
```

For Groq, set `OPENAI_BASE_URL` to `https://api.groq.com/openai/v1` and use a Groq key.

### With your own stock

Make a folder with `prices.csv` (`date,close[,volume]`) and any of `fundamentals.json`,
`report*.txt` and `news.json`, in the format of `data/sample/ACME`.
`alphaagents.data.fetch_prices_yfinance("AAPL", "prices.csv")` downloads prices if `yfinance`
is installed.

For better retrieval, swap in neural embeddings and ChromaDB:

```python
from alphaagents.rag import ChromaStore, SentenceTransformerEmbedder
AlphaAgentsPipeline(llm, embedder=SentenceTransformerEmbedder(), store_factory=ChromaStore)
```

## Evaluation

The backtest reports directional accuracy next to **always-BUY on the same dates**, and mean
return next to buy-and-hold. On the demo the two accuracies are equal (0.60) and calls return
less than buy-and-hold: no edge, as expected from random prices.

## Test

```
pip install -e ".[dev]"
python -m pytest
```

38 tests cover the agents, debate, retrieval, ChromaDB store, evaluation, dashboard, and both LLM clients
running their real SDKs against a local stub server.

**Not covered:** live LLM APIs, `SentenceTransformerEmbedder` and `fetch_prices_yfinance`.

## Limitations

* Fundamentals and reports are single snapshots, so backtests on real companies leak future
  information unless you supply dated files. The output warns about this.
* The sentiment pre-score is a small word list, and the default embedder matches words, not
  meaning.
* The backtest ignores transaction costs, position sizing and statistical significance.
