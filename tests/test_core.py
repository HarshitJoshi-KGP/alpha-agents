import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from alphaagents import AlphaAgentsPipeline, MockLLM
from alphaagents import indicators as ind
from alphaagents.agents import (
    FundamentalAgent,
    PortfolioManager,
    RiskAgent,
    SentimentAgent,
    TechnicalAgent,
    ValuationAgent,
)
from alphaagents.data import MarketContext, load_ticker_dir
from alphaagents.debate import agreement, run_debate
from alphaagents.evaluate import score_recommendations
from alphaagents.llm import extract_json, make_client
from alphaagents.rag import HashingEmbedder, InMemoryStore, Retriever
from alphaagents.schema import RATINGS, Stance, score_to_rating

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample" / "ACME"


# ------------------------------------------------------------- indicators
def test_rsi_bounds_and_extremes():
    up = pd.Series(np.arange(1, 60, dtype=float))
    assert ind.rsi(up).dropna().iloc[-1] == 100.0
    r = ind.rsi(pd.Series(100 + np.random.default_rng(0).normal(size=200).cumsum())).dropna()
    assert ((r >= 0) & (r <= 100)).all()


def test_max_drawdown_and_vol():
    assert ind.max_drawdown(pd.Series([100, 120, 60, 90])) == pytest.approx(-0.5)
    flat = pd.Series([100.0] * 50)
    assert ind.annualised_vol(flat) == 0.0


def test_macd_hist_equals_line_minus_signal():
    c = pd.Series(np.linspace(10, 20, 100))
    line, sig, hist = ind.macd(c)
    np.testing.assert_allclose(hist, line - sig)


def test_snapshot_text_mentions_key_indicators():
    c = pd.Series(100 + np.random.default_rng(1).normal(size=260).cumsum().clip(-50))
    txt = ind.snapshot_text("XYZ", ind.technical_snapshot(c + 200), "2026-01-01")
    assert "RSI(14)" in txt and "MACD" in txt and "XYZ" in txt


# ------------------------------------------------------------------- llm
def test_extract_json_variants():
    assert extract_json('{"a": 1}') == {"a": 1}
    assert extract_json('Sure!\n```json\n{"a": 2}\n```\nthanks') == {"a": 2}
    assert extract_json('blah {"a": 3} trailing') == {"a": 3}
    assert extract_json("no json here") is None
    assert extract_json('{"a": ') is None
    assert extract_json("") is None


def test_make_client_rejects_unknown():
    assert isinstance(make_client("mock"), MockLLM)
    with pytest.raises(ValueError):
        make_client("nope")


def test_mock_llm_analysis_echoes_pre_score_and_revision_moves_to_peers():
    m = MockLLM(pull=0.5)
    a = json.loads(m.complete("s", "TASK: analysis\nPRE_SCORE: 0.600\nFACTS: x=1"))
    assert a["score"] == pytest.approx(0.6) and a["rating"] == "BUY"
    r = json.loads(m.complete("s", "TASK: revision\nPRE_SCORE: 0.6\nPREVIOUS_SCORE: 0.6\nPEER_MEAN: -0.4"))
    assert r["score"] == pytest.approx(0.1)


# ---------------------------------------------------------------- agents
def ctx_with(fund=None, news=None, prices=None):
    if prices is None:
        prices = pd.DataFrame({"date": pd.bdate_range(end="2026-11-20", periods=120), "close": np.linspace(100, 140, 120)})
    return MarketContext("T", prices, fund or {}, news or [], [], prices["date"].max())


def test_fundamental_and_valuation_direction():
    good = ctx_with({"revenue_growth": 0.3, "net_margin": 0.2, "debt_to_equity": 0.1, "roe": 0.3,
                     "pe": 12, "sector_pe": 25, "peg": 0.8, "fcf_yield": 0.09})
    bad = ctx_with({"revenue_growth": -0.2, "net_margin": -0.05, "debt_to_equity": 2.5, "roe": -0.1,
                    "pe": 50, "sector_pe": 25, "peg": 3.5, "fcf_yield": 0.0})
    for cls in (FundamentalAgent, ValuationAgent):
        a = cls(None, None)
        assert a.quant(good)[0] > 0.4 and a.quant(bad)[0] < -0.4
        assert -1 <= a.quant(good)[0] <= 1


def test_technical_uptrend_vs_downtrend_and_short_history():
    t = TechnicalAgent(None, None)
    up = ctx_with()
    down = ctx_with(prices=pd.DataFrame({"date": pd.bdate_range(end="2026-11-20", periods=120), "close": np.linspace(140, 80, 120)}))
    assert t.quant(down)[0] < t.quant(up)[0]
    short = ctx_with(prices=up.prices.head(10))
    assert t.quant(short)[0] == 0.0
    assert RiskAgent(None, None).quant(short)[0] == 0.0


def test_sentiment_recency_weighting_and_empty():
    s = SentimentAgent(None, None)
    asof = pd.Timestamp("2026-11-20")
    pos = {"date": asof, "headline": "record growth beats", "body": "strong upgrade"}
    neg_old = {"date": asof - pd.Timedelta(days=60), "headline": "lawsuit probe", "body": "weak decline warning"}
    c = ctx_with(news=[pos, neg_old])
    assert s.quant(c)[0] > 0.3  # recent positive outweighs stale negative
    assert s.quant(ctx_with())[0] == 0.0


def test_parse_valid_fallback_and_derived_rating():
    a = TechnicalAgent(None, None)
    ok = a.parse('{"score": 0.9, "rating": "SELL", "confidence": 0.8, "rationale": "x", "evidence": []}', 0.0, [], 1)
    assert ok.rating == "BUY" and not ok.fallback  # score wins over a contradictory label
    bad = a.parse("garbage", 0.5, [], 1)
    assert bad.fallback and bad.rating == "BUY" and bad.score == 0.5
    clipped = a.parse('{"score": 7, "confidence": 9}', 0.0, [], 1)
    assert clipped.score == 1.0 and clipped.confidence == 1.0
    for bad_number in ("NaN", "Infinity", "-Infinity"):  # json.loads accepts all three
        s = a.parse(f'{{"score": {bad_number}, "confidence": 0.9}}', 0.0, [], 1)
        assert s.fallback and s.rating == "HOLD" and s.score == 0.0
    nonnum = a.parse('{"score": "high"}', -0.6, [], 1)
    assert nonnum.fallback and nonnum.rating == "SELL"


def test_portfolio_manager_weighted_decision():
    pm = PortfolioManager(MockLLM())
    stances = [
        Stance("fundamental", "BUY", 0.8, 0.9, "a"),
        Stance("valuation", "BUY", 0.6, 0.8, "b"),
        Stance("technical", "HOLD", 0.1, 0.5, "c"),
        Stance("sentiment", "BUY", 0.5, 0.6, "d"),
        Stance("risk", "SELL", -0.4, 0.7, "e"),
    ]
    rating, score, conf, agree = pm.decide(stances)
    assert rating == "BUY" and 0 < score < 1 and agree == pytest.approx(3 / 5) and 0 < conf < 1
    text = pm.explain("T", rating, score, agree, stances)
    assert "Dissent" in text and "risk" in text


# ---------------------------------------------------------------- debate
class FixedAgent:
    """Agent whose revisions move toward the peer mean, to test the loop itself."""

    def __init__(self, name, score):
        self.name, self.score0 = name, score

    def analyze(self, ctx, peers=None, previous=None, round_no=1):
        score = self.score0 if peers is None else 0.5 * previous.score + 0.5 * np.mean([p.score for p in peers])
        return Stance(self.name, score_to_rating(score), float(score), 0.7, "", [], round_no)


def test_agreement_function():
    s = [Stance("a", "BUY", 0.5, 1, ""), Stance("b", "BUY", 0.5, 1, ""), Stance("c", "SELL", -0.5, 1, "")]
    assert agreement(s) == pytest.approx(2 / 3)


def test_debate_converges_and_runs_at_least_two_rounds():
    agents = [FixedAgent(f"a{i}", s) for i, s in enumerate([0.9, 0.7, 0.1, -0.5, 0.3])]
    res = run_debate(agents, ctx=None, max_rounds=10, min_agreement=0.8, eps=0.05)
    assert res.converged and len(res.rounds) >= 2
    spread0 = np.ptp([s.score for s in res.rounds[0]])
    assert np.ptp([s.score for s in res.final]) < spread0  # opinions moved closer


def test_debate_respects_max_rounds():
    agents = [FixedAgent("x", 0.9), FixedAgent("y", -0.9)]
    res = run_debate(agents, ctx=None, max_rounds=2, min_agreement=1.0, eps=1e-9)
    assert len(res.rounds) == 2 and not res.converged


# -------------------------------------------------------------- pipeline
def test_pipeline_end_to_end_offline():
    rec = AlphaAgentsPipeline(MockLLM()).run(SAMPLE)
    assert rec.ticker == "ACME" and rec.rating in RATINGS
    assert {s.agent for s in rec.stances} == {"fundamental", "valuation", "technical", "sentiment", "risk"}
    assert 0 <= rec.agreement <= 1 and rec.rounds_used >= 2
    assert all(not s.fallback for s in rec.stances)
    md = rec.to_markdown()
    assert "Debate transcript" in md and "Round 2" in md
    assert any(s.evidence for s in rec.stances)  # RAG context was retrieved and cited


def test_pipeline_is_deterministic():
    a = AlphaAgentsPipeline(MockLLM()).run(SAMPLE)
    b = AlphaAgentsPipeline(MockLLM()).run(SAMPLE)
    assert (a.rating, round(a.score, 6)) == (b.rating, round(b.score, 6))


def test_as_of_removes_future_news_and_prices():
    full = load_ticker_dir(SAMPLE)
    early = load_ticker_dir(SAMPLE, as_of="2026-11-10")
    assert len(early.prices) < len(full.prices) and early.prices["date"].max() <= pd.Timestamp("2026-11-10")
    assert all(n["date"] <= pd.Timestamp("2026-11-10") for n in early.news)
    assert len(early.news) < len(full.news)


def test_bad_llm_output_falls_back_without_crashing():
    class Garbage:
        def complete(self, system, prompt, max_tokens=700):
            return "I cannot comply."

    rec = AlphaAgentsPipeline(Garbage()).run(SAMPLE)
    assert rec.rating in RATINGS and all(s.fallback for s in rec.stances)


# -------------------------------------------------------------- evaluate
def test_score_recommendations_known_answer():
    dates = pd.bdate_range("2026-01-01", periods=30)
    close = np.concatenate([np.linspace(100, 110, 15), np.linspace(110, 95, 15)])
    prices = pd.DataFrame({"date": dates, "close": close})
    recs = pd.DataFrame({"date": [dates[2], dates[5], dates[18], dates[20]], "rating": ["BUY", "SELL", "SELL", "HOLD"]})
    m = score_recommendations(recs, prices, horizon=3)
    assert m["n_calls"] == 4 and m["n_directional_calls"] == 3
    assert m["directional_accuracy"] == pytest.approx(2 / 3)  # BUY right, SELL (rising) wrong, SELL (falling) right
    # same three dates: rising, rising, falling. Over all four dates: two rose, two fell.
    assert m["always_buy_accuracy_same_dates"] == pytest.approx(2 / 3)
    assert m["always_buy_accuracy_all_dates"] == pytest.approx(1 / 2)


def test_score_recommendations_skips_unusable_rows():
    prices = pd.DataFrame({"date": pd.bdate_range("2026-01-01", periods=10), "close": np.arange(10.0) + 100})
    recs = pd.DataFrame({"date": [pd.Timestamp("2026-01-08"), pd.Timestamp("1999-01-01")], "rating": ["BUY", "BUY"]})
    assert score_recommendations(recs, prices, horizon=5)["n_calls"] == 0


def test_non_ascii_inputs_load_on_any_platform(tmp_path):
    # Windows defaults to cp1252, which garbles or rejects UTF-8 reports
    (tmp_path / "prices.csv").write_text("date,close\n2026-01-01,100\n", encoding="utf-8")
    (tmp_path / "report.txt").write_text("Revenue rose to \u20b9500 crore \u2014 a record.", encoding="utf-8")
    ctx = load_ticker_dir(tmp_path)
    assert "\u20b9500 crore \u2014" in ctx.reports[0]


def test_single_round_skips_the_debate():
    res = run_debate([FixedAgent("x", 0.9)], ctx=None, max_rounds=1)
    assert len(res.rounds) == 1 and not res.converged
