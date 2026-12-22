"""The six agents.

Five analysts take part in the debate:
    fundamental, valuation, technical, sentiment, risk
The sixth, PortfolioManager, aggregates their final stances into BUY / HOLD / SELL.

Each analyst (1) computes a transparent quantitative pre-score from structured data,
(2) retrieves supporting context with RAG, (3) asks the LLM to produce a JSON stance
grounded in both. If the LLM reply cannot be parsed the quantitative pre-score is used,
so one bad completion never breaks a run.
"""

from __future__ import annotations

import math
import re

import numpy as np

from . import indicators as ind
from .llm import extract_json
from .schema import Stance, score_to_rating

POS_WORDS = set(
    "beat beats surge surges growth record upgrade upgraded strong raises raised profit outperform expansion "
    "wins win gain gains positive bullish rally boost exceeds exceeded accelerates".split()
)
NEG_WORDS = set(
    "miss misses plunge plunges decline declines downgrade downgraded weak cuts cut loss losses lawsuit probe "
    "investigation recall bearish slump warning warns layoffs delay delays fraud shortfall negative".split()
)

RESPONSE_FORMAT = (
    'Respond with ONLY a JSON object: {"score": <float -1..1>, "confidence": <float 0..1>, '
    '"rationale": "<2-3 sentences citing the facts / context>", "evidence": [<context numbers you used>]}'
)


def _clip(x: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return float(max(lo, min(hi, x)))


def _mean(xs) -> float:
    xs = [x for x in xs if x is not None and x == x]
    return float(np.mean(xs)) if xs else 0.0


class BaseAgent:
    name = "base"
    role = ""
    doc_types: tuple = ()
    query = ""

    def __init__(self, llm, retriever, k: int = 4):
        self.llm, self.retriever, self.k = llm, retriever, k

    # -- override ---------------------------------------------------------
    def quant(self, ctx) -> tuple[float, dict]:
        raise NotImplementedError

    # -- shared -----------------------------------------------------------
    @property
    def system(self) -> str:
        return (
            f"You are the {self.name} analyst in an equity-research team. {self.role} "
            "Ground every claim in the FACTS and CONTEXT provided; do not invent numbers. "
            "Score runs from -1 (strong SELL) to +1 (strong BUY)."
        )

    def analyze(self, ctx, peers=None, previous=None, round_no: int = 1) -> Stance:
        pre, facts = self.quant(ctx)
        docs = self.retriever.retrieve(f"{self.query} {ctx.ticker}", self.doc_types, k=self.k)
        prompt = self.build_prompt(ctx, pre, facts, docs, peers, previous)
        reply = self.llm.complete(self.system, prompt)
        return self.parse(reply, pre, docs, round_no)

    def build_prompt(self, ctx, pre, facts, docs, peers, previous) -> str:
        revision = peers is not None and previous is not None
        lines = [
            f"TASK: {'revision' if revision else 'analysis'}",
            f"TICKER: {ctx.ticker}",
            f"AS_OF: {ctx.as_of.date()}",
            f"PRE_SCORE: {pre:.3f}",
            "FACTS: " + "; ".join(f"{k}={_fmt(v)}" for k, v in facts.items()),
            "CONTEXT:",
        ]
        lines += [f"[{i}] ({d.doc_type}) {d.text}" for i, d in enumerate(docs, 1)] or ["(no context retrieved)"]
        if revision:
            wsum = sum(max(p.confidence, 1e-6) for p in peers)
            peer_mean = sum(p.score * max(p.confidence, 1e-6) for p in peers) / wsum
            lines += [f"PREVIOUS_SCORE: {previous.score:.3f}", "PEERS:"]
            lines += [
                f"- {p.agent}: {p.rating} (score {p.score:+.2f}, confidence {p.confidence:.2f}): {p.rationale}"
                for p in peers
            ]
            lines += [
                f"PEER_MEAN: {peer_mean:.3f}",
                "Re-assess your view in light of the peers. Move only if their arguments are better "
                "supported by the facts; otherwise defend your position.",
            ]
        lines.append(RESPONSE_FORMAT)
        return "\n".join(lines)

    def parse(self, reply: str, pre: float, docs, round_no: int) -> Stance:
        obj = extract_json(reply)
        if not obj or "score" not in obj:
            return Stance(
                self.name, score_to_rating(pre), _clip(pre), 0.4,
                "LLM reply unusable; fell back to the quantitative signal.", [], round_no, True,
            )
        try:
            score, conf = float(obj["score"]), float(obj.get("confidence", 0.5))
            # json.loads accepts NaN/Infinity, and min/max would turn NaN into a +1.0 BUY
            if not (math.isfinite(score) and math.isfinite(conf)):
                raise ValueError("non-finite score or confidence")
            score, conf = _clip(score), _clip(conf, 0.0, 1.0)
        except (TypeError, ValueError):
            return Stance(self.name, score_to_rating(pre), _clip(pre), 0.4, "LLM reply malformed; fell back.", [], round_no, True)
        evidence = []
        for e in obj.get("evidence", []) or []:
            if isinstance(e, int) or (isinstance(e, str) and e.strip().isdigit()):
                i = int(e)
                if 1 <= i <= len(docs):
                    evidence.append(f"({docs[i - 1].doc_type}) {docs[i - 1].text[:110]}...")
            elif isinstance(e, str):
                evidence.append(e)
        # the score is the source of truth: the rating is always derived from it
        return Stance(self.name, score_to_rating(score), score, conf, str(obj.get("rationale", "")).strip(), evidence, round_no)


def _fmt(v) -> str:
    return f"{v:.3f}" if isinstance(v, float) else str(v)


class FundamentalAgent(BaseAgent):
    name = "fundamental"
    role = "You judge business quality: growth, margins, leverage, returns on capital."
    doc_types = ("report",)
    query = "revenue growth margins debt cash flow return on equity business performance"

    def quant(self, ctx):
        f = ctx.fundamentals
        parts, facts = [], {}
        if "revenue_growth" in f:
            parts.append(_clip(f["revenue_growth"] / 0.20)); facts["revenue_growth"] = f["revenue_growth"]
        if "net_margin" in f:
            parts.append(_clip((f["net_margin"] - 0.08) / 0.12)); facts["net_margin"] = f["net_margin"]
        if "debt_to_equity" in f:
            parts.append(_clip(1.0 - f["debt_to_equity"])); facts["debt_to_equity"] = f["debt_to_equity"]
        if "roe" in f:
            parts.append(_clip((f["roe"] - 0.10) / 0.15)); facts["roe"] = f["roe"]
        return _mean(parts), facts or {"note": "no fundamentals provided"}


class ValuationAgent(BaseAgent):
    name = "valuation"
    role = "You judge whether the price is attractive relative to earnings, growth, cash flow and peers."
    doc_types = ("report",)
    query = "valuation price earnings multiple free cash flow guidance outlook"

    def quant(self, ctx):
        f = ctx.fundamentals
        parts, facts = [], {}
        if "pe" in f and "sector_pe" in f:
            parts.append(_clip((f["sector_pe"] - f["pe"]) / f["sector_pe"] / 0.30))
            facts.update(pe=f["pe"], sector_pe=f["sector_pe"])
        if "peg" in f:
            parts.append(_clip((1.5 - f["peg"]) / 1.0)); facts["peg"] = f["peg"]
        if "fcf_yield" in f:
            parts.append(_clip((f["fcf_yield"] - 0.04) / 0.04)); facts["fcf_yield"] = f["fcf_yield"]
        return _mean(parts), facts or {"note": "no valuation inputs provided"}


class TechnicalAgent(BaseAgent):
    name = "technical"
    role = "You read price trend, momentum (RSI, MACD) and overbought/oversold conditions."
    doc_types = ("technical",)
    query = "price trend moving average RSI MACD momentum volatility"

    def quant(self, ctx):
        close = ctx.prices["close"]
        if len(close) < 30:
            return 0.0, {"note": "insufficient price history (<30 bars)"}
        s = ind.technical_snapshot(close)
        base = s["sma50"] if s["sma50"] == s["sma50"] else s["sma20"]
        trend = _clip((s["close"] / base - 1) / 0.05)
        r = s["rsi14"]
        if r > 70:
            mom = -_clip((r - 70) / 15, 0, 1)
        elif r < 30:
            mom = _clip((30 - r) / 15, 0, 1)
        else:
            mom = (r - 50) / 40
        macd_part = _clip(s["macd_hist"] / (0.01 * s["close"]))
        facts = {k: round(s[k], 3) for k in ("close", "sma50", "rsi14", "macd_hist") if s[k] == s[k]}
        return _mean([trend, mom, macd_part]), facts


class SentimentAgent(BaseAgent):
    name = "sentiment"
    role = "You read recent news flow and judge its tone and likely market impact."
    doc_types = ("news",)
    query = "news headlines analyst upgrade downgrade earnings reaction announcement"

    def quant(self, ctx):
        num = den = 0.0
        for n in ctx.news:
            toks = re.findall(r"[a-z]+", f"{n.get('headline', '')} {n.get('body', '')}".lower())
            pos, neg = sum(t in POS_WORDS for t in toks), sum(t in NEG_WORDS for t in toks)
            s = (pos - neg) / (pos + neg + 1)
            w = math.exp(-max((ctx.as_of - n["date"]).days, 0) / 14.0)  # recency weighting
            num += w * s
            den += w
        if den == 0:
            return 0.0, {"note": "no news available"}
        avg = num / den
        return float(math.tanh(1.5 * avg)), {"n_articles": len(ctx.news), "weighted_tone": round(avg, 3)}


class RiskAgent(BaseAgent):
    name = "risk"
    role = (
        "You are the devil's advocate: stress volatility, drawdowns, balance-sheet and event risk, "
        "and say when a bullish case ignores them."
    )
    doc_types = ("report", "news")
    query = "risk litigation debt covenant volatility guidance cut regulatory supply chain"

    def quant(self, ctx):
        close = ctx.prices["close"]
        if len(close) < 30:
            return 0.0, {"note": "insufficient price history (<30 bars)"}
        vol, mdd = ind.annualised_vol(close), ind.max_drawdown(close.tail(252))
        score = 0.6 * _clip((0.35 - vol) / 0.25) + 0.4 * _clip((mdd + 0.25) / 0.25)
        return float(score), {"vol_ann": round(vol, 3), "max_drawdown_1y": round(mdd, 3)}


ANALYSTS = (FundamentalAgent, ValuationAgent, TechnicalAgent, SentimentAgent, RiskAgent)

DEFAULT_WEIGHTS = {"fundamental": 1.0, "valuation": 1.0, "technical": 0.8, "sentiment": 0.6, "risk": 0.8}


def build_analysts(llm, retriever, k: int = 4):
    return [cls(llm, retriever, k) for cls in ANALYSTS]


class PortfolioManager:
    """Agent #6: confidence- and weight-adjusted aggregation plus a readable explanation."""

    name = "portfolio_manager"

    def __init__(self, llm, weights: dict | None = None):
        self.llm, self.weights = llm, weights or DEFAULT_WEIGHTS

    def decide(self, stances: list[Stance]):
        w = np.array([self.weights.get(s.agent, 1.0) * max(s.confidence, 1e-6) for s in stances])
        score = float(np.sum(w * np.array([s.score for s in stances])) / np.sum(w))
        rating = score_to_rating(score)
        agreement = sum(s.rating == rating for s in stances) / len(stances)
        confidence = float(np.mean([s.confidence for s in stances]) * agreement)
        return rating, score, confidence, agreement

    def explain(self, ticker: str, rating: str, score: float, agreement: float, stances: list[Stance]) -> str:
        lines = [f"**Recommendation: {rating}** (score {score:+.2f}, {agreement:.0%} of agents agree).", ""]
        for s in sorted(stances, key=lambda s: -abs(s.score)):
            lines.append(f"- {s.agent}: {s.rating} ({s.score:+.2f}). {s.rationale}")
            for e in s.evidence[:2]:
                lines.append(f"    - evidence {e}")
        dissent = [s.agent for s in stances if s.rating != rating]
        if dissent:
            lines += ["", f"Dissent: {', '.join(dissent)} disagreed with the final call."]
        deterministic = "\n".join(lines)

        prompt = (
            "TASK: summary\n"
            f"TICKER: {ticker}\n"
            f"FINAL: {rating} (score {score:+.2f}, agreement {agreement:.0%})\n"
            "STANCES:\n"
            + "\n".join(f"- {s.agent}: {s.rating} ({s.score:+.2f}) {s.rationale}" for s in stances)
            + "\nWrite a 3-sentence plain-English summary of why the team reached this call and the main "
            "risk to it. Use only the information above."
        )
        summary = self.llm.complete(
            "You are the portfolio manager writing a brief, factual note for a client.", prompt, max_tokens=300
        ).strip()
        return f"{summary}\n\n{deterministic}"
