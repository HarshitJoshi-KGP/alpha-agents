from __future__ import annotations

from . import indicators as ind
from .agents import PortfolioManager, build_analysts
from .data import MarketContext, load_ticker_dir
from .debate import run_debate
from .rag import Doc, HashingEmbedder, InMemoryStore, Retriever, semantic_chunks
from .schema import Recommendation


class AlphaAgentsPipeline:
    def __init__(
        self,
        llm,
        embedder=None,
        store_factory=InMemoryStore,
        max_rounds: int = 3,
        retrieval_k: int = 4,
        mmr_lambda: float = 0.5,
    ):
        self.llm = llm
        self.embedder = embedder or HashingEmbedder()
        self.store_factory = store_factory
        self.max_rounds, self.retrieval_k, self.mmr_lambda = max_rounds, retrieval_k, mmr_lambda

    # ---------------------------------------------------------------- ingest
    def ingest(self, ctx: MarketContext):
        """Chunk + embed reports, news and the technical snapshot into a fresh vector store."""
        items = []  # (id, text, type, meta)
        for i, rep in enumerate(ctx.reports):
            for j, ch in enumerate(semantic_chunks(rep, self.embedder)):
                items.append((f"report{i}-{j}", ch, "report", {"type": "report", "source": f"report{i}"}))
        for i, n in enumerate(ctx.news):
            body = f"{n.get('headline', '')}. {n.get('body', '')}".strip()
            for j, ch in enumerate(semantic_chunks(body, self.embedder)):
                items.append((f"news{i}-{j}", ch, "news", {"type": "news", "date": str(n["date"].date())}))
        if len(ctx.prices) >= 30:
            snap = ind.technical_snapshot(ctx.prices["close"])
            items.append(("tech-0", ind.snapshot_text(ctx.ticker, snap, ctx.as_of), "technical", {"type": "technical"}))
        store = self.store_factory()
        if items:
            embs = self.embedder.embed([t for _, t, _, _ in items])
            store.add([Doc(i, t, embs[k], m) for k, (i, t, _, m) in enumerate(items)])
        return store, len(items)

    # ------------------------------------------------------------------- run
    def run_context(self, ctx: MarketContext) -> Recommendation:
        store, n_chunks = self.ingest(ctx)
        retriever = Retriever(store, self.embedder, fetch_k=max(20, 4 * self.retrieval_k), lambda_mult=self.mmr_lambda)
        agents = build_analysts(self.llm, retriever, self.retrieval_k)
        debate = run_debate(agents, ctx, max_rounds=self.max_rounds)

        pm = PortfolioManager(self.llm)
        rating, score, conf, agree = pm.decide(debate.final)
        explanation = pm.explain(ctx.ticker, rating, score, agree, debate.final)
        if ctx.notes:
            explanation += "\n\nNotes: " + "; ".join(ctx.notes)
        return Recommendation(
            ticker=ctx.ticker,
            as_of=str(ctx.as_of.date()),
            rating=rating,
            score=score,
            confidence=conf,
            agreement=agree,
            converged=debate.converged,
            rounds_used=len(debate.rounds),
            explanation=explanation,
            stances=debate.final,
            transcript=debate.rounds,
        )

    def run(self, data_dir, ticker: str | None = None, as_of=None) -> Recommendation:
        return self.run_context(load_ticker_dir(data_dir, ticker=ticker, as_of=as_of))
