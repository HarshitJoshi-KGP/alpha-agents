from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def mmr(query_emb: np.ndarray, cand_embs: np.ndarray, k: int, lambda_mult: float = 0.5) -> list[int]:
    """Maximal Marginal Relevance: balance relevance to the query against redundancy.

    score(c) = lambda * sim(c, query) - (1 - lambda) * max_{s in selected} sim(c, s)
    Returns indices into `cand_embs` in selection order.
    """
    n = len(cand_embs)
    if n == 0:
        return []
    sim_q = cand_embs @ query_emb
    selected: list[int] = []
    remaining = list(range(n))
    while remaining and len(selected) < k:
        if not selected:
            best = max(remaining, key=lambda i: sim_q[i])
        else:
            sel = cand_embs[selected]
            best = max(
                remaining,
                key=lambda i: lambda_mult * sim_q[i] - (1 - lambda_mult) * float(np.max(sel @ cand_embs[i])),
            )
        selected.append(best)
        remaining.remove(best)
    return selected


@dataclass
class Retrieved:
    text: str
    doc_type: str
    score: float
    meta: dict


class Retriever:
    """Fetch `fetch_k` nearest chunks of the requested types, then re-rank to `k` with MMR."""

    def __init__(self, store, embedder, fetch_k: int = 20, lambda_mult: float = 0.5):
        self.store, self.embedder = store, embedder
        self.fetch_k, self.lambda_mult = fetch_k, lambda_mult

    def retrieve(self, query: str, doc_types=None, k: int = 4) -> list[Retrieved]:
        q = self.embedder.embed([query])[0]
        hits = self.store.search(q, self.fetch_k, doc_types)
        if not hits:
            return []
        embs = np.stack([d.embedding for d, _ in hits])
        picked = mmr(q, embs, k, self.lambda_mult)
        return [Retrieved(hits[i][0].text, hits[i][0].meta.get("type", ""), hits[i][1], hits[i][0].meta) for i in picked]
