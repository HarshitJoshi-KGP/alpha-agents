from __future__ import annotations

import uuid
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Doc:
    id: str
    text: str
    embedding: np.ndarray
    meta: dict = field(default_factory=dict)  # must contain "type"


class InMemoryStore:
    """Cosine search over L2-normalised embeddings. Offline fallback to Chroma."""

    def __init__(self):
        self.docs: list[Doc] = []

    def add(self, docs: list[Doc]) -> None:
        self.docs.extend(docs)

    def search(self, query_emb: np.ndarray, k: int, doc_types=None):
        pool = [d for d in self.docs if doc_types is None or d.meta.get("type") in doc_types]
        if not pool:
            return []
        M = np.stack([d.embedding for d in pool])
        sims = M @ query_emb
        order = np.argsort(-sims)[:k]
        return [(pool[i], float(sims[i])) for i in order]


class ChromaStore:
    """ChromaDB-backed store (needs `pip install chromadb`).

    Embeddings are computed by us and passed in, so Chroma only stores and searches them.
    Each instance uses a fresh ephemeral collection unless `persist_dir` is given.
    """

    def __init__(self, collection: str | None = None, persist_dir: str | None = None):
        try:
            import chromadb
        except ImportError as e:
            raise ImportError("pip install chromadb to use ChromaStore") from e
        client = chromadb.PersistentClient(path=persist_dir) if persist_dir else chromadb.EphemeralClient()
        self.col = client.get_or_create_collection(
            collection or f"alphaagents_{uuid.uuid4().hex[:8]}", metadata={"hnsw:space": "cosine"}
        )

    def add(self, docs: list[Doc]) -> None:
        if not docs:
            return
        self.col.add(
            ids=[d.id for d in docs],
            documents=[d.text for d in docs],
            embeddings=[d.embedding.tolist() for d in docs],
            metadatas=[d.meta for d in docs],
        )

    def search(self, query_emb: np.ndarray, k: int, doc_types=None):
        n = self.col.count()
        if n == 0:
            return []
        where = {"type": {"$in": list(doc_types)}} if doc_types else None
        res = self.col.query(
            query_embeddings=[query_emb.tolist()],
            n_results=min(k, n),
            where=where,
            include=["documents", "embeddings", "metadatas", "distances"],
        )
        out = []
        for i, text in enumerate(res["documents"][0]):
            doc = Doc(
                id=res["ids"][0][i],
                text=text,
                embedding=np.asarray(res["embeddings"][0][i], dtype=np.float32),
                meta=res["metadatas"][0][i],
            )
            out.append((doc, 1.0 - float(res["distances"][0][i])))  # cosine distance -> similarity
        return out
