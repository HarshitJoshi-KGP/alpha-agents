from __future__ import annotations

import hashlib
import re

import numpy as np

_STOP = set(
    "a an the and or of to in on for with by at from as is are was were be been it its this that these those "
    "we our their they he she you i not no but if than then so such into over under".split()
)


class HashingEmbedder:
    """Offline, dependency-free embedder: signed hashed bag of unigrams + bigrams, L2-normalised.

    Purely lexical (no semantics), so retrieval quality is far below a neural model.
    Use SentenceTransformerEmbedder for real runs.
    """

    def __init__(self, dim: int = 512):
        self.dim = dim

    def _tokens(self, text: str):
        toks = [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOP]
        return toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for tok in self._tokens(text):
                h = int.from_bytes(hashlib.md5(tok.encode()).digest()[:8], "little")
                out[i, h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.maximum(norms, 1e-12)


class SentenceTransformerEmbedder:  # pragma: no cover
    """Neural embedder (needs `pip install sentence-transformers`; not covered by the tests)."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:
            raise ImportError("pip install sentence-transformers") from e
        self.model = SentenceTransformer(model_name)

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self.model.encode(texts, normalize_embeddings=True), dtype=np.float32)
