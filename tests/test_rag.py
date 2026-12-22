import numpy as np
import pytest

from alphaagents.rag import (
    ChromaStore,
    Doc,
    HashingEmbedder,
    InMemoryStore,
    Retriever,
    mmr,
    semantic_chunks,
)
from alphaagents.rag.chunking import split_sentences

emb = HashingEmbedder()

TEXT = (
    "Revenue grew twelve percent as software subscriptions accelerated. Recurring software revenue is now the "
    "largest growth driver for the company. Subscription renewals remained strong across all regions.\n\n"
    "The patent lawsuit filed by a competitor is pending in court. Management cannot estimate the legal outcome "
    "of the patent dispute. A hearing is scheduled for next year and legal costs may rise.\n\n"
    "Semiconductor suppliers extended lead times during the quarter. Component shortages delayed some hardware "
    "shipments to customers. Procurement is qualifying alternative chip suppliers."
)


def test_embedder_unit_norm_and_lexical_similarity():
    v = emb.embed(["revenue growth software", "software revenue growth", "patent lawsuit court"])
    assert np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-5)
    assert v[0] @ v[1] > v[0] @ v[2]


def test_embedder_is_deterministic_across_instances():
    a = HashingEmbedder().embed(["same text"])
    b = HashingEmbedder().embed(["same text"])
    np.testing.assert_array_equal(a, b)


def test_semantic_chunks_split_topics_and_lose_nothing():
    chunks = semantic_chunks(TEXT, emb, min_chars=100, max_chars=400)
    assert len(chunks) >= 2
    assert all(len(c) <= 400 for c in chunks)
    original = " ".join(split_sentences(TEXT))
    assert " ".join(chunks) == original  # same sentences, same order


def test_semantic_chunks_respects_max_chars():
    long = " ".join(f"Sentence number {i} talks about topic {i % 3}." for i in range(60))
    assert all(len(c) <= 300 for c in semantic_chunks(long, emb, max_chars=300, min_chars=50))


def test_tiny_trailing_chunk_is_merged_into_previous():
    # two chunks where the last one is a short orphan: must merge, not crash or leave a stub
    text = (
        "Revenue grew strongly because software subscriptions accelerated across every region this year. "
        "Recurring revenue is now the biggest driver of growth for the whole company overall. "
        "Shares rallied."
    )
    chunks = semantic_chunks(text, emb, breakpoint_percentile=90, min_chars=100, max_chars=900)
    assert all(len(c) >= 30 for c in chunks)
    assert " ".join(chunks) == " ".join(split_sentences(text))


def test_single_sentence_and_empty():
    assert semantic_chunks("Just one sentence.", emb) == ["Just one sentence."]
    assert semantic_chunks("", emb) == []


def test_mmr_prefers_diverse_over_duplicate():
    q = np.array([1.0, 0.0])
    a = np.array([1.0, 0.0])
    a_dup = np.array([0.999, 0.045]); a_dup /= np.linalg.norm(a_dup)
    b = np.array([0.6, 0.8])
    embs = np.stack([a, a_dup, b])
    assert mmr(q, embs, 2, lambda_mult=1.0) == [0, 1]  # pure relevance picks the duplicate
    assert mmr(q, embs, 2, lambda_mult=0.3) == [0, 2]  # diversity picks the other topic


def test_mmr_edge_cases():
    assert mmr(np.array([1.0, 0.0]), np.zeros((0, 2)), 3) == []
    assert len(mmr(np.array([1.0, 0.0]), np.eye(2), 5)) == 2


def _store():
    texts = {
        "r1": ("report", "revenue growth was strong"),
        "r2": ("report", "net debt fell after loan repayment"),
        "n1": ("news", "shares rallied on a record contract"),
    }
    embs = emb.embed([t for _, t in texts.values()])
    s = InMemoryStore()
    s.add([Doc(k, t, embs[i], {"type": ty}) for i, (k, (ty, t)) in enumerate(texts.items())])
    return s


def test_store_filters_by_type():
    s = _store()
    q = emb.embed(["revenue growth"])[0]
    assert {d.meta["type"] for d, _ in s.search(q, 5, ["news"])} == {"news"}
    assert len(s.search(q, 5, None)) == 3
    assert s.search(q, 5, ["technical"]) == []


def test_retriever_end_to_end():
    r = Retriever(_store(), emb, fetch_k=10, lambda_mult=0.5)
    hits = r.retrieve("revenue growth", ["report"], k=1)
    assert len(hits) == 1 and "revenue" in hits[0].text
    assert r.retrieve("anything", ["technical"], k=3) == []


def test_chroma_store_roundtrip():
    pytest.importorskip("chromadb")
    s = ChromaStore()
    q = emb.embed(["revenue growth"])[0]
    docs = _store().docs
    s.add(docs)
    hits = s.search(q, 3, ["report"])
    assert hits and all(d.meta["type"] == "report" for d, _ in hits)
