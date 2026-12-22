from __future__ import annotations

import re

import numpy as np


def split_sentences(text: str) -> list[str]:
    out = []
    for para in re.split(r"\n\s*\n", text.strip()):
        para = " ".join(para.split())
        if para:
            out.extend(s for s in re.split(r"(?<=[.!?])\s+", para) if s)
    return out


def semantic_chunks(
    text: str,
    embedder,
    breakpoint_percentile: float = 30.0,
    max_chars: int = 900,
    min_chars: int = 150,
) -> list[str]:
    """Split text where adjacent sentences are least similar.

    Embeds every sentence, computes the cosine similarity between neighbours and starts a
    new chunk at the weakest links (similarity at or below the given percentile), subject to
    min/max chunk sizes. Compared with fixed-size windows this keeps a topic together.
    """
    sents = split_sentences(text)
    if len(sents) <= 1:
        return sents
    E = embedder.embed(sents)
    sims = np.sum(E[:-1] * E[1:], axis=1)
    thr = np.percentile(sims, breakpoint_percentile)

    chunks, cur, cur_len = [], [sents[0]], len(sents[0])
    for i, s in enumerate(sents[1:]):
        weak_link = sims[i] <= thr and cur_len >= min_chars
        too_long = cur_len + 1 + len(s) > max_chars
        if weak_link or too_long:
            chunks.append(" ".join(cur))
            cur, cur_len = [s], len(s)
        else:
            cur.append(s)
            cur_len += 1 + len(s)
    chunks.append(" ".join(cur))
    # fold a tiny trailing orphan (e.g. a one-line sentence) back into its neighbour
    if len(chunks) > 1 and len(chunks[-1]) < min_chars // 2 and len(chunks[-2]) + 1 + len(chunks[-1]) <= max_chars:
        orphan = chunks.pop()
        chunks[-1] = chunks[-1] + " " + orphan
    return chunks
