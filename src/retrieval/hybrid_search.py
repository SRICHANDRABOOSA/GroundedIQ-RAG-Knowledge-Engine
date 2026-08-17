from __future__ import annotations

import math
from collections import Counter

from config import Settings, get_settings
from ingestion.embedder import embed_texts, tokenize
from retrieval.vector_store import VectorStore, get_store
from schemas import Chunk, Citation


def bm25_scores(query: str, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75) -> list[float]:
    docs = [tokenize(chunk.text) for chunk in chunks]
    if not docs:
        return []
    avgdl = sum(len(doc) for doc in docs) / len(docs)
    df: Counter[str] = Counter()
    for doc in docs:
        df.update(set(doc))
    n = len(docs)
    q_tokens = tokenize(query)
    scores = []
    for doc in docs:
        tf = Counter(doc)
        score = 0.0
        dl = len(doc) or 1
        for term in q_tokens:
            if term not in tf:
                continue
            idf = math.log(1 + (n - df[term] + 0.5) / (df[term] + 0.5))
            denom = tf[term] + k1 * (1 - b + b * dl / avgdl)
            score += idf * (tf[term] * (k1 + 1)) / denom
        scores.append(score)
    return scores


def _minmax(values: list[float]) -> list[float]:
    if not values:
        return []
    lo, hi = min(values), max(values)
    if hi - lo < 1e-9:
        return [0.0 for _ in values]
    return [(value - lo) / (hi - lo) for value in values]


def hybrid_search(
    query: str,
    settings: Settings | None = None,
    store: VectorStore | None = None,
) -> list[Citation]:
    settings = settings or get_settings()
    store = store or get_store(settings)
    chunks = store.all_chunks()
    if not chunks:
        return []

    query_vec = embed_texts([query], settings)[0]
    dense_hits = {chunk.chunk_id: score for chunk, score in store.search(query_vec, top_k=len(chunks))}
    sparse = bm25_scores(query, chunks)
    sparse_norm = _minmax(sparse)
    dense_norm = _minmax([dense_hits.get(chunk.chunk_id, 0.0) for chunk in chunks])

    fused: list[Citation] = []
    for chunk, d_score, s_score in zip(chunks, dense_norm, sparse_norm, strict=True):
        score = settings.dense_weight * d_score + settings.sparse_weight * s_score
        fused.append(
            Citation(
                source=chunk.source,
                chunk_id=chunk.chunk_id,
                page_span=chunk.heading,
                score=score,
                text=chunk.text,
            )
        )
    fused.sort(key=lambda item: item.score, reverse=True)
    return fused[: settings.top_k]
