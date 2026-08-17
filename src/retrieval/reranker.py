from __future__ import annotations

from ingestion.embedder import tokenize
from schemas import Citation


def lexical_rerank(query: str, citations: list[Citation], top_k: int) -> list[Citation]:
    q = set(tokenize(query))
    scored: list[Citation] = []
    for citation in citations:
        tokens = tokenize(citation.text)
        overlap = len(q.intersection(tokens)) / max(1, len(q))
        phrase_bonus = 0.25 if query.lower() in citation.text.lower() else 0.0
        heading_bonus = 0.1 if citation.page_span and any(t in citation.page_span.lower() for t in q) else 0.0
        citation.score = 0.6 * citation.score + 0.4 * overlap + phrase_bonus + heading_bonus
        scored.append(citation)
    scored.sort(key=lambda item: item.score, reverse=True)
    return scored[:top_k]


def rerank(query: str, citations: list[Citation], top_k: int) -> list[Citation]:
    try:
        from flashrank import Ranker, RerankRequest

        ranker = Ranker(model_name="ms-marco-MiniLM-L-12-v2")
        payload = RerankRequest(
            query=query,
            passages=[{"id": c.chunk_id, "text": c.text} for c in citations],
        )
        ranked = ranker.rerank(payload)
        by_id = {c.chunk_id: c for c in citations}
        out: list[Citation] = []
        for item in ranked[:top_k]:
            citation = by_id[item["id"]]
            citation.score = float(item["score"])
            out.append(citation)
        return out
    except Exception:
        return lexical_rerank(query, citations, top_k)
