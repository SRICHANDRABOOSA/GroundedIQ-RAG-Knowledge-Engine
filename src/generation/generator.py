from __future__ import annotations

import re
from collections.abc import Iterator

import httpx

from config import Settings, get_settings
from generation.prompts import SYSTEM_PROMPT, build_user_prompt
from ingestion.embedder import tokenize
from schemas import Citation, QueryResponse


def extractive_answer(question: str, citations: list[Citation]) -> str:
    """Deterministic fallback: pick the most overlapping sentences and cite them."""
    if not citations:
        return "I do not know. No documents were retrieved for this question."
    q = {token for token in tokenize(question) if len(token) > 3}
    sentences: list[tuple[float, str, Citation]] = []
    for citation in citations:
        for raw in re.split(r"(?<=[.!?])\s+", citation.text):
            sentence = raw.strip()
            if len(sentence) < 20:
                continue
            overlap = len(q.intersection(tokenize(sentence))) / max(1, len(q))
            sentences.append((overlap, sentence, citation))
    sentences.sort(key=lambda item: item[0], reverse=True)
    if not sentences or sentences[0][0] < 0.2:
        return "I do not know. The retrieved context does not support an answer to this question."
    picked = sentences[:3]
    parts = [f"{sentence} [{citation.source}:{citation.chunk_id}]" for _, sentence, citation in picked]
    return " ".join(parts)


def generate_answer(
    question: str,
    citations: list[Citation],
    settings: Settings | None = None,
) -> QueryResponse:
    settings = settings or get_settings()
    try:
        answer = "".join(_stream_llm(question, citations, settings))
        if not answer.strip():
            raise RuntimeError("empty model answer")
        model = settings.generation_model
    except Exception:
        answer = extractive_answer(question, citations)
        model = "extractive-fallback"
    return QueryResponse(
        answer=answer.strip(),
        citations=citations,
        retrieved=citations,
        model=model,
        grounded=True,
    )


def stream_answer(
    question: str,
    citations: list[Citation],
    settings: Settings | None = None,
) -> Iterator[str]:
    settings = settings or get_settings()
    try:
        yield from _stream_llm(question, citations, settings)
    except Exception:
        yield extractive_answer(question, citations)


def _stream_llm(question: str, citations: list[Citation], settings: Settings) -> Iterator[str]:
    url = settings.ollama_base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": settings.generation_model,
        "stream": True,
        "temperature": 0.0,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(question, citations)},
        ],
    }
    with httpx.Client(timeout=60.0) as client:
        with client.stream(
            "POST",
            url,
            json=payload,
            headers={"Authorization": f"Bearer {settings.llm_api_key}"},
        ) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if not line or not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                import json

                chunk = json.loads(data)
                delta = chunk.get("choices", [{}])[0].get("delta", {}).get("content")
                if delta:
                    yield delta
