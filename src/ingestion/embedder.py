from __future__ import annotations

import hashlib
import logging
import math
import re

import httpx

from config import Settings, get_settings

logger = logging.getLogger(__name__)
TOKEN_RE = re.compile(r"[a-z0-9]+")
FALLBACK_DIM = 256


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def hashed_ngram_embed(text: str, dim: int = FALLBACK_DIM) -> list[float]:
    """Stable hashed n-gram embedding so retrieval works without a model."""
    vec = [0.0] * dim
    tokens = tokenize(text)
    if not tokens:
        return vec
    for n in (1, 2, 3):
        for i in range(len(tokens) - n + 1):
            gram = " ".join(tokens[i : i + n])
            digest = hashlib.md5(gram.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "little") % dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vec[idx] += sign
    return _l2_normalize(vec)


def _l2_normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=False))


def embed_texts(texts: list[str], settings: Settings | None = None) -> list[list[float]]:
    settings = settings or get_settings()
    try:
        return _ollama_embed(texts, settings)
    except Exception:
        logger.info("Ollama embeddings unavailable; using hashed n-gram fallback")
        return [hashed_ngram_embed(text) for text in texts]


def _ollama_embed(texts: list[str], settings: Settings) -> list[list[float]]:
    url = settings.ollama_base_url.rstrip("/") + "/embeddings"
    payload = {"model": settings.embedding_model, "input": texts}
    with httpx.Client(timeout=30.0) as client:
        response = client.post(
            url,
            json=payload,
            headers={"Authorization": f"Bearer {settings.llm_api_key}"},
        )
        response.raise_for_status()
        data = response.json()
    vectors = [item["embedding"] for item in data["data"]]
    if len(vectors) != len(texts):
        raise RuntimeError("embedding count mismatch")
    return [_l2_normalize(vec) for vec in vectors]
