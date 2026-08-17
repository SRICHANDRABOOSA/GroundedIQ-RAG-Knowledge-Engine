from pathlib import Path

from config import get_settings
from generation.generator import generate_answer
from ingestion.chunker import chunk_file
from ingestion.embedder import embed_texts
from retrieval.hybrid_search import hybrid_search
from retrieval.reranker import rerank
from retrieval.vector_store import SqliteVectorStore, reset_store


def _index(tmp_path: Path) -> SqliteVectorStore:
    get_settings.cache_clear()
    reset_store()
    store = SqliteVectorStore(tmp_path / "rag.db")
    docs_dir = Path(__file__).resolve().parents[1] / "docs"
    for path in docs_dir.glob("*.md"):
        chunks = chunk_file(path)
        store.upsert(chunks, embed_texts([c.text for c in chunks]))
    return store


def test_hybrid_search_finds_refund_policy(tmp_path: Path):
    store = _index(tmp_path)
    hits = hybrid_search("refund window unused prepaid freight credit", store=store)
    sources = {hit.source for hit in hits[:3]}
    assert "refund-policy.md" in sources


def test_extractive_answer_cites_source(tmp_path: Path):
    store = _index(tmp_path)
    hits = rerank("What monthly uptime does the production API target?", hybrid_search("production API uptime target", store=store), 3)
    result = generate_answer("What monthly uptime does the production API target?", hits)
    assert "99.9%" in result.answer
    assert "sla.md" in result.answer
