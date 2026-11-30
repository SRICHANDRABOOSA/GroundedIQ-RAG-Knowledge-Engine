from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse

from api.routes import router
from config import get_settings


def create_app() -> FastAPI:
    app = FastAPI(
        title="GroundedIQ — RAG Knowledge Engine",
        description="Grounded retrieval with hybrid search, reranking, citations, and evals.",
        version="0.1.0",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(router)

    @app.get("/", response_class=HTMLResponse)
    async def demo() -> str:
        html_path = Path(__file__).with_name("static").joinpath("index.html")
        return html_path.read_text(encoding="utf-8")

    return app


app = create_app()


def ingest_on_boot() -> None:
    settings = get_settings()
    if not settings.docs_dir.exists():
        return
    from ingestion.chunker import chunk_file
    from ingestion.embedder import embed_texts
    from retrieval.vector_store import get_store

    store = get_store(settings)
    if store.list_documents():
        return
    for path in sorted(settings.docs_dir.glob("*.md")):
        chunks = chunk_file(path, settings)
        store.upsert(chunks, embed_texts([c.text for c in chunks], settings))
