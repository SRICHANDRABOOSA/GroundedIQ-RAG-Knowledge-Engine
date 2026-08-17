from __future__ import annotations

import json
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse

from config import get_settings
from generation.generator import generate_answer, stream_answer
from ingestion.chunker import chunk_file, chunk_text
from ingestion.embedder import embed_texts
from retrieval.hybrid_search import hybrid_search
from retrieval.reranker import rerank
from retrieval.vector_store import get_store
from schemas import IngestResponse, QueryRequest, QueryResponse

router = APIRouter()


@router.get("/health")
async def health() -> dict:
    store = get_store()
    return {"status": "ok", "documents": store.list_documents()}


@router.post("/ingest", response_model=IngestResponse)
async def ingest(file: UploadFile = File(...)) -> IngestResponse:
    raw = await file.read()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise HTTPException(status_code=400, detail="Only UTF-8 text/markdown/PDF-extracted text is accepted in this MVP") from exc
    filename = file.filename or "upload.txt"
    chunks = chunk_text(text, source=filename)
    if not chunks:
        raise HTTPException(status_code=400, detail="No chunks produced")
    embeddings = embed_texts([chunk.text for chunk in chunks])
    get_store().upsert(chunks, embeddings)
    return IngestResponse(document_id=chunks[0].document_id, filename=filename, chunks=len(chunks))


@router.post("/ingest/corpus")
async def ingest_corpus() -> dict:
    settings = get_settings()
    store = get_store(settings)
    total = 0
    docs = []
    for path in sorted(Path(settings.docs_dir).glob("*.md")):
        chunks = chunk_file(path, settings)
        embeddings = embed_texts([chunk.text for chunk in chunks], settings)
        store.upsert(chunks, embeddings)
        total += len(chunks)
        docs.append(path.name)
    return {"ingested": docs, "chunks": total}


def _retrieve(question: str, top_k: int | None = None):
    settings = get_settings()
    hits = hybrid_search(question, settings)
    return rerank(question, hits, top_k or settings.rerank_top_k)


@router.post("/query", response_model=QueryResponse)
async def query(body: QueryRequest):
    citations = _retrieve(body.question, body.top_k)
    if body.stream:
        def events():
            for token in stream_answer(body.question, citations):
                yield f"data: {json.dumps({'token': token})}\n\n"
            yield f"data: {json.dumps({'citations': [c.model_dump() for c in citations]})}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(events(), media_type="text/event-stream")
    return generate_answer(body.question, citations)


@router.post("/query/sync", response_model=QueryResponse)
async def query_sync(body: QueryRequest) -> QueryResponse:
    citations = _retrieve(body.question, body.top_k)
    return generate_answer(body.question, citations)
