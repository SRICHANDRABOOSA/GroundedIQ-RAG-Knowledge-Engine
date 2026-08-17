from __future__ import annotations

from pydantic import BaseModel, Field


class Citation(BaseModel):
    source: str
    chunk_id: str
    page_span: str | None = None
    score: float = 0.0
    text: str = ""


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=2000)
    top_k: int | None = None
    stream: bool = True


class QueryResponse(BaseModel):
    answer: str
    citations: list[Citation]
    retrieved: list[Citation]
    model: str
    grounded: bool = True


class IngestResponse(BaseModel):
    document_id: str
    filename: str
    chunks: int


class Chunk(BaseModel):
    chunk_id: str
    document_id: str
    source: str
    text: str
    index: int
    heading: str | None = None
