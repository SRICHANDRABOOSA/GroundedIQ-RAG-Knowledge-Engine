from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from config import Settings, get_settings
from ingestion.embedder import cosine
from schemas import Chunk


class VectorStore:
    def upsert(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        raise NotImplementedError

    def search(self, query_embedding: list[float], top_k: int) -> list[tuple[Chunk, float]]:
        raise NotImplementedError

    def all_chunks(self) -> list[Chunk]:
        raise NotImplementedError

    def list_documents(self) -> list[dict]:
        raise NotImplementedError


class SqliteVectorStore(VectorStore):
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL,
                    source TEXT NOT NULL,
                    heading TEXT,
                    chunk_index INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    embedding TEXT NOT NULL
                )
                """
            )

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        return conn

    def upsert(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        with self._connect() as conn:
            for chunk, embedding in zip(chunks, embeddings, strict=True):
                conn.execute(
                    """
                    INSERT OR REPLACE INTO chunks
                    (chunk_id, document_id, source, heading, chunk_index, text, embedding)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        chunk.chunk_id,
                        chunk.document_id,
                        chunk.source,
                        chunk.heading,
                        chunk.index,
                        chunk.text,
                        json.dumps(embedding),
                    ),
                )
            conn.commit()

    def search(self, query_embedding: list[float], top_k: int) -> list[tuple[Chunk, float]]:
        scored: list[tuple[Chunk, float]] = []
        for chunk, embedding in self._rows():
            scored.append((chunk, cosine(query_embedding, embedding)))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]

    def all_chunks(self) -> list[Chunk]:
        return [chunk for chunk, _ in self._rows()]

    def list_documents(self) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT source, document_id, COUNT(*) AS n FROM chunks GROUP BY source, document_id"
            ).fetchall()
        return [dict(row) for row in rows]

    def _rows(self) -> list[tuple[Chunk, list[float]]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM chunks").fetchall()
        out: list[tuple[Chunk, list[float]]] = []
        for row in rows:
            chunk = Chunk(
                chunk_id=row["chunk_id"],
                document_id=row["document_id"],
                source=row["source"],
                text=row["text"],
                index=row["chunk_index"],
                heading=row["heading"],
            )
            out.append((chunk, json.loads(row["embedding"])))
        return out


class PgVectorStore(VectorStore):
    """Optional pgvector backend. Requires `pip install .[pg]` and VECTOR_BACKEND=pgvector."""

    def __init__(self, dsn: str):
        self.dsn = dsn
        self._ensure()

    def _connect(self):
        import psycopg

        return psycopg.connect(self.dsn)

    def _ensure(self) -> None:
        with self._connect() as conn:
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL,
                    source TEXT NOT NULL,
                    heading TEXT,
                    chunk_index INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    embedding vector(256)
                )
                """
            )
            conn.commit()

    def upsert(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        with self._connect() as conn:
            for chunk, embedding in zip(chunks, embeddings, strict=True):
                conn.execute(
                    """
                    INSERT INTO chunks (chunk_id, document_id, source, heading, chunk_index, text, embedding)
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (chunk_id) DO UPDATE SET
                        text = EXCLUDED.text,
                        embedding = EXCLUDED.embedding
                    """,
                    (
                        chunk.chunk_id,
                        chunk.document_id,
                        chunk.source,
                        chunk.heading,
                        chunk.index,
                        chunk.text,
                        embedding,
                    ),
                )
            conn.commit()

    def search(self, query_embedding: list[float], top_k: int) -> list[tuple[Chunk, float]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT chunk_id, document_id, source, heading, chunk_index, text,
                       1 - (embedding <=> %s::vector) AS score
                FROM chunks
                ORDER BY embedding <=> %s::vector
                LIMIT %s
                """,
                (query_embedding, query_embedding, top_k),
            ).fetchall()
        results = []
        for row in rows:
            chunk = Chunk(
                chunk_id=row[0],
                document_id=row[1],
                source=row[2],
                text=row[5],
                index=row[4],
                heading=row[3],
            )
            results.append((chunk, float(row[6])))
        return results

    def all_chunks(self) -> list[Chunk]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT chunk_id, document_id, source, heading, chunk_index, text FROM chunks"
            ).fetchall()
        return [
            Chunk(
                chunk_id=row[0],
                document_id=row[1],
                source=row[2],
                text=row[5],
                index=row[4],
                heading=row[3],
            )
            for row in rows
        ]

    def list_documents(self) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT source, document_id, COUNT(*) AS n FROM chunks GROUP BY source, document_id"
            ).fetchall()
        return [{"source": row[0], "document_id": row[1], "n": row[2]} for row in rows]


_STORE: VectorStore | None = None


def get_store(settings: Settings | None = None) -> VectorStore:
    global _STORE
    settings = settings or get_settings()
    if _STORE is None:
        if settings.vector_backend == "pgvector":
            _STORE = PgVectorStore(settings.database_url)
        else:
            _STORE = SqliteVectorStore(settings.sqlite_path)
    return _STORE


def reset_store() -> None:
    global _STORE
    _STORE = None
