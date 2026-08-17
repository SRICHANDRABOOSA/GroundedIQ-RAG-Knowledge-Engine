from __future__ import annotations

import hashlib
import re
from pathlib import Path

from config import Settings, get_settings
from schemas import Chunk

HEADING_RE = re.compile(r"(?m)^(#{1,6}\s+.+)$")
TABLE_ROW_RE = re.compile(r"(?m)^\s*\|.+\|\s*$")


def _stable_id(*parts: str) -> str:
    return hashlib.sha256("::".join(parts).encode()).hexdigest()[:16]


def _split_markdown_blocks(text: str) -> list[tuple[str | None, str]]:
    """Keep headings with the following section. Keep markdown tables intact."""
    lines = text.replace("\r\n", "\n").split("\n")
    blocks: list[tuple[str | None, list[str]]] = []
    current_heading: str | None = None
    buf: list[str] = []
    in_table = False

    def flush() -> None:
        nonlocal buf
        if buf and any(line.strip() for line in buf):
            blocks.append((current_heading, buf))
        buf = []

    for line in lines:
        if HEADING_RE.match(line):
            flush()
            current_heading = line.lstrip("#").strip()
            buf = [line]
            in_table = False
            continue
        is_table = bool(TABLE_ROW_RE.match(line))
        if is_table:
            in_table = True
            buf.append(line)
            continue
        if in_table and not is_table:
            flush()
            in_table = False
            buf = [line]
            continue
        buf.append(line)
    flush()
    return [(heading, "\n".join(body).strip()) for heading, body in blocks]


def _window(text: str, size: int, overlap: int) -> list[str]:
    if len(text) <= size:
        return [text]
    step = max(1, size - overlap)
    chunks = []
    start = 0
    while start < len(text):
        end = min(len(text), start + size)
        if end < len(text):
            cut = text.rfind(" ", start, end)
            if cut > start + size // 2:
                end = cut
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + step)
    return chunks


def chunk_text(
    text: str,
    source: str,
    document_id: str | None = None,
    settings: Settings | None = None,
) -> list[Chunk]:
    settings = settings or get_settings()
    document_id = document_id or _stable_id(source)
    chunks: list[Chunk] = []
    index = 0
    for heading, block in _split_markdown_blocks(text):
        for piece in _window(block, settings.chunk_size, settings.chunk_overlap):
            chunk_id = _stable_id(document_id, str(index), piece[:40])
            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    document_id=document_id,
                    source=source,
                    text=piece,
                    index=index,
                    heading=heading,
                )
            )
            index += 1
    return chunks


def chunk_file(path: Path, settings: Settings | None = None) -> list[Chunk]:
    text = path.read_text(encoding="utf-8")
    return chunk_text(text, source=path.name, document_id=_stable_id(path.name, text[:80]), settings=settings)
