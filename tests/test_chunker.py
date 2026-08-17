from ingestion.chunker import chunk_text


def test_chunker_keeps_markdown_table_together():
    text = """# Policy

Intro paragraph.

| Product | Window |
| --- | --- |
| Credit | 14 days |
| API | none |

Closing sentence that is not a table.
"""
    chunks = chunk_text(text, source="policy.md")
    table_chunks = [c for c in chunks if "| Product |" in c.text]
    assert table_chunks
    assert all("| Credit | 14 days |" in c.text for c in table_chunks)


def test_chunker_records_heading():
    chunks = chunk_text("# Refunds\n\nFourteen days for unused credit.", source="x.md")
    assert chunks[0].heading == "Refunds"
