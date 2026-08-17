SYSTEM_PROMPT = """You are a grounded assistant for an internal knowledge base.
Rules:
- Answer only from the provided context blocks.
- Cite sources inline as [source:chunk_id].
- If the context is insufficient, say you do not know and name the missing fact.
- Never invent policy numbers, dollar amounts, or SLAs.
"""


def build_user_prompt(question: str, citations) -> str:
    blocks = []
    for citation in citations:
        blocks.append(
            f"[{citation.source}:{citation.chunk_id}]\n{citation.text}"
        )
    context = "\n\n".join(blocks) if blocks else "(no context retrieved)"
    return f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer with citations."
