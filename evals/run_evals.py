from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from generation.generator import generate_answer  # noqa: E402
from ingestion.chunker import chunk_file  # noqa: E402
from ingestion.embedder import embed_texts, tokenize  # noqa: E402
from retrieval.hybrid_search import hybrid_search  # noqa: E402
from retrieval.reranker import rerank  # noqa: E402
from retrieval.vector_store import SqliteVectorStore  # noqa: E402


def token_f1(pred: str, gold: str) -> float:
    pred_t, gold_t = tokenize(pred), tokenize(gold)
    if not pred_t or not gold_t:
        return 0.0
    overlap = len(set(pred_t) & set(gold_t))
    if overlap == 0:
        return 0.0
    precision = overlap / len(set(pred_t))
    recall = overlap / len(set(gold_t))
    return 2 * precision * recall / (precision + recall)


def faithfulness(answer: str, contexts: list[str]) -> float:
    if answer.lower().startswith("i do not know"):
        return 1.0
    sentences = [s.strip() for s in answer.replace("?", ".").split(".") if len(s.strip()) > 15]
    if not sentences:
        return 1.0
    blob = " ".join(contexts).lower()
    supported = 0
    for sentence in sentences:
        words = [w for w in tokenize(sentence) if len(w) > 3]
        hits = sum(1 for w in words if w in blob)
        if words and hits / len(words) >= 0.4:
            supported += 1
    return supported / len(sentences)


def context_precision(retrieved_sources: list[str], expected_sources: list[str]) -> float:
    if not expected_sources:
        return 1.0
    if not retrieved_sources:
        return 0.0
    hits = sum(1 for source in retrieved_sources if source in expected_sources)
    return hits / len(retrieved_sources)


def context_recall(retrieved_sources: list[str], expected_sources: list[str]) -> float:
    if not expected_sources:
        return 1.0
    return 1.0 if any(source in retrieved_sources for source in expected_sources) else 0.0


def ingest_corpus(store: SqliteVectorStore, docs_dir: Path) -> None:
    for path in sorted(docs_dir.glob("*.md")):
        chunks = chunk_file(path)
        store.upsert(chunks, embed_texts([c.text for c in chunks]))


def main() -> int:
    parser = argparse.ArgumentParser(description="Offline grounded-RAG evals")
    parser.add_argument("--offline", action="store_true", help="Use extractive fallback only")
    parser.add_argument("--dataset", default=str(Path(__file__).with_name("test_dataset.json")))
    args = parser.parse_args()

    dataset = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    store = SqliteVectorStore(ROOT / "data" / "eval.db")
    ingest_corpus(store, ROOT / "docs")

    rows = []
    for item in dataset:
        hits = rerank(item["question"], hybrid_search(item["question"], store=store), top_k=4)
        result = generate_answer(item["question"], hits)
        sources = [c.source for c in hits]
        row = {
            "id": item["id"],
            "question": item["question"],
            "answer": result.answer,
            "model": result.model,
            "faithfulness": round(faithfulness(result.answer, [c.text for c in hits]), 3),
            "context_precision": round(context_precision(sources, item["expected_sources"]), 3),
            "context_recall": round(context_recall(sources, item["expected_sources"]), 3),
            "answer_f1": round(token_f1(result.answer, item["ground_truth"]), 3),
            "sources": ";".join(sources),
        }
        rows.append(row)

    out_dir = Path(__file__).with_name("benchmark_results")
    out_dir.mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    csv_path = out_dir / f"eval-{stamp}.csv"
    md_path = out_dir / f"eval-{stamp}.md"

    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    avg_f = sum(r["faithfulness"] for r in rows) / len(rows)
    avg_p = sum(r["context_precision"] for r in rows) / len(rows)
    avg_r = sum(r["context_recall"] for r in rows) / len(rows)
    avg_a = sum(r["answer_f1"] for r in rows) / len(rows)
    md = [
        f"# RAG eval {stamp}",
        "",
        f"- Faithfulness: **{avg_f:.3f}**",
        f"- Context recall@4: **{avg_r:.3f}**",
        f"- Context precision@4: **{avg_p:.3f}**",
        f"- Answer token F1: **{avg_a:.3f}**",
        "",
        "| id | faith | recall | precision | f1 | sources |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        md.append(
            f"| {row['id']} | {row['faithfulness']} | {row['context_recall']} | {row['context_precision']} | {row['answer_f1']} | {row['sources']} |"
        )
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(md_path.read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
