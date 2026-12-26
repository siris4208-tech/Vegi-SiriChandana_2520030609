"""Run and compare TF-IDF, BM25, and Sentence Transformers."""

import json
import time
from pathlib import Path

from tfidf_search import search_tfidf
from bm25_search import search_bm25
from embeddings_search import search_embeddings

ROOT = Path(__file__).resolve().parent
DOCS_PATH = ROOT / "data" / "course_materials.json"
QUERIES_PATH = ROOT / "queries.json"


def precision_at_k(results, relevant_ids, k):
    found = [doc["id"] for doc, _ in results[:k]]
    return sum(doc_id in relevant_ids for doc_id in found) / k


def reciprocal_rank(results, relevant_ids):
    for rank, (doc, _) in enumerate(results, start=1):
        if doc["id"] in relevant_ids:
            return 1 / rank
    return 0.0


def run_evaluation(top_k=3):
    documents = json.loads(DOCS_PATH.read_text(encoding="utf-8"))
    queries = json.loads(QUERIES_PATH.read_text(encoding="utf-8"))
    methods = {
        "TF-IDF": search_tfidf,
        "BM25": search_bm25,
        "Sentence Transformers": search_embeddings,
    }

    rows = []
    for method_name, search_function in methods.items():
        for item in queries:
            start = time.perf_counter()
            results = search_function(documents, item["query"], top_k=top_k)
            elapsed_ms = (time.perf_counter() - start) * 1000
            relevant = set(item["relevant_doc_ids"])
            rows.append({
                "method": method_name,
                "query_id": item["query_id"],
                "precision_at_k": precision_at_k(results, relevant, top_k),
                "reciprocal_rank": reciprocal_rank(results, relevant),
                "latency_ms": round(elapsed_ms, 2),
                "top_results": [doc["id"] for doc, _ in results],
            })
            print(f"\n{method_name} | {item['query']}")
            for doc, score in results:
                print(f"  {doc['id']} - {doc['title']} (score={score:.4f})")

    output = ROOT / "evaluation_results.json"
    output.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"\nSaved evaluation results to: {output}")


if __name__ == "__main__":
    run_evaluation()
