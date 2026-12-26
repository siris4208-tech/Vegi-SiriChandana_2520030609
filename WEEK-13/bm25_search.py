"""BM25 retrieval implementation."""

from rank_bm25 import BM25Okapi
import re


def _tokenize(text):
    return re.findall(r"\b\w+\b", text.lower())


def search_bm25(documents, query, top_k=3):
    """Return the top matching documents using BM25."""
    corpus = [_tokenize(doc["title"] + " " + doc["content"]) for doc in documents]
    model = BM25Okapi(corpus)
    scores = model.get_scores(_tokenize(query))
    ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
    return [(documents[i], float(scores[i])) for i in ranked]
