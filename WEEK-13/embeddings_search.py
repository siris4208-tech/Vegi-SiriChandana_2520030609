"""Sentence Transformers semantic retrieval implementation."""

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


_MODEL = None


def search_embeddings(documents, query, top_k=3, model_name="all-MiniLM-L6-v2"):
    """Return the top matching documents using sentence embeddings."""
    global _MODEL
    if _MODEL is None:
        _MODEL = SentenceTransformer(model_name)

    texts = [doc["title"] + " " + doc["content"] for doc in documents]
    doc_vectors = _MODEL.encode(texts, normalize_embeddings=True)
    query_vector = _MODEL.encode([query], normalize_embeddings=True)
    scores = cosine_similarity(query_vector, doc_vectors).ravel()
    ranked = scores.argsort()[::-1][:top_k]
    return [(documents[i], float(scores[i])) for i in ranked]
