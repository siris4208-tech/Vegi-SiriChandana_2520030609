"""TF-IDF retrieval implementation."""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def search_tfidf(documents, query, top_k=3):
    """Return the top matching documents using TF-IDF cosine similarity."""
    texts = [doc["title"] + " " + doc["content"] for doc in documents]
    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform(texts + [query])
    scores = cosine_similarity(matrix[-1], matrix[:-1]).ravel()
    ranked = scores.argsort()[::-1][:top_k]
    return [(documents[i], float(scores[i])) for i in ranked]
