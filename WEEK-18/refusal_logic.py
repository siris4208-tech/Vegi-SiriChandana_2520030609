"""Small helper for Week 18 refusal handling.

Integrate this helper into the Week 17 /ask endpoint after retrieving chunks.
Tune MIN_CONTEXT_CHARS only after checking your actual retrieved document lengths.
"""

MIN_CONTEXT_CHARS = 40

REFUSAL_MESSAGE = (
    "I don't have enough information in the provided documents to answer that."
)

def has_sufficient_context(chunks, min_chars=MIN_CONTEXT_CHARS):
    """Return True when retrieved chunks contain a meaningful amount of text."""
    if not chunks:
        return False
    combined = " ".join(
        str(chunk.get("text", "")).strip()
        for chunk in chunks
        if chunk.get("text")
    )
    return len(combined) >= min_chars
