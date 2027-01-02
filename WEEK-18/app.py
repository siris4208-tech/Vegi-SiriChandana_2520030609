
"""
Week 18: RAG API with refusal path
- Retrieves relevant chunks from the ChromaDB store.
- Builds grounded context using source labels.
- Uses local Ollama for answer generation.
- Returns citations for supported answers.
- Refuses questions when retrieved context is not relevant.
"""

import os
from typing import List

import chromadb
import requests
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer


CHROMA_PATH = os.getenv("CHROMA_PATH", "chroma_store")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "chunks_40")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:1b")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
DEFAULT_TOP_K = int(os.getenv("TOP_K", "3"))

# Maximum accepted Chroma distance for a relevant result.
REFUSAL_DISTANCE_THRESHOLD = 0.50

REFUSAL_MESSAGE = (
    "I don't have enough information in the provided documents to answer that."
)


app = FastAPI(
    title="Week 18 - Grounded RAG API",
    description="RAG API with relevance-based refusal and source citations.",
    version="0.3.0",
)


# Load models and database once when the API starts.
chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
embedding_model = SentenceTransformer(EMBEDDING_MODEL)

try:
    collection = chroma_client.get_collection(COLLECTION_NAME)
except Exception as exc:
    collection = None
    COLLECTION_ERROR = str(exc)
else:
    COLLECTION_ERROR = None


class AskRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=3,
        description="Question to answer from the indexed documents",
    )
    top_k: int = Field(DEFAULT_TOP_K, ge=1, le=10)


class Citation(BaseModel):
    source: str
    chunk_id: str
    excerpt: str


class AskResponse(BaseModel):
    answer: str
    citations: List[Citation]
    retrieved_chunks: int
    model: str


def retrieve_context(question: str, top_k: int):
    """Retrieve the nearest document chunks for a question."""

    if collection is None:
        raise HTTPException(
            status_code=503,
            detail=(
                f"Chroma collection '{COLLECTION_NAME}' was not found "
                f"in '{CHROMA_PATH}'. "
                "Run the indexing program first or check COLLECTION_NAME. "
                f"Original error: {COLLECTION_ERROR}"
            ),
        )

    query_vector = embedding_model.encode(
        [question],
        normalize_embeddings=True,
    )[0].tolist()

    result = collection.query(
        query_embeddings=[query_vector],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    ids = (result.get("ids") or [[]])[0]
    documents = (result.get("documents") or [[]])[0]
    metadatas = (result.get("metadatas") or [[]])[0]
    distances = (result.get("distances") or [[]])[0]

    chunks = []

    for index, chunk_id in enumerate(ids):
        content = documents[index] if index < len(documents) else None

        if not content:
            continue

        metadata = (
            metadatas[index]
            if index < len(metadatas) and metadatas[index]
            else {}
        )

        source = str(
            metadata.get(
                "doc_id",
                metadata.get("source", "Unknown document"),
            )
        )

        chunks.append(
            {
                "chunk_id": str(chunk_id),
                "source": source,
                "text": str(content),
                "distance": (
                    distances[index]
                    if index < len(distances)
                    else None
                ),
            }
        )

    return chunks


def construct_prompt(question: str, chunks):
    """Build a prompt that restricts answers to retrieved context."""

    context_parts = []

    for number, chunk in enumerate(chunks, start=1):
        context_parts.append(
            f"[{number}] Source: {chunk['source']} "
            f"| Chunk ID: {chunk['chunk_id']}\n"
            f"{chunk['text']}"
        )

    context = "\n\n".join(context_parts)

    prompt = f"""You are a careful question-answering assistant.
Answer the question using ONLY the supplied context.
Do not use outside knowledge and do not invent facts.
If the context does not contain enough information, say:
"{REFUSAL_MESSAGE}"
For every factual claim, add an inline citation such as [1] or [2].
Only cite source numbers that appear in the context.

CONTEXT:
{context}

QUESTION:
{question}

GROUNDED ANSWER:"""

    return prompt


def generate_answer(prompt: str):
    """Generate an answer using the local Ollama model."""

    try:
        response = requests.post(
            f"{OLLAMA_URL.rstrip('/')}/api/generate",
            json={
                "model": OLLAMA_MODEL,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0.1},
            },
            timeout=180,
        )

        response.raise_for_status()

        return response.json().get("response", "").strip()

    except requests.RequestException as exc:
        raise HTTPException(
            status_code=502,
            detail=(
                "Could not reach Ollama. Start Ollama and ensure "
                f"the model is available. Details: {exc}"
            ),
        )


@app.get("/")
def home():
    return {
        "message": "Grounded RAG API is running",
        "docs": "/docs",
        "collection": COLLECTION_NAME,
        "collection_available": collection is not None,
        "ollama_model": OLLAMA_MODEL,
        "version": "0.3.0",
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "chroma_collection_available": collection is not None,
        "collection": COLLECTION_NAME,
        "ollama_model": OLLAMA_MODEL,
    }


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):
    """Answer supported questions and refuse unsupported questions."""

    chunks = retrieve_context(request.question, request.top_k)

    # Refuse if no useful context was retrieved.
    if (
        not chunks
        or chunks[0]["distance"] is None
        or chunks[0]["distance"] > REFUSAL_DISTANCE_THRESHOLD
    ):
        return AskResponse(
            answer=REFUSAL_MESSAGE,
            citations=[],
            retrieved_chunks=0,
            model=OLLAMA_MODEL,
        )

    prompt = construct_prompt(request.question, chunks)
    answer = generate_answer(prompt)

    citations = [
        Citation(
            source=chunk["source"],
            chunk_id=chunk["chunk_id"],
            excerpt=chunk["text"][:300],
        )
        for chunk in chunks
    ]

    return AskResponse(
        answer=answer,
        citations=citations,
        retrieved_chunks=len(chunks),
        model=OLLAMA_MODEL,
    )
