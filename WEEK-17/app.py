"""
Week 17: RAG API endpoint
- Retrieves relevant chunks from the existing ChromaDB store.
- Builds a context containing source labels.
- Uses local Ollama for grounded generation.
- Returns citations with the answer.
"""
import os
from typing import List, Optional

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

app = FastAPI(
    title="Week 17 - Grounded RAG API",
    description="Retrieval-augmented generation with context and source citations.",
    version="1.0.0",
)

# Load these once when the API process starts.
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
    question: str = Field(..., min_length=3, description="Question to answer from the indexed documents")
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
    """Embed the question and retrieve the nearest indexed chunks."""
    if collection is None:
        raise HTTPException(
            status_code=503,
            detail=(
                f"Chroma collection '{COLLECTION_NAME}' was not found in '{CHROMA_PATH}'. "
                "Run the Week 14-16 indexing program first, or set COLLECTION_NAME correctly. "
                f"Original error: {COLLECTION_ERROR}"
            ),
        )

    query_vector = embedding_model.encode(
        [question], normalize_embeddings=True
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
        metadata = metadatas[index] if index < len(metadatas) and metadatas[index] else {}
        source = str(metadata.get("doc_id", metadata.get("source", "Unknown document")))
        chunks.append({
            "chunk_id": str(chunk_id),
            "source": source,
            "text": str(content),
            "distance": distances[index] if index < len(distances) else None,
        })
    return chunks


def construct_prompt(question: str, chunks):
    """Build a bounded context and instruct the LLM to use only that context."""
    context_parts = []
    for number, chunk in enumerate(chunks, start=1):
        context_parts.append(
            f"[{number}] Source: {chunk['source']} | Chunk ID: {chunk['chunk_id']}\n"
            f"{chunk['text']}"
        )
    context = "\n\n".join(context_parts)

    prompt = f"""You are a careful question-answering assistant.
Answer the question using ONLY the supplied context.
Do not use outside knowledge and do not invent facts.
If the context does not contain enough information, say:
"I don't have enough information in the provided documents to answer that."
For every factual claim, add an inline citation such as [1] or [2].
Only cite source numbers that appear in the context.

CONTEXT:
{context}

QUESTION:
{question}

GROUNDED ANSWER:"""
    return prompt


def generate_answer(prompt: str):
    """Call the locally running Ollama model."""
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
                "Could not reach Ollama. Start Ollama and ensure the model is available. "
                f"Details: {exc}"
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
    chunks = retrieve_context(request.question, request.top_k)
    if not chunks:
        return AskResponse(
            answer="I don't have enough information in the provided documents to answer that.",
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
