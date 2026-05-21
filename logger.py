"""
FastAPI app — exposes /query and /ingest endpoints.

Run with:  uvicorn src.api:app --reload
Docs at:   http://localhost:8000/docs
"""
from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.embedding.indexer import load_store
from src.generation.generator import generate
from src.guardrails.checker import apply_all
from src.retrieval.retriever import retrieve
from src.utils.logger import get_logger

logger = get_logger(__name__)
app = FastAPI(
    title="RAG Enterprise Document Assistant",
    description="Ask questions against your internal document corpus.",
    version="1.0.0",
)


class QueryRequest(BaseModel):
    query: str
    dept_filter: str | None = None   # optional metadata filter


class QueryResponse(BaseModel):
    answer: str
    sources: list[dict]
    faithfulness_score: float
    context_chunks_used: int


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest):
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query must not be empty.")

    try:
        store = load_store()
        docs = retrieve(request.query, store)

        if not docs:
            raise HTTPException(
                status_code=404,
                detail="No relevant documents found. Try rephrasing your question.",
            )

        result = generate(request.query, docs)
        clean_answer, report = apply_all(result.answer, docs)

        return QueryResponse(
            answer=clean_answer,
            sources=result.sources,
            faithfulness_score=report.get("faithfulness_score", 1.0),
            context_chunks_used=result.context_used,
        )

    except Exception as e:
        logger.exception(f"Query failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))
