"""
Stage 4 — Retrieval & Reranking

Two-step funnel:
  1. Fetch top-20 candidates via ANN (Qdrant)
  2. Rerank with Cohere cross-encoder → top-5

Also supports:
  - Multi-query expansion (improves recall on ambiguous queries)
  - MMR diversity filter (removes near-duplicate chunks)
"""
from __future__ import annotations

from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.multi_query import MultiQueryRetriever
from langchain_anthropic import ChatAnthropic
from langchain_cohere import CohereRerank
from langchain_core.vectorstores import VectorStore

from src.utils.config import settings, yaml_config
from src.utils.logger import get_logger

logger = get_logger(__name__)

_cfg = yaml_config.get("retrieval", {})


def build_retriever(store: VectorStore, use_rerank: bool = True):
    """
    Build the full retrieval pipeline.

    Parameters
    ----------
    store       : the loaded Qdrant vector store
    use_rerank  : set False to skip Cohere (e.g. in dev without a key)
    """
    top_k_fetch = _cfg.get("top_k_fetch", 20)
    top_k_rerank = _cfg.get("top_k_rerank", 5)

    # Base ANN retriever
    base = store.as_retriever(
        search_type="mmr" if _cfg.get("mmr_lambda") else "similarity",
        search_kwargs={
            "k": top_k_fetch,
            "lambda_mult": _cfg.get("mmr_lambda", 0.5),
        },
    )

    # Optional multi-query expansion
    llm = ChatAnthropic(
        model=settings.anthropic_model,
        anthropic_api_key=settings.anthropic_api_key,
        temperature=0,
    )
    multi_query = MultiQueryRetriever.from_llm(retriever=base, llm=llm)

    # Optional Cohere reranking
    if use_rerank and settings.cohere_api_key:
        reranker = CohereRerank(
            cohere_api_key=settings.cohere_api_key,
            top_n=top_k_rerank,
            model="rerank-english-v3.0",
        )
        final = ContextualCompressionRetriever(
            base_retriever=multi_query,
            base_compressor=reranker,
        )
        logger.info("Retriever: multi-query + Cohere rerank")
        return final

    logger.info("Retriever: multi-query (no rerank — set COHERE_API_KEY to enable)")
    return multi_query


def retrieve(query: str, store: VectorStore) -> list:
    """Retrieve relevant chunks for a query."""
    retriever = build_retriever(store, use_rerank=bool(settings.cohere_api_key))
    docs = retriever.invoke(query)
    logger.info(f"Retrieved {len(docs)} chunks for query: '{query[:60]}...'")
    return docs
