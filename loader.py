"""
Stage 3 — Embedding & Indexing

Embeds chunks using OpenAI's text-embedding-3-large and upserts them
into a Qdrant collection. Supports hybrid BM25 + dense search.
"""
from __future__ import annotations

from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

from src.utils.config import settings, yaml_config
from src.utils.logger import get_logger

logger = get_logger(__name__)

_cfg = yaml_config.get("embedding", {})
_vs_cfg = yaml_config.get("vector_store", {})


def get_embedder() -> OpenAIEmbeddings:
    return OpenAIEmbeddings(
        model=settings.embedding_model,
        openai_api_key=settings.openai_api_key,
    )


def get_qdrant_client() -> QdrantClient:
    return QdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key or None,
    )


def ensure_collection(client: QdrantClient, collection: str, vector_size: int = 3072):
    """Create the Qdrant collection if it doesn't already exist."""
    existing = [c.name for c in client.get_collections().collections]
    if collection not in existing:
        client.create_collection(
            collection_name=collection,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )
        logger.info(f"Created Qdrant collection: {collection}")
    else:
        logger.info(f"Using existing collection: {collection}")


def index_chunks(chunks: list[Document]) -> QdrantVectorStore:
    """Embed chunks and upsert into the vector store. Returns the store."""
    embedder = get_embedder()
    client = get_qdrant_client()
    collection = settings.qdrant_collection

    ensure_collection(client, collection, vector_size=_cfg.get("dimensions", 3072))

    logger.info(f"Indexing {len(chunks)} chunks into '{collection}'...")
    store = QdrantVectorStore.from_documents(
        documents=chunks,
        embedding=embedder,
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key or None,
        collection_name=collection,
    )
    logger.info("Indexing complete.")
    return store


def load_store() -> QdrantVectorStore:
    """Load an existing vector store for querying."""
    return QdrantVectorStore(
        client=get_qdrant_client(),
        collection_name=settings.qdrant_collection,
        embedding=get_embedder(),
    )
