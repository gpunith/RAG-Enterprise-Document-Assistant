"""
Stage 1 — Ingestion & Parsing

Supports: PDF, DOCX, HTML, plain text, S3 buckets.
Attaches source metadata to every document for downstream filtering.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Iterator

from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    BSHTMLLoader,
    TextLoader,
    S3DirectoryLoader,
)
from langchain_core.documents import Document

from src.utils.logger import get_logger

logger = get_logger(__name__)

SUPPORTED_EXTENSIONS = {
    ".pdf": PyPDFLoader,
    ".docx": Docx2txtLoader,
    ".html": BSHTMLLoader,
    ".htm": BSHTMLLoader,
    ".txt": TextLoader,
    ".md": TextLoader,
}


def load_file(path: str | Path, dept: str = "general") -> list[Document]:
    """Load a single file and attach metadata."""
    path = Path(path)
    loader_cls = SUPPORTED_EXTENSIONS.get(path.suffix.lower())

    if loader_cls is None:
        logger.warning(f"Unsupported file type: {path.suffix} — skipping {path.name}")
        return []

    logger.info(f"Loading {path.name}")
    loader = loader_cls(str(path))
    docs = loader.load()

    # Enrich metadata
    for doc in docs:
        doc.metadata.update({
            "source": path.name,
            "source_path": str(path),
            "dept": dept,
            "file_type": path.suffix.lstrip("."),
        })

    return docs


def load_directory(
    directory: str | Path,
    dept: str = "general",
    recursive: bool = True,
) -> list[Document]:
    """Walk a directory and load all supported files."""
    directory = Path(directory)
    all_docs: list[Document] = []

    glob_pattern = "**/*" if recursive else "*"
    files = [
        f for f in directory.glob(glob_pattern)
        if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS
    ]

    logger.info(f"Found {len(files)} documents in {directory}")

    for file_path in files:
        docs = load_file(file_path, dept=dept)
        all_docs.extend(docs)

    logger.info(f"Loaded {len(all_docs)} pages/sections total")
    return all_docs


def load_s3(bucket: str, prefix: str = "", dept: str = "general") -> list[Document]:
    """Load documents from an S3 bucket."""
    logger.info(f"Loading from s3://{bucket}/{prefix}")
    loader = S3DirectoryLoader(bucket, prefix=prefix)
    docs = loader.load()

    for doc in docs:
        doc.metadata.update({"dept": dept, "source_type": "s3"})

    logger.info(f"Loaded {len(docs)} documents from S3")
    return docs
