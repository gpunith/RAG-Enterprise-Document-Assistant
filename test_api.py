"""Tests for the chunking stage."""
import pytest
from langchain_core.documents import Document

from src.chunking.chunker import recursive_chunk, parent_child_chunk


@pytest.fixture
def sample_docs():
    return [
        Document(
            page_content="This is the first paragraph.\n\nThis is the second paragraph. "
            "It has a bit more text to ensure we get multiple chunks out of this document.",
            metadata={"source": "test.pdf", "dept": "hr"},
        )
    ]


def test_recursive_chunk_returns_documents(sample_docs):
    chunks = recursive_chunk(sample_docs, chunk_size=50, chunk_overlap=10)
    assert len(chunks) > 0
    for chunk in chunks:
        assert isinstance(chunk, Document)


def test_recursive_chunk_preserves_metadata(sample_docs):
    chunks = recursive_chunk(sample_docs, chunk_size=50, chunk_overlap=10)
    for chunk in chunks:
        assert chunk.metadata.get("source") == "test.pdf"
        assert chunk.metadata.get("dept") == "hr"


def test_recursive_chunk_size_respected(sample_docs):
    chunk_size = 60
    chunks = recursive_chunk(sample_docs, chunk_size=chunk_size, chunk_overlap=0)
    for chunk in chunks:
        assert len(chunk.page_content) <= chunk_size + 20  # allow small overshoot


def test_parent_child_returns_both(sample_docs):
    parents, children = parent_child_chunk(sample_docs, parent_size=200, child_size=80)
    assert len(parents) >= 1
    assert len(children) >= len(parents)


def test_parent_child_metadata_linkage(sample_docs):
    parents, children = parent_child_chunk(sample_docs, parent_size=200, child_size=80)
    parent_ids = {p.metadata["chunk_id"] for p in parents}
    for child in children:
        assert child.metadata["parent_id"] in parent_ids
