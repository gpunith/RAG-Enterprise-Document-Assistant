"""Integration tests for the FastAPI app (mocks external services)."""
import pytest
from unittest.mock import MagicMock, patch
from fastapi.testclient import TestClient

from src.api import app

client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_query_empty_string():
    response = client.post("/query", json={"query": ""})
    assert response.status_code == 400


@patch("src.api.load_store")
@patch("src.api.retrieve")
@patch("src.api.generate")
@patch("src.api.apply_all")
def test_query_success(mock_guardrails, mock_generate, mock_retrieve, mock_store):
    from langchain_core.documents import Document
    from src.generation.generator import RAGResponse

    mock_store.return_value = MagicMock()
    mock_retrieve.return_value = [
        Document(page_content="Test context.", metadata={"source": "test.pdf"})
    ]
    mock_generate.return_value = RAGResponse(
        answer="Test answer [test.pdf].",
        sources=[{"source": "test.pdf", "page": 1, "dept": "hr", "excerpt": "Test..."}],
        context_used=1,
    )
    mock_guardrails.return_value = ("Test answer [test.pdf].", {"faithfulness_score": 1.0})

    response = client.post("/query", json={"query": "What is the leave policy?"})
    assert response.status_code == 200
    data = response.json()
    assert "answer" in data
    assert "sources" in data
    assert data["faithfulness_score"] == 1.0


@patch("src.api.load_store")
@patch("src.api.retrieve")
def test_query_no_results(mock_retrieve, mock_store):
    mock_store.return_value = MagicMock()
    mock_retrieve.return_value = []

    response = client.post("/query", json={"query": "Something with no matches"})
    assert response.status_code == 404
