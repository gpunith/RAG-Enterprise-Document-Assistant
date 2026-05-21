"""
Stage 5 — Generation with Guardrails

Constructs a grounded prompt, calls Claude, and returns
the answer with source citations.

The system prompt strictly prevents the model from using
knowledge outside the provided context.
"""
from __future__ import annotations

from dataclasses import dataclass

from anthropic import Anthropic
from langchain_core.documents import Document

from src.utils.config import settings
from src.utils.logger import get_logger

logger = get_logger(__name__)

SYSTEM_PROMPT = """You are an enterprise document assistant.

Rules you must ALWAYS follow:
1. Answer ONLY using information from the provided context chunks.
2. After each claim, cite the source using [source_name, p.N] format.
3. If the context does not contain enough information to answer, say:
   "I couldn't find a clear answer in the available documents."
4. Never make up facts, numbers, dates, or names.
5. Keep answers concise and professional."""


def format_context(docs: list[Document]) -> str:
    """Format retrieved docs into a numbered context block."""
    blocks = []
    for i, doc in enumerate(docs, 1):
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "")
        page_label = f", p.{page}" if page else ""
        blocks.append(
            f"[{i}] Source: {source}{page_label}\n{doc.page_content.strip()}"
        )
    return "\n\n---\n\n".join(blocks)


@dataclass
class RAGResponse:
    answer: str
    sources: list[dict]
    context_used: int


def generate(query: str, docs: list[Document]) -> RAGResponse:
    """Call Claude with grounded context and return a structured response."""
    client = Anthropic(api_key=settings.anthropic_api_key)

    context = format_context(docs)
    user_message = f"""Context chunks:

{context}

---

Question: {query}"""

    logger.info(f"Calling Claude with {len(docs)} context chunks...")

    response = client.messages.create(
        model=settings.anthropic_model,
        max_tokens=1024,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_message}],
    )

    answer = response.content[0].text

    sources = [
        {
            "source": doc.metadata.get("source", "unknown"),
            "page": doc.metadata.get("page"),
            "dept": doc.metadata.get("dept"),
            "excerpt": doc.page_content[:200] + "...",
        }
        for doc in docs
    ]

    return RAGResponse(answer=answer, sources=sources, context_used=len(docs))
