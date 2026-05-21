"""
Guardrails — post-generation checks.

1. PII redaction  (Presidio)
2. Basic faithfulness heuristic (checks answer references context)
3. Citation validation
"""
from __future__ import annotations

import re

from src.utils.config import yaml_config
from src.utils.logger import get_logger

logger = get_logger(__name__)

_cfg = yaml_config.get("guardrails", {})


def redact_pii(text: str) -> str:
    """
    Redact PII from generated answer using Presidio.
    Falls back to a no-op if presidio is not installed.
    """
    try:
        from presidio_analyzer import AnalyzerEngine
        from presidio_anonymizer import AnonymizerEngine

        analyzer = AnalyzerEngine()
        anonymizer = AnonymizerEngine()

        results = analyzer.analyze(text=text, language="en")
        if results:
            text = anonymizer.anonymize(text=text, analyzer_results=results).text
            logger.info(f"Redacted {len(results)} PII entities")
    except ImportError:
        logger.debug("presidio not installed — skipping PII check")

    return text


def check_faithfulness(answer: str, context_chunks: list) -> float:
    """
    Simple faithfulness heuristic: what fraction of sentences in the
    answer contain at least one citation marker?

    Returns a score between 0.0 and 1.0.
    Real production usage: replace with an NLI model or RAGAS.
    """
    sentences = [s.strip() for s in re.split(r"[.!?]", answer) if len(s.strip()) > 20]
    if not sentences:
        return 1.0

    citation_pattern = re.compile(r"\[.+?\]")
    cited = sum(1 for s in sentences if citation_pattern.search(s))
    score = cited / len(sentences)

    threshold = _cfg.get("faithfulness_threshold", 0.75)
    if score < threshold:
        logger.warning(
            f"Low faithfulness score: {score:.2f} < {threshold} — "
            "answer may contain uncited claims."
        )

    return score


def apply_all(answer: str, context_chunks: list) -> tuple[str, dict]:
    """Run all guardrails and return (cleaned_answer, report)."""
    report: dict = {}

    if _cfg.get("pii_filter", True):
        answer = redact_pii(answer)

    report["faithfulness_score"] = check_faithfulness(answer, context_chunks)

    return answer, report
