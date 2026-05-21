"""Tests for the guardrails stage."""
import pytest
from src.guardrails.checker import check_faithfulness, redact_pii


def test_faithfulness_fully_cited():
    answer = "The policy allows 16 weeks [HR-2024.pdf, p.2]. Contractors get 6 weeks [HR-2024.pdf, p.4]."
    score = check_faithfulness(answer, [])
    assert score == 1.0


def test_faithfulness_no_citations():
    answer = "The policy allows 16 weeks of leave. Contractors get a different amount."
    score = check_faithfulness(answer, [])
    assert score == 0.0


def test_faithfulness_partial():
    answer = (
        "The policy allows 16 weeks [HR-2024.pdf]. "
        "There are also additional benefits available."
    )
    score = check_faithfulness(answer, [])
    assert 0.0 < score < 1.0


def test_faithfulness_short_answer():
    # Very short answers should not penalise the score
    score = check_faithfulness("Yes.", [])
    assert score == 1.0


def test_redact_pii_no_crash():
    # Should not raise even if presidio isn't installed
    result = redact_pii("Contact John Smith at john@example.com")
    assert isinstance(result, str)
    assert len(result) > 0
