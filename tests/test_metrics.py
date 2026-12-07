import pytest

from app.models.chunk import Chunk, ScoredChunk
from eval.metrics import precision_at_k, recall_at_k, reciprocal_rank


def make_result(text: str) -> ScoredChunk:
    # Tiny helper: wrap a text in a ScoredChunk so we can feed the metrics
    chunk = Chunk(chunk_id="x", text=text, source="test.pdf", page=1)
    return ScoredChunk(chunk=chunk, score=1.0)


def worked_example():
    # Same example as the one solved by hand: relevant chunks at rank 2 and 4
    results = [
        make_result("campus info"),
        make_result("fees: $5,000 - $8,000"),
        make_result("admissions info"),
        make_result("graduate fees: $6,500 - $10,000"),
        make_result("alumni info"),
    ]
    expected = ["$5,000 - $8,000", "$6,500 - $10,000"]
    return results, expected


def test_precision():
    results, expected = worked_example()
    # pytest.approx because floats like 1/3 are never compared with ==)
    assert precision_at_k(results, expected, k=3) == pytest.approx(1 / 3)
    assert precision_at_k(results, expected, k=5) == pytest.approx(0.4)


def test_recall():
    results, expected = worked_example()
    assert recall_at_k(results, expected, k=3) == pytest.approx(0.5)
    assert recall_at_k(results, expected, k=5) == pytest.approx(1.0)


def test_reciprocal_rank():
    results, expected = worked_example()
    assert reciprocal_rank(results, expected) == pytest.approx(0.5)
