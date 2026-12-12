# tests/test_context.py
from app.models.chunk import Chunk, ScoredChunk
from app.services.context import build_context

def make_result(text, score=0.9, source="doc.pdf", page=1):
    chunk = Chunk(text=text,chunk_id=0, source=source, page=page,)
    return ScoredChunk(chunk=chunk, score=score)

def test_numbering_and_source_in_text():
    results = [
        make_result("First chunk", score=0.9, source="a.pdf", page=1),
        make_result("Second chunk", score=0.8, source="b.pdf", page=5),
    ]

    context, used = build_context(results)

    assert "[1] (source: a.pdf, page 1)" in context
    assert "[2] (source: b.pdf, page 5)" in context
    assert "First chunk" in context
    assert "Second chunk" in context

def test_min_score_filters_low_and_keeps_numbering():

    results = [
        make_result("Good one", score=0.9),
        make_result("Bad one", score=0.1),
        make_result("Good two", score=0.8),
    ]

    context, used = build_context(results, min_score=0.5)

    assert len(used) == 2
    assert "Bad one" not in context
    assert "[1]" in context
    assert "[2]" in context
    assert "[3]" not in context

def test_max_chars_stops_and_used_is_correct():
    results = [
        make_result("A" * 100, score=0.9),
        make_result("B" * 100, score=0.8),
        make_result("C" * 100, score=0.7),
    ]

    context, used = build_context(results, max_chars=150)

    assert len(used) == 1
    assert "A" in context
    assert "B" not in context
    assert "C" not in context
    assert len(context) <= 150