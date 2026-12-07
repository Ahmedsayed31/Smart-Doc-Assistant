"""Retrieval metrics. A chunk is 'relevant' if it contains an expected snippet."""
from app.models.chunk import ScoredChunk


def is_relevant(chunk_text: str, expected: list[str]) -> bool:
    # TODO 1: True if any expected snippet appears in chunk_text
    for snippet in expected:
        if snippet in chunk_text:
            return True
    return False


def precision_at_k(results, expected, k):
    top_k = results[:k]  # only look at the first k results
    relevant = sum(1 for r in top_k if is_relevant(r.chunk.text, expected))
    return relevant / k

def recall_at_k(results, expected, k):
    top_k = results[:k]
    found = 0
    for snippet in expected:
        for r in top_k:
            if snippet in r.chunk.text:
                found += 1
                break
    return found / len(expected)

def reciprocal_rank(results: list[ScoredChunk], expected: list[str]) -> float:
    for i, result in enumerate(results):
        if is_relevant(result.chunk.text, expected):
            return 1 / (i + 1)
    return 0


