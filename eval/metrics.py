"""Retrieval metrics. A chunk is 'relevant' if it contains an expected snippet."""
from app.models.chunk import ScoredChunk


def is_relevant(chunk_text: str, expected: list[str]) -> bool:
    # TODO 1: True if any expected snippet appears in chunk_text
    for snippet in expected:
        if snippet in chunk_text:
            return True
    return False


def precision_at_k(results: list[ScoredChunk], expected: list[str], k: int) -> float:
    # TODO 2: relevant chunks in the top k, divided by k
    relevant_chunks = 0
    for result in results:
        if is_relevant(result.chunk.text, expected):
            relevant_chunks += 1
    return relevant_chunks / k


def recall_at_k(results: list[ScoredChunk], expected: list[str], k: int) -> float:
    # TODO 3: fraction of expected snippets found in at least one top-k chunk
    relevant_chunks = 0
    for result in results:
        if is_relevant(result.chunk.text, expected):
            relevant_chunks += 1
    return relevant_chunks / len(expected)


def reciprocal_rank(results: list[ScoredChunk], expected: list[str]) -> float:
    # TODO 4: 1 / rank of the first relevant chunk (ranks start at 1), 0 if none
    for i, result in enumerate(results):
        if is_relevant(result.chunk.text, expected):
            return 1 / (i + 1)
    return 0