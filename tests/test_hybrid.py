import pytest

from app.models.chunk import Chunk, ScoredChunk
from app.services.retrieval.base import Retriever
from app.services.retrieval.hybrid import HybridRetriever


def make_chunk(chunk_id: str) -> Chunk:
    return Chunk(chunk_id=chunk_id, text=chunk_id, source="test.pdf", page=1)


class FakeRetriever(Retriever):
    """Returns a fixed ranking, ignoring the query. Used only in tests."""

    def __init__(self, chunk_ids: list[str]):
        self.chunks = [make_chunk(cid) for cid in chunk_ids]

    def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        return [ScoredChunk(chunk=c, score=1.0) for c in self.chunks][:k]


def test_chunk_in_both_lists_ranks_first():
    hybrid = HybridRetriever([FakeRetriever(["c1", "c2", "c3"]), FakeRetriever(["c3", "c1", "c4"])])
    results = hybrid.retrieve("anything", k=4)
    ids = [r.chunk.chunk_id for r in results]
    assert ids[:2] == ["c1", "c3"]


def test_respects_k():
    hybrid = HybridRetriever([FakeRetriever(["c1", "c2", "c3"]), FakeRetriever(["c3", "c1", "c4"])])
    results = hybrid.retrieve("anything", k=2)
    assert len(results) == 2
    


def test_fused_score_matches_hand_calculation():
    hybrid = HybridRetriever([FakeRetriever(["c1", "c2", "c3"]), FakeRetriever(["c3", "c1", "c4"])])
    results = hybrid.retrieve("anything", k=4)
    
    scores_by_id = {r.chunk.chunk_id: r.score for r in results}
    assert scores_by_id["c1"] == pytest.approx(1/61 + 1/62)