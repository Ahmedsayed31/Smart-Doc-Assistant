from app.models.chunk import Chunk
from app.services.retrieval.sparse import BM25Retriever


def make_chunk(chunk_id: str, text: str) -> Chunk:
    # Small helper so tests stay short and readable
    return Chunk(chunk_id=chunk_id, text=text, source="test.pdf", page=1)


def test_returns_matching_chunk_first():
    # Need >= 3 chunks: BM25 gives a term weight 0 if it appears in half the corpus
    chunks = [
        make_chunk("a", "tuition fees are 5000 dollars"),
        make_chunk("b", "the campus has a library"),
        make_chunk("c", "students live in the dormitory"),
    ]
    retriever = BM25Retriever(chunks)
    results = retriever.retrieve("tuition fees", k=2)
    # ScoredChunk wraps the chunk, so the id lives on .chunk
    assert results[0].chunk.chunk_id == "a"

def test_unrelated_query_returns_nothing():
    chunks = [make_chunk("a", "tuition fees are 5000 dollars")]
    retriever = BM25Retriever(chunks)
    results = retriever.retrieve("bake a cake", k=3)
    assert len(results) == 0