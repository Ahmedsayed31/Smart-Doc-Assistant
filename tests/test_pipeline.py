from app.models.chunk import Chunk, ScoredChunk
from app.services.generation import NO_ANSWER
from app.services.rag_pipeline import RagPipeline
from app.services.retrieval.base import Retriever


def make_result(chunk_id: str, text: str, score: float = 1.0) -> ScoredChunk:
    chunk = Chunk(chunk_id=chunk_id, text=text, source="test.pdf", page=1)
    return ScoredChunk(chunk=chunk, score=score)


class FakeRetriever(Retriever):
    """Returns a fixed list of results, ignoring the query."""

    def __init__(self, results: list[ScoredChunk]):
        self.results = results

    def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        return self.results[:k]


class FakeGenerator:
    """Stands in for Groq. Records the last context it received."""

    def __init__(self):
        self.last_context = None

    def answer(self, question: str, context: str) -> str:
        self.last_context = context
        if not context.strip():
            return NO_ANSWER
        return "Some answer [1]"


def test_normal_answer_has_sources():
    retriever = FakeRetriever([make_result("a", "text a"), make_result("b", "text b")])
    pipeline = RagPipeline(retriever, FakeGenerator())
    response = pipeline.ask("any question")
    assert response.refused == False
    assert len(response.sources) == 2
    assert response.answer == "Some answer [1]"


def test_refusal_has_no_sources():
    class RefusingGenerator(FakeGenerator):
        def answer(self, question, context):
            return NO_ANSWER

    retriever = FakeRetriever([make_result("a", "text a")])
    pipeline = RagPipeline(retriever, RefusingGenerator())
    response = pipeline.ask("any question")
    assert response.refused is True
    assert response.sources == []
    assert response.answer == NO_ANSWER


def test_low_scores_are_filtered_before_the_llm():
    generator = FakeGenerator()
    retriever = FakeRetriever([make_result("a", "text a", score=0.1)])
    pipeline = RagPipeline(retriever, generator, min_score=0.5)
    response = pipeline.ask("any question")
    assert generator.last_context == ""
    assert response.refused == True
    assert response.sources == []
    # TODO: assert that generator.last_context is empty (nothing passed the filter)
    # TODO: assert that the response is a refusal