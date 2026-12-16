"""RAG pipeline: question -> retrieve -> build context -> LLM -> answer + sources."""
from dataclasses import dataclass

from app.models.chunk import ScoredChunk
from app.services.context import build_context
from app.services.generation import GenerationService,NO_ANSWER
from app.services.retrieval.base import Retriever


@dataclass
class ragResponse:
    answer : str
    sources : list[ScoredChunk]
    refused : bool


class RagPipeline:
    def __init__(self, retriever: Retriever, generator: GenerationService,
                 top_k: int = 5, min_score: float = 0.0, max_chars: int = 4000):

        self.retreiver = retriever
        self.generation = generator
        self.top_k = top_k
        self.min_score = min_score
        self.max_chars = max_chars
    
    def ask(self,question:str)-> ragResponse:
        result = self.retreiver.retrieve(question,k=self.top_k)
        context,used= build_context(results=result,min_score=self.min_score,max_chars=self.max_chars)
        answer  = self.generation.answer(question=question,context=context)

        refused = answer.strip() == NO_ANSWER

        sources = [] if refused else used 


    
        return ragResponse(answer=answer,sources=sources,refused=refused)



        
