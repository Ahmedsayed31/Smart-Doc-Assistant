"""Reranker: a cross-encoder reads (query, chunk) together and scores relevance."""
from sentence_transformers import CrossEncoder

from app.core.config import settings
from app.models.chunk import ScoredChunk
from app.services.retrieval.base import Retriever
settings = settings()

class RerankerService:
    def __init__(self,model_name:str = settings.rerank_model):
        self.model = CrossEncoder(model_name)

    def score(self , query:str , texts:list[str])-> list[float]:
        pairs = [(query,text) for text in texts]
        return self.model.predict(pairs).tolist()


class RerankingRetriever(Retriever):
     
    """Wraps any retriever: fetch many candidates, rescore them, keep the best k."""
    def __init__(self,base : Retriever, reranker : RerankerService ,candidates: int = 20 ):
        self.base = base 
        self.reranker = reranker
        self.candidates = candidates

    def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        
        candidates = self.base.retrieve(query=query,k=self.candidates)
        expected = min(self.candidates, len(self.base.retreivers[0].chunks))
        if len(candidates) < expected:
            raise RuntimeError(f"Expected {expected} candidates, got {len(candidates)}")

        if not candidates:
            return []

        scores = self.reranker.score(query=query,texts=[c.chunk.text for c in candidates])

        paired = list(zip(candidates,scores))
        paired.sort(key=lambda pair : pair[1],reverse=True)

        return [
            ScoredChunk(chunk=c.chunk,score=float(score))
            for c ,score in paired[:k]]

