"""Hybrid retriever: fuses several retrievers with Reciprocal Rank Fusion (RRF)."""
from app.models.chunk import Chunk, ScoredChunk
from app.services.retrieval.base import Retriever


class HybridRetriever(Retriever):
    def __init__(self,retreivers:list[Retriever],rrf_k:int =60, candidates: int = 20):
        self.retreivers = retreivers
        self.rrf_k = rrf_k

        self.candidates = candidates
    
    def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        scores : dict[str,float] = {}
        chunk_by_id : dict[str, Chunk] = {}

        for retriver in self.retreivers:
            results = retriver.retrieve(query=query,k=k)

            for rank , result in enumerate(results , start=1):
                chunk_id = result.chunk.chunk_id
                chunk_by_id[chunk_id] = result.chunk

                res = result.score 
                scores[chunk_id] = scores.get(chunk_id,0) + 1 /(rank+self.rrf_k)
        
        ranked_ids = sorted(scores,key= lambda chunk_id : scores[chunk_id],reverse=True)[:k]

        return [ScoredChunk(chunk=chunk_by_id[chunk_id],score=scores[chunk_id]) for chunk_id in ranked_ids]


        
