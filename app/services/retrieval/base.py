from abc import ABC , abstractmethod

from app.models.chunk import ScoredChunk

class Retriever(ABC):
    @abstractmethod
    def retrieve(self , query : str, k:int) -> list[ScoredChunk]:
        pass 
