"""Dense (semantic) retriever: embed the query, find the nearest chunks."""
from app.models.chunk import ScoredChunk
from app.services.retrieval.base import Retriever
from app.storage.vector_store import ChromaStore


class DenseRetriever(Retriever):
    def __init__(self, embedder, store: ChromaStore):
        # `embedder` is anything with embed_query(text); real or fake
        self.embedder = embedder
        self.store = store

    def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        # TODO 3: embed the query, then return self.store.search(...) for k results
        query_emebdding = self.embedder(query)
        
        return self.store.search(query_embedding=query_emebdding,k=k)
        ...