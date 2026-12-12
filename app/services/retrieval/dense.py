"""Dense (semantic) retriever: embed the query, find the nearest chunks."""
from multiprocessing.spawn import import_main_path
from app.models.chunk import ScoredChunk
from app.services.retrieval.base import Retriever
from app.storage.vector_store import ChromaStore
from app.services.embeddings import EmbeddingService


class DenseRetriever(Retriever):
    def __init__(self, embedder: EmbeddingService , store: ChromaStore):
        # `embedder` is anything with embed_query(text); real or fake
        self.embedder = embedder
        self.store = store

    def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        query_emebdding = self.embedder.embed_query(query)
        
        return self.store.search(query_embedding=query_emebdding,k=k)