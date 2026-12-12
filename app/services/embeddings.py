"""Embedding service: wraps the BGE model so no other file imports sentence-transformers."""
from sentence_transformers import SentenceTransformer

from app.core.config import settings

# BGE recommends this prefix for short queries. It is NOT added to documents.
# Confirm the exact wording on the model card of the model you use.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

settings=settings()
class EmbeddingService:
    def __init__(self, model_name: str = settings.embedding_model):
        # The model is loaded once here, never per request
        self.model = SentenceTransformer(model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        # normalize_embeddings=True makes every vector length 1,
        # so cosine similarity and dot product give the same ranking
        return self.model.encode(texts, normalize_embeddings=True).tolist()

    def embed_query(self, query: str) -> list[float]:
        return self.model.encode(QUERY_PREFIX + query, normalize_embeddings=True).tolist()