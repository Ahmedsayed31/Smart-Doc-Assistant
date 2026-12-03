from re import L
from senetence_transformers import SentenceTransformer
from app.core import settings

settings = settings()

class EmbeddingService:
    def __init__(self,model_name:str = settings.embeding_model):
        self.model = SentenceTransformer(model_name)

    def embed_documents (self, texts:list[str])-> list[list[float]]:
        vectors = self.model.encode(texts,normalize_embeddings=True)
        return vectors.tolist()

    def embed_query (self,query:str)-> list[float]:
        query_victors = self.model.encode(query)
        return query_victors.tolist()

        