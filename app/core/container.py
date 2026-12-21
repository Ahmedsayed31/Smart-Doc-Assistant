"""Container: holds the heavy objects, created once, and rebuilds the retrieval pipeline."""
from app.services import reranker
import chromadb

from app.core.config import settings
from app.services.embeddings import EmbeddingService
from app.services.generation import GenerationService
from app.services.ingestion.service import IngestionService
from app.services.rag_pipeline import RagPipeline
from app.services.reranker import RerankerService, RerankingRetriever
from app.services.retrieval.dense import DenseRetriever
from app.services.retrieval.hybrid import HybridRetriever
from app.services.retrieval.sparse import BM25Retriever
from app.storage.vector_store import ChromaStore

cfg = settings()

class Container :
    def __init__(self,embedder,reranker,generator,store:ChromaStore):
        self.embedder = embedder
        self.reranker = reranker
        self.generator = generator
        self.store = store
        self.ingestion = IngestionService(embedder,store)
        self.pipeline : RagPipeline
        self.rebuild()

    def rebuild(self) -> None:
        """Rebuild BM25 and the pipeline from whatever Chroma holds right now."""
        chunks = self.store.get_all_chunks()
        # BM25Okapi crashes on an empty corpus, so with no documents there is no pipeline
        if not chunks :
            self.pipeline = None
            return
            
        bm25 = BM25Retriever(chunks=chunks)
        dense = DenseRetriever(embedder=self.embedder,store=self.store)
        hybrid = HybridRetriever([bm25,dense])
        rerank = RerankingRetriever(base=hybrid,reranker=self.reranker)
        self.pipeline = RagPipeline(rerank,self.generator,top_k=cfg.top_k)

    
def build_real_container()-> Container:
    client = chromadb.PersistentClient(path=cfg.chroma_dir)
    return Container(
        embedder=EmbeddingService(),
        reranker=RerankerService(),
        generator=GenerationService(),
        store=GenerationService()
    )

        

        