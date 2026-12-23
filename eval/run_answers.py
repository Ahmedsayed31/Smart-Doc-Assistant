import json
import time
from pathlib import Path

import chromadb

from app.services.embeddings import EmbeddingService
from app.services.retrieval.dense import DenseRetriever
from app.services.retrieval.hybrid import HybridRetriever
from app.storage.vector_store import ChromaStore
from app.services.reranker import RerankerService, RerankingRetriever



from app.services.ingestion.loader import load_pdf
from app.services.ingestion.cleaner import clean_text
from app.services.ingestion.chunker import chunk_pages
from app.services.retrieval.sparse import BM25Retriever
from eval.metrics import precision_at_k, recall_at_k, reciprocal_rank

from app.core.config import settings
from app.services.generation import GenerationService
from app.services.rag_pipeline import RagPipeline


settings = settings()

DATASET_PATH = Path("eval/dataset_rag_paper.json")
PDF_PATH = Path("database/rag-lewis-2020.pdf")




def build_retreiver():
    pages = clean_text(load_pdf(PDF_PATH))

    chunks = chunk_pages(pages=pages,source=PDF_PATH.name)
    print(f"chunks: {len(chunks)}")

    embedder = EmbeddingService()
    store = ChromaStore(chromadb.EphemeralClient())          # in-memory, rebuilt on every run
    store.add_chunks(chunks, embedder.embed_documents([c.text for c in chunks]))

    bm25 = BM25Retriever(chunks)
    dense = DenseRetriever(embedder, store)
    hybrid = HybridRetriever([bm25, dense])

    reranker = RerankerService()
    rerank = RerankingRetriever(base=hybrid,reranker=reranker,candidates=20)

    retriverd = {'bm25': bm25,"dense":dense,"hybrid":hybrid,"reranker":rerank}
    return retriverd

def main():

    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))

    retrievers = build_retreiver()
   
    Gen = GenerationService()
    rag = RagPipeline(
        generator=Gen,
        retriever= retrievers["reranker"],
        top_k=settings.top_k)

    wrongly_refused, correctly_refused = [], []
    unanswerable_total = 0

    for item in dataset:
        response = rag.ask(item['question'])
        
        if not item["answerable"]:
            unanswerable_total += 1

            if response.refused:
                correctly_refused.append(item['question'])
        
        else:
            if response.refused:
                wrongly_refused.append(item['question'])

    time.sleep(2)

    print(f"refused correctly: {len(correctly_refused)}/{unanswerable_total}")
    print(f"wrongly refused: {len(wrongly_refused)}")
    print("Wrongly refused questions:")
    for q in wrongly_refused:
        print(f" - {q}")

if __name__ == "__main__":
    main()
