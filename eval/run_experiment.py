import numpy as np
import json
from pathlib import Path
from app.core import settings
from statistics import mean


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
from collections import defaultdict

PDF_PATH = Path("database/rag-lewis-2020.pdf")
DATASET_PATH = Path("eval/dataset_rag_paper.json")
settings = settings()
k = settings.top_k

def evaluate(retriever: BM25Retriever, dataset: list[dict],k: int = k):
    precision , recalls , rss = [], [], []
    refused_correctly = 0
    unanswerable_total  = 0

    per_style = defaultdict(lambda: {"recall":[],"rr":[]})
    failures = []
    not_refused = []


    for item in dataset:

        results = retriever.retrieve(query=item["question"],k=k)
        if not item["answerable"]:
            unanswerable_total +=1
            if not results :
                refused_correctly += 1
            else :
                not_refused.append(item["question"])
            continue

        prec = precision_at_k(results=results,expected=item["expected"],k=k)
        rec = recall_at_k(results=results,expected=item["expected"],k=k)
        RR = reciprocal_rank(results=results,expected=item["expected"])

        per_style[item["style"]]["recall"].append(rec)
        per_style[item["style"]]["rr"].append(RR)

        if rec < 1 :
            failures.append((item["question"],rec))


        precision.append(prec)
        recalls.append(rec)
        rss.append(RR)
    
# Overall summary: this is the line you copy into experiments.md
    print("\n========== OVERALL ==========")
    print(f"Precision@{k}: {mean(precision):.3f}")
    print(f"Recall@{k}:    {mean(recalls):.3f}")
    print(f"MRR:          {mean(rss):.3f}")
    print(f"Refusal rate: {refused_correctly}/{unanswerable_total}")




def per_question_recall(retriever, dataset: list[dict], k: int) -> dict[str, float]:
    """Recall for every answerable question, so retrievers can be compared question by question."""
    out = {}
    for item in dataset:
        if not item["answerable"]:
            continue
        results = retriever.retrieve(item["question"], k)
        out[item["question"]] = recall_at_k(results, item["expected"], k)
    return out
def main():

    pages = clean_text(load_pdf(PDF_PATH))

    chunks = chunk_pages(pages=pages,source=PDF_PATH.name)
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))

    print(f"chunks: {len(chunks)}")

    embedder = EmbeddingService()
    store = ChromaStore(chromadb.EphemeralClient())          # in-memory, rebuilt on every run
    store.add_chunks(chunks, embedder.embed_documents([c.text for c in chunks]))

    bm25 = BM25Retriever(chunks)
    dense = DenseRetriever(embedder, store)
    hybrid = HybridRetriever([bm25, dense])

    reranker = RerankerService()
    reranked = RerankingRetriever(base=hybrid,reranker=reranker,candidates=20)

    for name, retriever in [("bm25", bm25), ("dense", dense), ("hybrid", hybrid),("Rerank + Hybrid",reranked)]:
        print(f"\n################ {name.upper()} ################")
        evaluate(retriever, dataset, k=settings.top_k)

    retrievers = {"bm25": bm25, "dense": dense, "hybrid": hybrid,"Rerank + Hybrid":reranked}
    scores = {name: per_question_recall(r, dataset, settings.top_k) for name, r in retrievers.items()}

    print("\n########## QUESTIONS WHERE THEY DISAGREE ##########")
    for question in scores["bm25"]:
        row = {name: scores[name][question] for name in scores}
        if len(set(row.values())) > 1:
            print(row, "|", question)

    print("\n########## QUESTIONS ALL THREE MISS ##########")
    for question in scores["bm25"]:
        if all(scores[name][question] == 0 for name in scores):
            print(question)



    # answerable_scores, unanswerable_scores = [], []
    # for item in dataset:
    #     top = reranked.retrieve(item["question"],1)
    #     score = top[0].score if top else None
    #     (answerable_scores if item["answerable"] else unanswerable_scores).append(score)

        
    # print("answerable   :", sorted(round(s, 3) for s in answerable_scores))
    # print("unanswerable :", sorted(round(s, 3) for s in unanswerable_scores))


if __name__=="__main__":
    main()