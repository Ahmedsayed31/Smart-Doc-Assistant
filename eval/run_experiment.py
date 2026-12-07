import numpy as np
import json
from pathlib import Path
from app.core import settings
from statistics import mean


from app.services.ingestion.loader import load_pdf
from app.services.ingestion.cleaner import clean_text
from app.services.ingestion.chunker import chunk_pages
from app.services.retrieval.sparse import BM25Retriever
from eval.metrics import precision_at_k, recall_at_k, reciprocal_rank
from collections import defaultdict

PDF_PATH = Path("database/rag-lewis-2020.pdf")
DATASET_PATH = Path("eval/dataset_rag_paper.json")
set = settings()
k = set.top_k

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
    
        
    # print("\n========== RESULTS BY QUESTION STYLE ==========")

    # for style, metrics in per_style.items():
    #     avg_recall = (
    #         sum(metrics["recall"]) / len(metrics["recall"])
    #         if metrics["recall"] else 0
    #     )

    #     avg_rr = (
    #         sum(metrics["rr"]) / len(metrics["rr"])
    #         if metrics["rr"] else 0
    #     )

    #     print(f"\nStyle: {style}")
    #     print(f"  Recall: {avg_recall:.4f}")
    #     print(f"  MRR:    {avg_rr:.4f}")

    # print("\n========== RETRIEVAL FAILURES ==========")

    # if failures:
    #     for question, recall in failures:
    #         print(f"\nQuestion: {question}")
    #         print(f"Recall: {recall:.4f}")
    # else:
    #     print("No retrieval failures!")

    # print("\n========== UNANSWERABLE QUESTIONS NOT REFUSED ==========")

    # if not_refused:
    #     for question in not_refused:
    #         print(f"- {question}")
    # else:
    #     print("All unanswerable questions were correctly refused!")
    
    
# Overall summary: this is the line you copy into experiments.md
    print("\n========== OVERALL ==========")
    print(f"Precision@{k}: {mean(precision):.3f}")
    print(f"Recall@{k}:    {mean(recalls):.3f}")
    print(f"MRR:          {mean(rss):.3f}")
    print(f"Refusal rate: {refused_correctly}/{unanswerable_total}")


def main():

    pages = clean_text(load_pdf(PDF_PATH))

    chunks = chunk_pages(pages=pages,source=PDF_PATH.name)
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))

    print(f"chunks: {len(chunks)}")

    evaluate(retriever=BM25Retriever(chunks),dataset=dataset)
    print(f"chunks: {len(chunks)}")


if __name__=="__main__":
    main()
    

# for cs in 300 500 800 1200; do
#   ov=$((cs * 15 / 100))
#   for k in 3 5 10; do
#     echo "== chunk_size=$cs overlap=$ov top_k=$k"
#     CHUNK_SIZE=$cs CHUNK_OVERLAP=$ov TOP_K=$k python -m eval.run_experiment | sed -n '/OVERALL/,$p'
#   done
# done