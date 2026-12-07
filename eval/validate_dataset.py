"""Check that every expected snippet really exists in the document text."""
import json
from pathlib import Path    

from app.services.ingestion.loader import load_pdf
from app.services.ingestion.cleaner import clean_text


PDF_PATH = Path("database/rag-lewis-2020.pdf")  # adjust if you moved it
DATASET_PATH = Path("eval/dataset_rag_paper.json")

def main():

    pages = clean_text(load_pdf(PDF_PATH))

    full_text = '\n'.join(text for _,text in pages)

    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    problems = 0
    
    for i, item in enumerate(dataset):
        if not item["answerable"] and item["expected"]:
            print(f"[{i}] unanswerable but has expected snippets: {item['question']}")
            problems += 1
        
        
        for snippet in item["expected"]:
            if snippet not in full_text:
                print(f"the question {item["question"]} and {snippet} is missing")
                problems +=1

    print(f"Checked {len(dataset)} questions, {problems} problem(s)")


if __name__ == "__main__":
    main()