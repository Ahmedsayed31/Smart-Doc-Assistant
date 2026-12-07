# Smart Document Assistant (RAG)

A small RAG application: upload PDF documents, ask questions, and get
answers grounded in the documents, with source references (file + page).

> **Status:** work in progress. Currently implemented: PDF ingestion
> (load, clean, chunk) and a BM25 retriever.

## Goals

- Learn RAG engineering by building it end to end.
- Measure every design decision (chunk size, retrieval strategy,
  reranking) instead of guessing.

## Planned stack

Python, FastAPI, Streamlit, PyPDF, LangChain text splitters,
BGE embeddings (sentence-transformers), ChromaDB, BM25 (rank-bm25),
BGE reranker, Groq API, Pydantic, pytest, Docker.

## Architecture (planned)

Ingestion: PDF -> per-page text -> clean -> chunks (with source + page)
-> embeddings -> ChromaDB + BM25 index.

Query: question -> dense search + BM25 -> RRF fusion -> reranker
-> context building -> LLM -> answer with sources.

## Setup

1. Create and activate a virtual environment.
2. `pip install -r requirements.txt`
3. Copy `.env.example` to `.env` and fill in your Groq API key.
4. TODO: add the command that runs the tests.

## Project structure

TODO: paste the short folder tree (app/, eval/, tests/, ...).

## Progress

- [x] Phase 1: project setup and configuration
- [x] Phase 2: document processing (loader, cleaner, chunker)
- [ ] Phase 3: embeddings
- [ ] Phase 4: vector database
- [ ] Phase 5: retrieval (BM25 done, dense and hybrid pending)
- [ ] Evaluation, reranking, LLM, API, UI, Docker

Experiment notes live in `docs/experiments.md`.

## Evaluation

Retrieval is measured on a small hand-built dataset instead of by eye.

- **Document:** the original RAG paper (19 pages, 201 chunks).
- **Dataset:** `eval/dataset_rag_paper.json`, 30 questions
  (26 answerable, 4 unanswerable). Each answerable question has one or more
  expected snippets copied verbatim from the cleaned text.
- **Relevance rule:** a chunk is relevant if it *contains* an expected snippet,
  so results do not depend on chunk ids and stay valid when chunk size changes.
- **Metrics:** Precision@K, Recall@K, MRR (`eval/metrics.py`, unit-tested by hand-computed examples).
  Unanswerable questions are scored separately by refusal rate (empty result list).
- **Question styles:** `literal`, `paraphrase`, `table`, `near_miss`, `off_topic`,
  so results can be broken down by style.

Validate the dataset, then run an experiment:

    python -m eval.validate_dataset
    CHUNK_SIZE=400 CHUNK_OVERLAP=50 TOP_K=5 python -m eval.run_experiment

### Baseline: BM25 only

Settings: chunk_size=400, chunk_overlap=50, top_k=5.

| Metric | Value |
|---|---|
| Precision@5 | 0.154 |
| Recall@5 | 0.769 |
| MRR | 0.535 |
| Refusal rate | 1/4 |

| Style | Recall | MRR |
|---|---|---|
| literal | 1.000 | 1.000 |
| table | 0.833 | 0.472 |
| paraphrase | 0.737 | 0.531 |

**Observations**

- All 6 retrieval failures are vocabulary mismatches between the question and
  the text (for example "reranker" vs "re-ranker", "collapses" vs "collapse").
  This is the case dense retrieval is expected to fix.
- BM25 almost never refuses: unrelated questions still share common words with
  the document. Refusal must come from a reranker threshold and the prompt.
- Precision@K is capped near 0.2 here, because most questions have a single
  relevant chunk. Recall and MRR are the useful metrics.

**Chunk size / top-k experiment:** TODO (see `docs/experiments.md`).

### Known limitations

- Chunking is done page by page, so a passage crossing a page break is split.
- Tables are extracted as flat lines; column meaning is lost.
- The tokenizer splits on hyphens and punctuation (`re-ranker` becomes `re`, `ranker`).