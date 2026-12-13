# Smart Document Assistant (RAG)

A small RAG application: upload PDF documents, ask questions, and get
answers grounded in the documents, with source references (file + page).

> **Status:** work in progress. Implemented and measured: PDF ingestion,
> BM25 + dense + hybrid retrieval, reranking, context building and Groq
> generation. Not built yet: the end-to-end pipeline class, the FastAPI
> backend, the Streamlit UI and Docker.

## Goals

- Learn RAG engineering by building it end to end.
- Measure every design decision (chunk size, retrieval strategy, reranking)
instead of guessing.

## Stack

Python, PyPDF, LangChain text splitters, BGE embeddings
(`BAAI/bge-small-en-v1.5` via sentence-transformers), ChromaDB, BM25
(`rank-bm25`), BGE reranker (cross-encoder), Groq API, Pydantic, pytest.
Planned: FastAPI, Streamlit, Docker.

## Architecture

Ingestion (write path):

```
PDF -> per-page text -> clean -> chunks (source, page, chunk_id)
    -> embeddings -> ChromaDB + BM25 index
```

Query (read path):

```
question -> BM25 top-20 + dense top-20 -> RRF fusion
         -> cross-encoder rerank -> top-5 -> context builder
         -> LLM (Groq) -> answer with sources
```

The query path is a funnel: early stages are cheap and recall-oriented,
later stages are expensive and precision-oriented.

### Design decisions

- **One shared data type** (`Chunk`, `ScoredChunk`) is passed between all
stages, so components are swappable.
- **A** `Retriever` **interface** (`retrieve(query, k)`): BM25, dense, hybrid and
the reranking wrapper all implement it, so the evaluation code can compare
any of them without changes.
- **Deterministic chunk ids** (`source_pPAGE_cINDEX`), so ChromaDB, BM25 and
RRF refer to the same chunk.
- **Settings live in one place** (`app/core/config.py`, read from `.env`), so
experiments change an environment variable, not code.
- **Secrets use** `SecretStr`, so printing the settings never leaks the API key.
- **Sources shown to the user come from the context builder**, not from what
the LLM writes, because the LLM does not always follow the citation format.

## Setup

1. Create and activate a virtual environment.
2. `pip install -r requirements.txt`
3. Copy `.env.example` to `.env` and fill in your Groq API key and model id.
  Model ids on Groq change: list the ones active for your key with
   `scratch/list_groq_models.py` (not committed) or the Groq console.
4. Run the tests: `pytest tests/ -v`

The embedding and reranker models are downloaded on first use. After that
they run from the local cache; set `HF_HUB_OFFLINE=1` to work without internet.

## Project structure

```
app/
  core/         config, logging
  models/       Chunk, ScoredChunk
  services/
    ingestion/  loader, cleaner, chunker
    retrieval/  base (interface), sparse (BM25), dense, hybrid (RRF)
    embeddings.py   BGE wrapper
    reranker.py     cross-encoder + RerankingRetriever
    context.py      select, filter and format chunks for the prompt
    generation.py   Groq call and system prompt
  storage/      ChromaDB wrapper
eval/           dataset, metrics, experiment runner
tests/
docs/           experiments log
```

## Evaluation

Retrieval is measured on a small hand-built dataset instead of by eye.

- **Document:** the original RAG paper (19 pages).
- **Dataset:** `eval/dataset_rag_paper.json`, 30 questions (26 answerable,
4 unanswerable). Each answerable question has expected snippets copied
verbatim from the cleaned text.
- **Relevance rule:** a chunk is relevant if it *contains* an expected snippet,
so results do not depend on chunk ids and stay valid when chunk size changes.
- **Metrics:** Precision@K, Recall@K, MRR (`eval/metrics.py`, unit-tested
against hand-computed examples). Unanswerable questions are scored
separately by refusal rate.
- **Question styles:** `literal`, `paraphrase`, `table`, `near_miss`,
`off_topic`, so results can be broken down by style.

Commands:

```
python -m eval.validate_dataset
CHUNK_SIZE=500 CHUNK_OVERLAP=75 TOP_K=5 python -m eval.run_experiment
```

### Results

Settings: chunk_size=500, chunk_overlap=75, top_k=5, 20 rerank candidates.
The BM25, dense and hybrid rows come from a run with 160 chunks; confirm
they match your latest run before publishing. TODO: re-run and update.


| Retriever                 | Recall@5 | MRR   | Refusal |
| ------------------------- | -------- | ----- | ------- |
| BM25                      | 0.808    | 0.651 | 1/4     |
| Dense (bge-small-en-v1.5) | 0.654    | 0.446 | 0/4     |
| Hybrid (RRF)              | 0.885    | 0.672 | 0/4     |
| Hybrid + rerank           | 0.962    | 0.863 | 0/4     |


Precision@5 of the best pipeline is 0.192; it is capped near 0.2 because most
questions have a single relevant chunk, so Recall and MRR are the useful
metrics here.

**What the experiments showed**

- BM25 and dense retrieval fail on different questions. BM25 handles
questions about specific values; dense handles vocabulary mismatches
("reranker" vs "re-ranker"). Hybrid recovered all questions where they
disagreed.
- Reranking gave the clearest gain in MRR (0.672 to 0.863). The Recall
gain is two questions, within noise on 26 questions.
- A bug was found and fixed during the work: the reranker was first given
only k candidates, so it could reorder but never recover a missed chunk.
- No retriever refuses on its own, because each always returns its nearest
chunks. Refusal has to come from a reranker threshold and the prompt.
- Chunk size mattered more than expected in a BM25-only grid
(see `docs/experiments.md`): chunk size 300 was clearly worse than 500
and 800.

### Generation

`GenerationService` sends the numbered context and the question to Groq with
a system prompt that allows answers only from the context and defines one
exact refusal sentence. Temperature is 0.

So far this was checked by hand on four questions (two answerable, two not).
Both unanswerable ones were refused and the answerable ones were answered with
citations. It has **not** yet been measured on the full dataset.

### Known limitations

- Chunking is done page by page, so a passage crossing a page break is split.
- Tables are extracted as flat lines; column meaning is lost.
- The tokenizer splits on hyphens and punctuation (`re-ranker` becomes `re`, `ranker`).
- The evaluation set is small (30 questions, one document), so differences of
one or two questions are noise.
- Only 4 unanswerable questions exist, which is too few to choose a refusal
threshold. The reranker scores of unanswerable and weak answerable questions
overlapped, so no threshold is set yet.
- BM25 is unreliable on documents with only a few chunks.
- The embedding model is English-only. Arabic documents are untested.
- Citations written by the LLM are not always in the requested format.

## Progress

- [x] Project setup, configuration, tests
- [x] Document processing (loader, cleaner, chunker)
- [x] Embeddings and vector database
- [x] Retrieval: BM25, dense, hybrid (RRF)
- [x] Reranking
- [x] Evaluation set and metrics
- [x] Context builder
- [x] Generation (Groq), manually checked
- [ ] RAG pipeline class and answer-level evaluation (refusals)
- [ ] FastAPI backend
- [ ] Streamlit frontend
- [ ] Tests for edge cases, Docker

Experiment notes live in `docs/experiments.md`.