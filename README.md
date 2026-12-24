# Smart Document Assistant (RAG)

Upload PDF documents, ask questions about them, and get answers grounded in the
documents, with source references (file and page). When the documents do not
contain the answer, the assistant says so instead of guessing.

> **Status:** working end to end (backend, web UI, Docker). Built as a learning
> project: every design decision was measured on a small evaluation set instead
> of guessed. Limitations are listed honestly at the end.

![Alt text describing the image](artifacts/image.png)

## Features

- PDF upload, text extraction, cleaning and chunking with page-level metadata.
- Hybrid retrieval: BM25 + dense (BGE embeddings), fused with Reciprocal Rank Fusion.
- Cross-encoder reranking of the top 20 candidates.
- Grounded generation with Groq: answers only from the retrieved context, with
numbered citations, and one fixed refusal sentence when the answer is absent.
- REST API (FastAPI) and a chat UI (Streamlit).
- Persistent storage (ChromaDB on disk); documents survive restarts.
- Docker Compose: backend and frontend start with one command.



## Quick start

1. Create `.env` from `.env.example` and fill in your Groq API key and model id.
  **Docker reads** `.env` **more strictly than Python.** Write `KEY=value` with
   no spaces around `=`, no quotes around values, and Unix line endings (no `\r`).
   Otherwise Docker passes the quotes or the `\r` as part of the value
   (this caused an "Invalid API Key" error during development).
   Model ids on Groq change; check the ones active for your key in the Groq console.
2. Make sure the embedding and reranker models are in your local Hugging Face
  cache (they download on first use, internet needed once).
3. Start everything:
  docker compose up --build
4. Open the UI at `http://localhost:8501` and the API docs at `http://localhost:8000/docs`.

Without Docker:

```
pip install -r requirements.txt
uvicorn app.main:app --reload
streamlit run frontend/streamlit_app.py
```

After the models are cached, set `HF_HUB_OFFLINE=1` to run without internet
(Groq itself still needs internet).
 

## API


| Request                      | Purpose                                               | Notable errors                                                         |
| ---------------------------- | ----------------------------------------------------- | ---------------------------------------------------------------------- |
| `POST /documents`            | Upload and process a PDF                              | 400 not a PDF / no extractable text, 409 already uploaded              |
| `GET /documents`             | List documents with chunk counts                      |                                                                        |
| `DELETE /documents/{source}` | Delete a document                                     | 404 unknown document                                                   |
| `POST /ask`                  | Ask a question, get answer + sources + `refused` flag | 409 no documents, 422 invalid question, 502 language model unavailable |




## Architecture

Ingestion (once per document):

```
PDF -> per-page text -> clean -> chunks (source, page, chunk_id)
    -> embeddings -> ChromaDB (BM25 index rebuilt from the stored chunks)
```

Query (every question):

```
question -> BM25 top-20 + dense top-20 -> RRF fusion
         -> cross-encoder rerank -> top-5 -> context builder
         -> LLM (Groq) -> answer + sources
```

The query path is a funnel: early stages are cheap and recall-oriented,
later stages are expensive and precision-oriented.
 

### Design decisions

- **One shared data type** (`Chunk`, `ScoredChunk`) flows through every stage.
- **A** `Retriever` **interface** (`retrieve(query, k)`) implemented by BM25, dense,
hybrid and the reranking wrapper, so the evaluation code compares any of them unchanged.
- **Deterministic chunk ids**, so ChromaDB, BM25 and RRF refer to the same chunk.
- **Thin API routes**: they validate input, call a service and return a response.
All RAG logic lives in `app/services`.
- **Public schemas are separate from internal types** (`SourceRef` vs `ScoredChunk`),
so internal changes do not break API clients.
- **Heavy objects are created once** (`Container`) and the BM25 index and pipeline
are rebuilt from ChromaDB after every upload or delete.
- **Sources shown to the user come from the context builder**, not from the
LLM's text, because the LLM does not always follow the citation format.
- **Secrets use** `SecretStr`; settings live in one place and are read from `.env`.
- **Dependencies are injected**, so tests run the full pipeline with fakes
(no models, no network).



## Project structure

```
app/
  main.py            FastAPI app factory
  api/               routes (documents, ask) and dependencies
  core/              config, container (wiring of all services)
  models/            Chunk, ScoredChunk
  schemas/           public Pydantic schemas
  services/
    ingestion/       loader, cleaner, chunker, ingestion service
    retrieval/       BM25, dense, hybrid (RRF), Retriever interface
    embeddings.py    BGE wrapper
    reranker.py      cross-encoder and reranking retriever
    context.py       select, filter and format chunks for the prompt
    generation.py    Groq call and system prompt
    rag_pipeline.py  retrieve -> context -> generate
  storage/           ChromaDB wrapper
frontend/            Streamlit app and its Dockerfile
eval/                dataset, metrics, experiment and answer runners
tests/               unit and API tests
docs/                experiments log
Dockerfile, docker-compose.yml
```



## Evaluation

Retrieval and answers were measured on a hand-built dataset.

- **Document:** the original RAG paper (19 pages).
- **Dataset:** `eval/dataset_rag_paper.json`, 40 questions: 26 answerable and
14 unanswerable. Answerable questions have expected snippets copied verbatim
from the cleaned text. The unanswerable ones are mostly near-miss: they reuse
words from the paper but the answer is not in it.
- **Relevance rule:** a chunk is relevant if it contains an expected snippet,
so results do not depend on chunk ids and stay valid when chunk size changes.
- **Metrics:** Precision@K, Recall@K, MRR (`eval/metrics.py`, unit-tested against
hand-computed examples). Unanswerable questions are scored by refusal rate.

Run: `python -m eval.validate_dataset`, then
`CHUNK_SIZE=500 CHUNK_OVERLAP=75 TOP_K=5 python -m eval.run_experiment`.
 

### Retrieval results

Settings: chunk_size=500, chunk_overlap=75, top_k=5, 20 rerank candidates.
The BM25, dense and hybrid rows come from an earlier run of the same setup;
re-run to confirm before quoting them.


| Retriever                 | Recall@5 | MRR   |
| ------------------------- | -------- | ----- |
| BM25                      | 0.808    | 0.651 |
| Dense (bge-small-en-v1.5) | 0.654    | 0.446 |
| Hybrid (RRF)              | 0.885    | 0.672 |
| Hybrid + rerank           | 0.962    | 0.863 |


Precision@5 of the best pipeline is 0.192. It is capped near 0.2 because most
questions have a single relevant chunk, so Recall and MRR are the useful metrics.

- BM25 and dense retrieval fail on different questions: BM25 handles specific
values, dense handles vocabulary mismatches ("reranker" vs "re-ranker").
Hybrid recovered every question where they disagreed.
- Reranking gave the clearest gain in MRR. The Recall gain is two questions,
which is within noise on 26 questions.
- A bug found during the work: the reranker was first given only k candidates
instead of 20, so it could reorder but never recover a missed chunk.
- In a BM25-only grid, chunk size 300 was clearly worse than 500 and 800.



### Answer results (full pipeline, no score threshold, Groq `openai/gpt-oss-20b`)

- Unanswerable questions refused: **14/14**. No retriever refuses on its own
(they always return their nearest chunks); the refusal comes from the prompt.
- Answerable questions refused by mistake: **2/26**. One was a retrieval miss
(the right chunk was not in the top 5, so refusing was correct). In the other
the right chunk was retrieved; a likely cause is flat table text (unconfirmed).
- A reranker score threshold was **not** adopted: the top rerank scores of the
unanswerable questions (0.0 to 0.35) overlap with the weakest answerable ones,
and catching all of them would have cost about 5 of 26 answerable questions.
- Answer correctness was only spot-checked by hand on a few questions; it is
**not** a measured accuracy.

Details and raw numbers: `docs/experiments.md`.
 

## Known limitations

- Evaluation uses a single document and 40 questions, so differences of one or
two questions are noise. Results may not transfer to other documents.
- Answer correctness (faithfulness) is not measured, only retrieval and refusals.
- Chunking is done page by page, so a passage crossing a page break is split.
- Tables are extracted as flat lines; column meaning is lost.
- The BM25 tokenizer splits on hyphens and punctuation (`re-ranker` becomes `re`, `ranker`).
- Each question is independent: there is no conversation history, so follow-up
questions are not understood.
- No protection against concurrent uploads from several users; the retrieval
pipeline is rebuilt after every upload or delete.
- Scanned (image-only) PDFs are rejected; there is no OCR.
- The embedding model is English-only. Arabic documents are untested.
- No authentication, and uploaded documents are visible to every user of the instance.
- Citations written by the LLM are not always in the requested format
(the sources list returned by the API is reliable).



## Possible next steps

Measure answer faithfulness, test a longer and more complex document (tables,
Arabic), add conversation history with query rewriting, and add logging of
latency and token usage per question.
 