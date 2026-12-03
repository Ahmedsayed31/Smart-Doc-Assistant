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