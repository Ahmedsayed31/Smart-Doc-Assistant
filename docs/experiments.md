# Experiments log

Rule: write the hypothesis BEFORE running, record the numbers AFTER, and only
then write the conclusion. Never edit a hypothesis after seeing the results.

Common setup for every experiment below:
- Document: RAG paper (19 pages)
- Dataset: `eval/dataset_rag_paper.json` (30 questions: 26 answerable, 4 unanswerable)
- Retriever: BM25 only (stopwords list is still experimental)
- Metrics: Recall@K and MRR are the decision metrics. Precision@K is capped
  near 0.2 because most questions have a single relevant chunk.

---

## Experiment 0: BM25 baseline

**Settings:** chunk_size=400, chunk_overlap=50, top_k=5, 201 chunks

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

**Failures (6 of 26 answerable questions, Recall = 0):**
all are vocabulary mismatches between the question and the text.

| Question word | Word in the paper |
|---|---|
| collapses | collapse |
| reranker | re-ranker (tokenized as `re`, `ranker`) |
| edit | editing |
| sequence | Seq. |
| updated, parts | only fine-tuning the query encoder |
| library, vector | FAISS, MIPS |

**Not refused:** 3 of 4 unanswerable questions (latency, cost, Arabic).
They still share common words with the paper, so BM25 gives them a positive score.

**Conclusions**
- BM25 works (Recall@5 = 0.77 on 201 chunks, versus roughly 0.03 for random picks).
- Failures are about vocabulary, not chunking. Dense retrieval is the expected fix.
- BM25 cannot refuse. Refusal has to come from the reranker threshold and the prompt.

---

## Experiment 1: chunk size and top-k (BM25 only)

**Hypothesis (written before running the grid):**
1. Chunk size will change the results very little, by one or two questions at most,
   because the 6 failures come from vocabulary mismatch and chunk size cannot fix that.
2. Recall@K will increase with K (3 < 5 < 10), and Precision@K will decrease.
3. Very large chunks (1200) will hurt MRR a little: more text per chunk dilutes
   the weight of the matching words.

Why these guesses: BM25 scores words, not meaning, so changing where the text is
cut moves chunk boundaries but does not add the missing words.

**Setup:** overlap is about 15% of chunk_size. One run per cell.

Command (prints only the OVERALL block for each run):

    for cs in 300 500 800 1200; do
      ov=$((cs * 15 / 100))
      for k in 3 5 10; do
        echo "== chunk_size=$cs overlap=$ov top_k=$k"
        CHUNK_SIZE=$cs CHUNK_OVERLAP=$ov TOP_K=$k python -m eval.run_experiment | sed -n '/OVERALL/,$p'
      done
    done

**Results (Recall@K / MRR):**

| chunk_size | chunks | top_k=3 | top_k=5 | top_k=10 |
|---|---|---|---|---|
| 300 | 270 | 0.500 / 0.423	| 0.577 / 0.438 | 0.769 / 0.469 |
| 500 | 158 | 0.769 / 0.641 | 0.808 / 0.651	 | 0.923 / 0.667 |
| 800 | 99 | 0.769 / 0.615  |	0.846 / 0.635	 | 0.923 / 0.645 |
| 1200 | 68 | 0.692 / 0.519 | 0.885 / 0.561 | 0.885 / 0.561 |

**Reading the table:** with 26 answerable questions, one question is worth
about 0.04 of Recall. A difference smaller than about 0.08 (two questions) is
noise on this dataset.


---
## Experiment 2: dense and hybrid (chunk_size=500, overlap=75, top_k=5, 160 chunks)

| Retriever | Recall@5 | MRR | Refusal |
|---|---|---|---|
| BM25 | 0.808 | 0.651 | 1/4 |
| Dense (bge-small-en-v1.5) | 0.654 | 0.446 | 0/4 |
| Hybrid (RRF) | 0.885 | 0.672 | 0/4 |

Per-question view: BM25 and dense fail on different questions.
Hybrid recovered all 8 questions where they disagreed and lost none that BM25 won.
Dense fixed 2 vocabulary-mismatch failures (collapses, reranker) but lost 6 questions about specific values.
All three miss 3 questions (FAISS, keyword-based/BM25, human-readable). Cause not yet confirmed (chunk cut vs weak embeddings).
Dense and hybrid never refuse (0/4): refusal must come from a reranker threshold and the prompt.

## Experiment 3: full retrieval pipeline (chunk_size=500, overlap=75, top_k=5, candidates=20)

| Retriever | Recall@5 | MRR | Refusal |
|---|---|---|---|
| BM25 | 0.808 | 0.651 | 1/4 |
| Dense (bge-small-en-v1.5) | 0.654 | 0.446 | 0/4 |
| Hybrid (RRF) | 0.885 | 0.672 | 0/4 |
| Hybrid + rerank | 0.962 | 0.863 | 0/4 |

- Reranking gave the clearest gain in MRR: 0.672 to 0.863. The Recall gain is +2 questions, within noise on 26 questions.
- Bug found and fixed: the reranker was first given only k candidates instead of 20, so it could only reorder, not recover missed chunks.
- An earlier run with unrecorded settings gave MRR 0.833 for the same pipeline. It is not comparable and is discarded.
- No retriever refuses on its own (0/4 for dense, hybrid, rerank). Refusal must come from a threshold and the prompt.
- Rerank scores of the top chunk overlapped between unanswerable and weak answerable questions (measured before the final run, with only 4 unanswerable questions), so no threshold is chosen yet. Decide it with the prompt, with at least 12 unanswerable questions.

