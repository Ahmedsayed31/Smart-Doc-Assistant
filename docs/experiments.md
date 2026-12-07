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

**Conclusion:** TODO (compare with the hypothesis: which parts were right, which were wrong, and why).

---

## Next experiments (not run yet)

- Dense retrieval vs BM25 (needs the embedding model downloaded).
- Hybrid retrieval with RRF vs each retriever alone.
- With and without a reranker.
- Re-run the 6 baseline failures and check whether each one is fixed.
