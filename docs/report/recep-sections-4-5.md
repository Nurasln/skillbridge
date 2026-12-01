# Report: Recep Kamil Fırat (Sections 4, 5 retrieval part, 9 AI row)

Sources: main c5e4794, results from PR #16 (`results/quality_v2.md`, `quality_v2_full.md`, `quality_v1.md`), PR #21. No number typed by hand.


## 4. Technical Architecture: corrections to Dilara's draft

Replace these sentences in the draft (the rest matches the code):

- **"match() can run any of five methods (tfidf, bm25, dense, hybrid, hybrid_rerank)"** →
  "match() can run any of six methods (tfidf, bm25, dense, hybrid, hybrid_rerank, hybrid_fused). The default is hybrid_fused."
  ⚠️ main `pipeline.py` still has `DEFAULT_METHOD = "hybrid_rerank"`. Dilara said she is changing it. Check before submitting.
- **Indexing**, add: "CVs and postings are longer than the model's 256-token input. Each text is split into overlapping whole-word windows sized with the model's own tokenizer (at most 254 tokens plus [CLS]/[SEP], about 50 tokens overlap). Every window is embedded, and the windows are mean-pooled into one L2-normalised vector, so inner product equals cosine similarity. No window is cut by the model (0 of 1,568 windows over the limit, 306 texts checked)."
- **Indexing**, add: "The BM25 index uses the same tokenizer as the BM25 baseline (lower-case words, English stop words removed, Unicode letters kept whole so Turkish words are not split). The BM25 inside hybrid is therefore exactly the bm25 baseline: same ranking and scores on 233/233 gold and dev CVs."
- **Candidate retrieval**, specify: "BM25 and dense each rank max(5k, 100) postings (capped at the pool size); RRF with k = 60 fuses the two lists and keeps the top 20."
- **Reranking**, replace "The CV and the posting share a limit of 512 tokens." with:
  "The cross-encoder reads at most 512 tokens per pair. With MaxP (PR #24, Dai & Callan, 2019) it reads the CV's summary and skills (200 tokens) with each 250-token passage of the posting and keeps the best passage score, so no pair is cut."
- **New bullet, Fusion (pipeline.py, hybrid_fused)**: "The reranker does not replace the hybrid order. Over the same 20 candidates, the BM25 rank, the dense rank and the reranker rank are fused again with RRF (k = 60). If the reranker fails, only BM25 and dense are fused and the reason is listed in result.fallbacks."
- Diagram: add the fusion box after the reranker (Reranker → RRF of three ranks → Top 5 → Explanation).

## 5. Implementation and Results: retrieval implementation (Recep)

**Retrieval implementation.** Dense retrieval embeds the CV with all-MiniLM-L6-v2 and searches a FAISS IndexFlatIP index (exact search, 71 postings). BM25 uses rank-bm25 (Okapi) with the baseline tokenizer. Hybrid retrieval fuses the two rankings with Reciprocal Rank Fusion (Cormack et al., 2009, k = 60). RRF uses only ranks, so the scores need no scaling. hybrid_rerank reorders the 20 hybrid candidates with the cross-encoder. hybrid_fused, our default, fuses the BM25, dense and reranker ranks of those candidates.

**A fix during the project (PR #21).** The first version had two retrieval errors. First, it used 180-word windows: 131 of 499 windows were longer than 256 tokens and were cut by the model. Second, the BM25 in hybrid kept stop words, so it was not the BM25 we report as a baseline. We fixed both and remeasured. The fix lowered dense (Hit@5 0.775 → 0.625) and hybrid (0.800 → 0.700) on the gold set. It is a correctness fix, not a score gain. Both rows go in the results table (v1 = commit 3facf34 before the fix; v2 = commit c4068be after).

**Results** (40 gold CVs, Apple M4, mps, one warm-up query, every run once; `results/quality_v2.md`):

| Method | Hit@5 | Hit@10 | Recall@10 | MRR@10 | Latency mean (s) |
|---|---|---|---|---|---|
| tfidf (baseline) | 0.675 | 0.825 | 0.660 | 0.450 | 0.013 |
| bm25 | 0.825 | 0.900 | 0.739 | 0.589 | 0.015 |
| dense | 0.625 | 0.825 | 0.679 | 0.493 | 0.031 |
| hybrid | 0.700 | 0.800 | 0.641 | 0.522 | 0.029 |
| hybrid_rerank | 0.625 | 0.800 | 0.576 | 0.406 | 3.291 |
| **hybrid_fused (default)** | 0.750 | 0.900 | 0.726 | 0.584 | 3.487 |

Before the PR #21 fix (v1): dense 0.775 / 0.825 / 0.684 / 0.483, hybrid 0.800 / 0.900 / 0.703 / 0.516.

**Reading the table.**
- hybrid_fused beats the TF-IDF baseline on every metric (Hit@5 +0.075, MRR +0.134), which is the comparison the brief asks for.
- BM25 is still the strongest single method. hybrid_fused matches it on Hit@10 and is close on MRR (0.584 vs 0.589); the Hit@5 gap is 3 of 40 CVs (1 CV = 0.025).
- The reranker alone is the weakest (MRR 0.406). It helps only as one vote in the fusion.
- Why BM25 is strong here: postings and CVs share very specific terms (tool and skill names). The dense model averages long texts into one vector, and the general wording of a posting dominates it.
- MaxP costs about 3.5× the time of the full-text reranker (3.49 s vs 0.98 s per query for hybrid_fused, `quality_v2_full.md`).
- Limits: the test set is small (n = 40). The default was chosen on the gold set because the dev labels are unreliable, so the default's gold score is optimistic.

## 9. AI usage row (send to Dilara)

| Tool | What it was used for | Part of the project | Team member | How the output was checked |
|---|---|---|---|---|
| Claude Code | Wrote retrieval.py (embedding windows, FAISS index, hybrid RRF, public rrf_fuse/bm25_search) and the two retrieval fixes; Turkish tokenizer fix in baselines.py; drafted my report sections | src/skillbridge/retrieval.py (PR #17, #21), baselines.py (PR #22), report sections 4–5 | Recep Kamil Fırat | Reviewed every change; checked 0/1,568 windows over the token limit and BM25-in-hybrid = BM25 baseline on 233/233 CVs; every report number taken from results/ files |
