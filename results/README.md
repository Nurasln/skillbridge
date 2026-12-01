# Evaluation results

All numbers in the report come from the files in this folder, produced by
`src/skillbridge/evaluate.py`. Nothing is typed in by hand.

## Setup (all runs)

- **Test set:** the 40 gold CVs that have at least one Good Fit (team gold labels, `data/gold/gold_labels.csv`).
- **Ranking:** `Pipeline().match(cv, final_k=10, method=m, with_explanations=False, strict=True)`.
- **Device:** Apple M4, torch device `mps`.
- **Warm-up:** one warm-up query per method before timing, not counted.
- **Each run was made once.** No re-runs and no picking of a better run.
- **Metrics** (on the top 10 jobs, averaged over CVs):
  - Hit@k = 1 if any Good Fit job is in the top k
  - Recall@k = share of the CV's Good Fit jobs that are in the top k
  - MRR@10 = 1 / rank of the first Good Fit job (0 if none in the top 10)

## Files

| File | Code state | Settings |
|---|---|---|
| `quality.*` | `c4068be` | **Current results.** A copy of `quality_v2.*`; this is the file the app reads |
| `quality_v2.*` | `c4068be` (main `197394a` = #17, #19, #21–#24 merged) | 6 methods, reranker `maxp` (default) |
| `quality_v2_full.*` | `c4068be` | `hybrid_rerank`, `hybrid_fused` with `SKILLBRIDGE_RERANK_STRATEGY=full` (old reranker) |
| `quality_v1.*` | `3facf34` (before #21–#24) | First run, 5 methods. Recall@k added later by `evaluate rescore` from the saved per-CV rankings, without re-running; Hit@k, MRR and latency are exactly as measured then |
| `cost.json` | `3facf34` | `hybrid_rerank` (old reranker), 10 gold CVs x 5 explanations, gemini-3.1-flash-lite, 20 s pause between CVs |

`*_per_cv.csv` files hold every CV's top 10 and the rank of its first Good Fit job; use them for failure examples.

## Notes

- **MaxP vs full reranker** (`quality_v2` vs `quality_v2_full`): MaxP raises Hit@10 and MRR for both `hybrid_rerank` and `hybrid_fused`; Hit@5 does not change. For `hybrid_fused`, Recall@5 drops slightly (0.523 → 0.501). Latency goes up about 3.5x (≈0.9–1.0 s → ≈3.3–3.5 s per query on M4).
- **After #21** (token-sized dense chunks, one BM25 in the system), `dense` and `hybrid` are lower than in v1 (Hit@5: dense 0.775 → 0.625, hybrid 0.800 → 0.700). The fix was made for correctness, not for the score; both rows are reported.
- **BM25** has the highest Hit@5 (0.825) and MRR (0.589) in every run.
- **"514 > 512" warning** in the v2 log: it comes from the token count in `rerank.py` before a job is split into passages. No (CV, passage) pair sent to the model exceeds 512 tokens: the longest of all 42,504 dev pairs is 455 tokens (Nur's check in #24), and `tests/test_rerank.py` checks the budget.
- **Cost** was measured on `3facf34` with `hybrid_rerank`. The explanation step does not depend on the ranking method, so tokens per explanation should stay about the same (the explained jobs differ, so not exactly); end-to-end latency with explanations does change with the method. `evaluate cost --method m` measures another method.
