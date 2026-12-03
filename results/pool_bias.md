Source: quality_per_cv.csv (no re-run); labels data/gold/gold_labels.csv; commit 53eb4f2; 2026-12-03T06:40:23+00:00

Share of the top k with no gold label (counted as not Good Fit in every metric).

| Method | Unjudged@5 | Unjudged@10 | CVs |
|---|---|---|---|
| tfidf | 0.330 | 0.415 | 40 |
| bm25 | 0.105 | 0.368 | 40 |
| dense | 0.150 | 0.358 | 40 |
| hybrid | 0.120 | 0.333 | 40 |
| hybrid_rerank | 0.430 | 0.470 | 40 |
| hybrid_fused | 0.145 | 0.320 | 40 |
