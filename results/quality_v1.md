Device: Apple M4, torch device mps; commit dbcf52d; 2026-11-30T20:43:56+00:00; rescored from quality_per_cv.csv (no re-run; latency as measured then)

| Method | Hit@5 | Hit@10 | Recall@5 | Recall@10 | MRR@10 | Latency mean (s) | Latency median (s) | CVs |
|---|---|---|---|---|---|---|---|---|
| tfidf | 0.675 | 0.825 | 0.410 | 0.660 | 0.450 | 0.010 | 0.010 | 40 |
| bm25 | 0.825 | 0.900 | 0.599 | 0.739 | 0.589 | 0.011 | 0.011 | 40 |
| dense | 0.775 | 0.825 | 0.567 | 0.684 | 0.483 | 0.047 | 0.024 | 40 |
| hybrid | 0.800 | 0.900 | 0.555 | 0.703 | 0.516 | 0.029 | 0.026 | 40 |
| hybrid_rerank | 0.650 | 0.750 | 0.358 | 0.534 | 0.374 | 0.890 | 0.892 | 40 |
