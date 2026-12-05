# Reranker choice on the dev split

Run 2026-12-05T12:11:29+00:00, code commit `8f1a50f`, NVIDIA GeForce RTX 4060 Laptop GPU (cuda, torch 2.14.1+cu130). Script: `scripts/reranker_dev_check.py`.

Dev split: 184 CVs with at least one Good Fit, the dataset's original labels (not the team's gold labels); 71-job pool; hybrid top 20, then the cross-encoder. Hit@k and MRR over the 20 returned jobs. max_length = the token limit given to the cross-encoder for CV + job together. Reranker time per CV after one warm-up call; retrieval time not included.

| Reranker | max_length | Hit@5 | Hit@10 | MRR | Rerank s / CV |
|---|---|---|---|---|---|
| none (hybrid top 20) | – | 0.332 | 0.505 | 0.232 | – |
| cross-encoder/ms-marco-MiniLM-L-6-v2 | 512 | 0.272 | 0.522 | 0.180 | 0.092 |
| BAAI/bge-reranker-base | 512 | 0.380 | 0.565 | 0.224 | 0.336 |

## Notes (written by hand; no numbers typed)

- **Same results as the model choice on 26 Nov 2026.** All three rows above equal the numbers posted in PR #6 from that run (same code, commit `8f1a50f`). Its output file was lost (it was kept in a temporary folder), so it was re-run here on the same laptop. Times differ slightly between runs; MiniLM was timed on the CPU on 26 Nov and on the GPU here.
- **bge-reranker-v2-m3 not reproduced.** The script also runs `BAAI/bge-reranker-v2-m3` with max_length 1,024 and 2,048 (the model itself accepts up to 8,192 tokens). On 5 Dec 2026 the laptop shut down twice right after loading that model, so those two rows have no output file and are not used in the report.
- Hit@k is computed with `evaluate.recall_at_k` of commit `8f1a50f`, which at that commit returned Hit@k (the script picks `hit_at_k` on later commits).
- Dev labels are the dataset's original labels, less reliable than the team's gold labels; the final comparison of the reranker on the gold set is in `quality_v2.md` and `quality_v2_full.md`.
