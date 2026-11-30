"""Sentence embeddings, FAISS index, dense and hybrid search.

Owner: Model / Retrieval Engineer (Recep Kamil Fırat)

Interface (same shape as baselines.py):
    build_index(jobs)                         -> index
    dense_search(cv_text, index, k)           -> top-k jobs, each with "score"
    hybrid_search(cv_text, jobs, index, k)    -> top-k jobs, each with "score"

Design:
- Model: sentence-transformers/all-MiniLM-L6-v2 (open source, 384-dim, runs on CPU).
  Override with the SKILLBRIDGE_EMBED_MODEL environment variable.
- Embeddings are L2-normalized, so FAISS inner product == cosine similarity.
- CVs and job posts are long; the model reads at most 256 tokens. Each text is
  split into overlapping whole-word windows sized with the model's own tokenizer
  (<= 254 tokens + [CLS]/[SEP], ~50 tokens overlap), embedded, and mean-pooled into
  one vector. No window is cut by the model (checked: 0 of 483 on eval jobs + gold CVs).
- BM25 uses the bm25 baseline's tokenizer (baselines._tokens), so the BM25 inside
  hybrid is exactly the bm25 baseline (same ranking and scores on all 49 gold CVs).
- Before this fix (commit 3facf34 results): windows were 180 words, 131/499 exceeded
  256 tokens, and BM25 kept stop words. Those rows stay in the report as "before".
- Hybrid = Reciprocal Rank Fusion (Cormack et al., 2009) of BM25 and dense ranks.
  RRF uses only ranks, so the two very different score scales need no tuning.
- rrf_fuse() and bm25_search() are public so pipeline's "hybrid_fused" can fuse
  BM25, dense and reranker ranks over the same candidates with the same formula.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np

MODEL_NAME = os.getenv("SKILLBRIDGE_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
CHUNK_TOKENS = 254     # model limit 256 minus [CLS] and [SEP]
CHUNK_OVERLAP_TOKENS = 50
RRF_K = 60             # standard constant from Cormack et al. (2009)

_model = None


def _get_model():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def _chunks(text: str) -> list[str]:
    """Whole-word windows of at most CHUNK_TOKENS model tokens, overlapping ~CHUNK_OVERLAP_TOKENS.

    Word sizes come from the model's own tokenizer (it splits on whitespace first, so
    per-word counts add up exactly). A single word longer than the limit is its own window.
    """
    words = text.split()
    if not words:
        return [" "]
    sizes = [len(ids) for ids in _get_model().tokenizer(words, add_special_tokens=False)["input_ids"]]
    out, start = [], 0
    while True:
        end, used = start, 0
        while end < len(words) and (end == start or used + sizes[end] <= CHUNK_TOKENS):
            used += sizes[end]
            end += 1
        out.append(" ".join(words[start:end]))
        if end == len(words):
            return out
        back, nxt = 0, end
        while nxt - 1 > start + 1 and back + sizes[nxt - 1] <= CHUNK_OVERLAP_TOKENS:
            nxt -= 1
            back += sizes[nxt]
        start = nxt


def embed(texts: list[str], batch_size: int = 64) -> np.ndarray:
    """One L2-normalized vector per text (mean of its chunk vectors)."""
    pieces, owner = [], []
    for i, t in enumerate(texts):
        for c in _chunks(t):
            pieces.append(c)
            owner.append(i)
    vecs = _get_model().encode(pieces, batch_size=batch_size, normalize_embeddings=True,
                               convert_to_numpy=True, show_progress_bar=len(pieces) > 500)
    out = np.zeros((len(texts), vecs.shape[1]), dtype="float32")
    np.add.at(out, np.array(owner), vecs)
    out /= np.linalg.norm(out, axis=1, keepdims=True).clip(min=1e-12)
    return out


@dataclass
class JobIndex:
    jobs: list[dict]
    faiss_index: object
    bm25: object = field(default=None)


def _tokens(text: str) -> list[str]:
    """The bm25 baseline's tokenizer, so hybrid fuses the same BM25 the report measures."""
    from .baselines import _tokens as baseline_tokens
    return baseline_tokens(text)


def build_index(jobs: list[dict]) -> JobIndex:
    """Embed every job posting once and return a searchable index."""
    import faiss
    from rank_bm25 import BM25Okapi

    vecs = embed([j["text"] for j in jobs])
    index = faiss.IndexFlatIP(vecs.shape[1])   # exact search; pool is ~1k jobs
    index.add(vecs)
    return JobIndex(jobs=jobs, faiss_index=index, bm25=BM25Okapi([_tokens(j["text"]) for j in jobs]))


def dense_search(cv_text: str, index: JobIndex, k: int = 20) -> list[dict]:
    """Return the top-k jobs by embedding similarity, each with a "score"."""
    q = embed([cv_text])
    k = min(k, len(index.jobs))
    scores, ids = index.faiss_index.search(q, k)
    return [{**index.jobs[i], "score": float(s)} for s, i in zip(scores[0], ids[0]) if i >= 0]


def rrf_fuse(rankings: list[list[dict]], k: int | None = None) -> list[dict]:
    """Reciprocal Rank Fusion of several ranked job lists (best first).

    Each list only contributes ranks, never scores, so lists with different score
    scales (BM25, cosine, cross-encoder logits) can be fused without tuning.
    A job missing from a list simply gets nothing from that list.
    Returns the union of jobs with "score" = fused RRF score, best first; ties
    keep the order of first appearance, so the result is deterministic.
    """
    fused: dict[str, float] = {}
    first: dict[str, dict] = {}
    for ranking in rankings:
        for rank, job in enumerate(ranking, start=1):
            fused[job["id"]] = fused.get(job["id"], 0.0) + 1.0 / (RRF_K + rank)
            first.setdefault(job["id"], job)
    best = sorted(fused, key=lambda i: fused[i], reverse=True)
    if k is not None:
        best = best[:k]
    return [{**first[i], "score": fused[i]} for i in best]


def bm25_search(cv_text: str, index: JobIndex, k: int = 20) -> list[dict]:
    """Top-k jobs by BM25 over the same index (score = raw BM25)."""
    scores = index.bm25.get_scores(_tokens(cv_text))
    order = np.argsort(-scores, kind="stable")[:min(k, len(index.jobs))]
    return [{**index.jobs[int(p)], "score": float(scores[p])} for p in order]


def hybrid_search(cv_text: str, jobs: list[dict], index: JobIndex, k: int = 20) -> list[dict]:
    """Combine BM25 and dense results into one top-k list (Reciprocal Rank Fusion)."""
    depth = min(len(jobs), max(k * 5, 100))
    return rrf_fuse([dense_search(cv_text, index, depth), bm25_search(cv_text, index, depth)], k)


if __name__ == "__main__":
    demo = [
        {"id": "j1", "text": "Junior Python developer. Pandas, SQL, REST APIs."},
        {"id": "j2", "text": "Data analyst intern. Excel, SQL, dashboards, Power BI."},
        {"id": "j3", "text": "Frontend developer. React, TypeScript, CSS."},
        {"id": "j4", "text": "Registered nurse for an intensive care unit."},
    ]
    idx = build_index(demo)
    cv = "Computer engineering student. Built web scrapers in Python, analysed data with pandas, wrote SQL queries."
    for name, res in [("dense", dense_search(cv, idx, 4)), ("hybrid", hybrid_search(cv, demo, idx, 4))]:
        print(name, [(r["id"], round(r["score"], 3)) for r in res])
