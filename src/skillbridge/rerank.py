"""Cross-encoder reranker.

Owner: AI / LLM Engineer (Asiye Nur Aslan)

Interface agreed with the team (do not change without telling everyone):
    rerank(cv_text, jobs) -> the same jobs, each with a "score", best first.

How it works:
- A bi-encoder (retrieval.py) embeds the CV and each job separately, which is
  fast but coarse. A cross-encoder reads the CV and ONE job together in a single
  pass and outputs a relevance score, so it can compare them word by word.
  It is too slow for all jobs, so it only reorders the top 20 from hybrid_search.
- Model: set by SKILLBRIDGE_RERANK_MODEL (default BAAI/bge-reranker-base).
- Uses the GPU when one is available, otherwise the CPU.
- If the model cannot be loaded (offline demo machine with no cache, typo in
  the model name) we raise NotImplementedError, so the pipeline keeps the
  hybrid order instead of crashing.

Why passages (strategy "maxp", the default):
- The model reads CV + job together in at most 512 tokens, but on the gold set
  the median CV is 1,194 tokens and the median job 472, so the first version
  ("full") saw only the start of both texts and ranked below plain BM25.
- Now the CV is shortened to its summary + skills (data.cv_focus_text, about
  CV_TOKENS tokens), each job is split into overlapping passages of about
  PASSAGE_TOKENS tokens, every (short CV, passage) pair is scored, and a job's
  score is the score of its best passage. This is MaxP from Dai & Callan
  (2019, SIGIR, "Deeper Text Understanding for IR with Contextual Neural
  Language Modeling"). 200 + 250 + special tokens fit in 512, so nothing is cut.
- SKILLBRIDGE_RERANK_STRATEGY=full restores the first version, so the earlier
  "hybrid_rerank" row in the report can be reproduced.
"""

from __future__ import annotations

import os

MODEL_NAME = os.getenv("SKILLBRIDGE_RERANK_MODEL", "BAAI/bge-reranker-base")
MAX_LENGTH = int(os.getenv("SKILLBRIDGE_RERANK_MAX_LENGTH", "512"))  # tokens for CV + job together
STRATEGY = os.getenv("SKILLBRIDGE_RERANK_STRATEGY", "maxp")          # "maxp" or "full"
CV_TOKENS = 200        # summary + skills part of the CV
PASSAGE_TOKENS = 250   # one job passage
PASSAGE_OVERLAP = 50   # tokens shared by neighbouring passages, so a skill list is not cut in two
BATCH_SIZE = 16

_model = None


def _get_model():
    global _model
    if _model is None:
        try:
            from sentence_transformers import CrossEncoder
            _model = CrossEncoder(MODEL_NAME, max_length=MAX_LENGTH)
        except Exception as e:  # offline, no cache, wrong name: keep the retrieval order
            raise NotImplementedError(f"reranker {MODEL_NAME} could not be loaded: {type(e).__name__}: {e}") from e
    return _model


def _passages(text: str, tokenizer) -> list[str]:
    """Split a job into overlapping passages of at most PASSAGE_TOKENS tokens."""
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    if len(ids) <= PASSAGE_TOKENS:
        return [text]
    step = PASSAGE_TOKENS - PASSAGE_OVERLAP
    starts = range(0, len(ids) - PASSAGE_OVERLAP, step)
    return [tokenizer.decode(ids[s:s + PASSAGE_TOKENS]) for s in starts]


def maxp_pairs(cv_text: str, jobs: list[dict], tokenizer) -> tuple[list[tuple[str, str]], list[int]]:
    """(short CV, job passage) pairs to score, and the index of the job each pair belongs to.

    The CV budget is counted with the reranker's own tokenizer (not the
    word-based estimate, which goes over 200 on some CVs).
    """
    from . import data

    short_cv = data.cv_focus_text(cv_text, CV_TOKENS, count_tokens=lambda s: len(tokenizer.tokenize(s)))
    pairs, owner = [], []
    for i, job in enumerate(jobs):
        for passage in _passages(job["text"], tokenizer):
            pairs.append((short_cv, passage))
            owner.append(i)
    return pairs, owner


def _score_maxp(model, cv_text: str, jobs: list[dict]) -> list[float]:
    pairs, owner = maxp_pairs(cv_text, jobs, model.tokenizer)
    scores = model.predict(pairs, batch_size=BATCH_SIZE, show_progress_bar=False)
    best = [float("-inf")] * len(jobs)
    for i, s in zip(owner, scores):
        best[i] = max(best[i], float(s))
    return best


def rerank(cv_text: str, jobs: list[dict]) -> list[dict]:
    """jobs: [{"id": ..., "text": ...}] -> same list with "score" added, sorted best first.

    The incoming "score" (from retrieval) is replaced by the cross-encoder score.
    """
    if not jobs:
        return []
    model = _get_model()
    if STRATEGY == "full":
        pairs = [(cv_text, job["text"]) for job in jobs]
        scores = [float(s) for s in model.predict(pairs, batch_size=BATCH_SIZE, show_progress_bar=False)]
    else:
        scores = _score_maxp(model, cv_text, jobs)
    scored = [{**job, "score": s} for job, s in zip(jobs, scores)]
    return sorted(scored, key=lambda job: job["score"], reverse=True)
