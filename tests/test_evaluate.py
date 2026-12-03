"""Tests for evaluate.py: metrics, the quality/cost runners (with a fake pipeline) and outputs.

No model, dataset or API is needed: run from the repo root with
    python -m pytest tests -q
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from skillbridge import evaluate as ev  # noqa: E402


# --- metrics --------------------------------------------------------------- #

def test_hit_at_k():
    assert ev.hit_at_k(["a", "b", "c"], {"c"}, 3) == 1.0
    assert ev.hit_at_k(["a", "b", "c"], {"c"}, 2) == 0.0
    assert ev.hit_at_k([], {"a"}, 5) == 0.0


def test_recall_at_k_is_share_of_relevant_found():
    assert ev.recall_at_k(["a", "b", "c", "d"], {"a", "c", "x", "y"}, 3) == 0.5
    assert ev.recall_at_k(["a", "b"], {"a"}, 2) == 1.0
    assert ev.recall_at_k(["a", "b"], set(), 2) == 0.0
    # hit and recall differ when a CV has several Good Fit jobs
    assert ev.hit_at_k(["a"], {"a", "b"}, 5) == 1.0 and ev.recall_at_k(["a"], {"a", "b"}, 5) == 0.5


def test_reciprocal_rank():
    assert ev.reciprocal_rank(["a", "b", "c"], {"b", "c"}) == 0.5
    assert ev.reciprocal_rank(["a"], {"x"}) == 0.0


def test_first_relevant_rank():
    assert ev.first_relevant_rank(["a", "b"], {"b"}) == 2
    assert ev.first_relevant_rank(["a", "b"], {"z"}) is None


def test_cost_per_query_formula():
    per_call = {"prompt_tokens": 1000, "output_tokens": 100, "thinking_tokens": 50}
    # 5 x (1000 x 0.10 + 150 x 0.40) / 1e6
    assert ev.cost_per_query(per_call, 0.10, 0.40) == pytest.approx(5 * (100 + 60) / 1e6)


# --- runners with a fake pipeline ----------------------------------------- #

class FakePipeline:
    """Returns a fixed ranking per method and counts calls."""

    def __init__(self, rankings, fallbacks=()):
        self.rankings = rankings
        self.fallbacks_to_return = list(fallbacks)
        self.calls = []

    def match(self, cv_text, final_k=5, *, method="hybrid_rerank", with_explanations=True, strict=False):
        self.calls.append((cv_text, method, with_explanations, strict))
        ids = self.rankings[method][:final_k]
        matches = [{"id": i, "score": 1.0,
                    "explanation": {"matched": [], "missing": [], "summary": "s" if with_explanations else ""}}
                   for i in ids]
        return SimpleNamespace(matches=matches, timings={"total": 0.1, "explain": 0.05},
                               fallbacks=list(self.fallbacks_to_return))


QUERIES = [
    {"id": "cv1", "text": "cv one", "relevant": ["j1"], "partial": []},
    {"id": "cv2", "text": "cv two", "relevant": ["j9", "j20"], "partial": []},
]


def test_run_quality_counts_and_warmup():
    pipe = FakePipeline({"tfidf": [f"j{i}" for i in range(1, 11)]})
    res = ev.run_quality(pipe, QUERIES, methods=("tfidf",))
    s = res["tfidf"]["summary"]
    # cv1: j1 at rank 1 -> hit5 1, rr 1; cv2: j9 at rank 9 -> hit5 0, hit10 1, rr 1/9
    assert s["n_cvs"] == 2
    assert s["hit@5"] == 0.5
    assert s["hit@10"] == 1.0
    assert s["mrr@10"] == pytest.approx((1 + 1 / 9) / 2)
    # cv1: 1/1 found in top 5; cv2: j9 found in top 10 but j20 never -> 1/2
    assert s["recall@5"] == 0.5
    assert s["recall@10"] == pytest.approx((1 + 0.5) / 2)
    assert len(pipe.calls) == 3                      # 1 warm-up + 2 counted
    assert all(not c[2] and c[3] for c in pipe.calls)  # no explanations, strict mode


def test_run_cost_stops_after_repeated_explain_failures(monkeypatch):
    from skillbridge import explain
    monkeypatch.setattr(explain, "reset_usage", lambda: None)
    pipe = FakePipeline({"hybrid_rerank": ["j1"] * 5}, fallbacks=["explain.explain -> empty (quota)"])
    with pytest.raises(RuntimeError):
        ev.run_cost(pipe, QUERIES, pause_s=0, warmup=False, sleep=lambda s: None, tries=3)
    assert len(pipe.calls) == 3          # same CV tried 3 times, then stop


def test_run_cost_retries_a_failed_cv(monkeypatch):
    from skillbridge import explain
    monkeypatch.setattr(explain, "reset_usage", lambda: None)
    monkeypatch.setattr(explain, "get_usage", lambda: {"per_call": {}})
    pipe = FakePipeline({"hybrid_rerank": ["j1"] * 5})
    original = pipe.match
    state = {"n": 0}

    def flaky(*a, **kw):             # first call fails (503/504), later calls succeed
        r = original(*a, **kw)
        state["n"] += 1
        if state["n"] == 1:
            r.fallbacks = ["explain.explain -> empty (504)"]
        return r
    pipe.match = flaky
    waits = []
    res = ev.run_cost(pipe, QUERIES, pause_s=1, warmup=False, sleep=waits.append, fail_wait_s=60)
    assert [r["attempts"] for r in res["rows"]] == [2, 1]
    assert waits == [60, 1]           # wait after the failure, pause between CVs
    assert len(res["usage"]["failed_attempts"]) == 1


def test_run_cost_pauses_between_cvs(monkeypatch):
    from skillbridge import explain
    usage = {"model": "m", "calls": 10, "retried": 0, "per_call": {"prompt_tokens": 1.0}}
    monkeypatch.setattr(explain, "reset_usage", lambda: None)
    monkeypatch.setattr(explain, "get_usage", lambda: usage)
    pauses = []
    pipe = FakePipeline({"hybrid_rerank": ["j1"] * 5})
    res = ev.run_cost(pipe, QUERIES, pause_s=7, warmup=True, sleep=pauses.append)
    assert pauses == [7, 7]          # after warm-up and between the two CVs, not after the last
    assert res["usage"] is usage
    assert len(res["rows"]) == 2


def test_write_quality_files(tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "device_info", lambda: {"machine": "test", "torch_device": "cpu"})
    pipe = FakePipeline({"bm25": [f"j{i}" for i in range(1, 11)]})
    ev.write_quality(ev.run_quality(pipe, QUERIES, methods=("bm25",)), tmp_path)
    data = json.loads((tmp_path / "quality.json").read_text())
    assert "recall@5" in data["methods"]["bm25"]
    assert data["methods"]["bm25"]["n_cvs"] == 2
    assert "| bm25 |" in (tmp_path / "quality.md").read_text()
    assert (tmp_path / "quality_per_cv.csv").read_text().count("\n") == 3


def test_tag_keeps_earlier_run(tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "device_info", lambda: {"machine": "test", "torch_device": "cpu"})
    pipe = FakePipeline({"bm25": [f"j{i}" for i in range(1, 11)]})
    res = ev.run_quality(pipe, QUERIES, methods=("bm25",))
    ev.write_quality(res, tmp_path)
    ev.write_quality(res, tmp_path, tag="v2")
    assert (tmp_path / "quality.md").exists() and (tmp_path / "quality_v2.md").exists()
    assert (tmp_path / "quality_v2_per_cv.csv").exists()


def test_rescore_reproduces_the_run_from_its_csv(tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "device_info", lambda: {"machine": "test", "torch_device": "cpu"})
    pipe = FakePipeline({"bm25": [f"j{i}" for i in range(1, 11)],
                         "tfidf": [f"j{i}" for i in range(20, 10, -1)]})
    res = ev.run_quality(pipe, QUERIES, methods=("bm25", "tfidf"))
    ev.write_quality(res, tmp_path)
    again = ev.rescore(tmp_path / "quality_per_cv.csv", QUERIES)
    for m in ("bm25", "tfidf"):
        assert again[m]["summary"] == pytest.approx(res[m]["summary"])


def test_run_cost_uses_the_given_method(monkeypatch):
    from skillbridge import explain
    monkeypatch.setattr(explain, "reset_usage", lambda: None)
    monkeypatch.setattr(explain, "get_usage", lambda: {"per_call": {}})
    pipe = FakePipeline({"hybrid_fused": ["j1"] * 5})
    res = ev.run_cost(pipe, QUERIES, pause_s=0, warmup=True, sleep=lambda s: None, method="hybrid_fused")
    assert {c[1] for c in pipe.calls} == {"hybrid_fused"}
    assert res["method"] == "hybrid_fused"


def test_unjudged_at_k():
    assert ev.unjudged_at_k(["a", "b", "c", "d"], {"a", "c"}, 4) == 0.5
    assert ev.unjudged_at_k(["a", "x"], {"a"}, 1) == 0.0
    assert ev.unjudged_at_k([], {"a"}, 5) == 0.0


def test_pool_bias_from_saved_rankings(tmp_path):
    labels = tmp_path / "gold.csv"
    labels.write_text("cv_id,job_id,judgement\ncv1,j1,Good Fit\ncv1,j2,No Fit\n"
                      "cv2,j3,Good Fit\n")
    per_cv = tmp_path / "per_cv.csv"
    per_cv.write_text("method,cv_id,top10\nbm25,cv1,j1 j2 j9 j8 j7\nbm25,cv2,j3 j1 j9 j8 j7\n")
    res = ev.pool_bias(per_cv, labels, ks=(1, 5))
    assert res["bm25"]["n_cvs"] == 2
    assert res["bm25"]["unjudged@1"] == 0.0
    assert res["bm25"]["unjudged@5"] == pytest.approx((3 / 5 + 4 / 5) / 2)
