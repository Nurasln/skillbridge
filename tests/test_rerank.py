"""Tests for rerank.py: the 512-token budget, MaxP scoring and the "full" fallback strategy.

No cross-encoder is loaded. The budget test needs only the reranker's tokenizer
(downloaded once from the Hugging Face Hub, then cached) and is skipped if it
cannot be loaded. Run from the repo root with
    python -m pytest tests -q
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from skillbridge import rerank  # noqa: E402

SKILLS = ("Python SQL pandas NumPy scikit-learn Docker Kubernetes AWS Azure Spark Kafka Airflow "
          "Tableau Power BI Excel Git Linux REST GraphQL React TypeScript Java Spring C++ CUDA ")

# CVs of different shapes: headings found, no headings, very long sections, Turkish text.
CVS = {
    "headed, long sections": (
        "Professional Summary " + "Experienced data engineer building reliable pipelines for analytics teams. " * 40
        + "Skills " + SKILLS * 15
        + "Experience Senior Data Engineer at Acme 2018-2024. " + "Built batch and streaming jobs. " * 200
    ),
    "no headings": "I worked on many projects with databases and web services and reports. " * 300,
    "turkish": (
        "Özet Yazılım mühendisliği öğrencisi, veri analizi ve makine öğrenmesiyle ilgileniyor. " * 30
        + "Yetenekler " + SKILLS * 10 + "Deneyim Stajyer, İstanbul. " * 100
    ),
    "skills only, glued words": "SkillsPython,SQL,Docker;Kubernetes/AWS " * 400,
    "short": "Junior Python developer. SQL, pandas.",
}

JOBS = [
    {"id": "long", "text": ("Who We Are: a fast growing company with many offices and values. " * 60
                            + "Requirements: " + SKILLS * 20)},
    {"id": "medium", "text": "Data analyst. Required: SQL, Excel, dashboards, 2 years. " * 40},
    {"id": "short", "text": "Frontend developer, React and TypeScript."},
    {"id": "empty", "text": ""},
]


@pytest.fixture(scope="module")
def tokenizer():
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(rerank.MODEL_NAME)
    except Exception as e:  # offline and not cached
        pytest.skip(f"reranker tokenizer not available: {e}")


@pytest.mark.parametrize("cv_name", sorted(CVS))
def test_no_cv_passage_pair_exceeds_max_length(tokenizer, cv_name):
    pairs, owner = rerank.maxp_pairs(CVS[cv_name], JOBS, tokenizer)
    lengths = [len(tokenizer(cv, passage)["input_ids"]) for cv, passage in pairs]  # incl. special tokens
    assert max(lengths) <= rerank.MAX_LENGTH, f"{cv_name}: longest pair {max(lengths)} tokens"
    assert set(owner) == set(range(len(JOBS))), "every job must get at least one passage"


def test_short_cv_uses_the_exact_token_budget(tokenizer):
    pairs, _ = rerank.maxp_pairs(CVS["headed, long sections"], JOBS[:1], tokenizer)
    assert len(tokenizer.tokenize(pairs[0][0])) <= rerank.CV_TOKENS


def test_passages_cover_the_whole_job(tokenizer):
    text = JOBS[0]["text"]
    passages = rerank._passages(text, tokenizer)
    assert len(passages) > 1
    assert all(len(tokenizer.tokenize(p)) <= rerank.PASSAGE_TOKENS + 1 for p in passages)
    assert passages[-1].split()[-1] == text.split()[-1], "the end of the job (its requirements) must be read"


# --- scoring with a fake model (no download) -------------------------------- #

class WordTokenizer:
    """Whitespace tokenizer with the three methods rerank.py uses."""

    def tokenize(self, s):
        return s.split()

    def __call__(self, s, add_special_tokens=False):
        return {"input_ids": s.split()}

    def decode(self, ids):
        return " ".join(ids)


class FakeModel:
    """Scores a pair 1.0 if the passage mentions 'python', else 0.0; remembers the pairs."""

    tokenizer = WordTokenizer()

    def __init__(self):
        self.pairs = []

    def predict(self, pairs, batch_size=None, show_progress_bar=None):
        self.pairs += list(pairs)
        return [1.0 if "python" in passage.lower() else 0.0 for _, passage in pairs]


@pytest.fixture
def fake_model(monkeypatch):
    model = FakeModel()
    monkeypatch.setattr(rerank, "_model", model)
    return model


def test_maxp_scores_a_job_by_its_best_passage(fake_model, monkeypatch):
    monkeypatch.setattr(rerank, "STRATEGY", "maxp")
    jobs = [
        {"id": "late-python", "text": "company intro " * 400 + "must know Python"},  # Python only in the last passage
        {"id": "no-python", "text": "Java developer. " * 50},
    ]
    out = rerank.rerank("Python developer with SQL.", jobs)
    assert [j["id"] for j in out] == ["late-python", "no-python"]
    assert out[0]["score"] == 1.0 and out[1]["score"] == 0.0
    assert len(fake_model.pairs) > len(jobs), "long jobs are split into several passages"


def test_rerank_keeps_the_contract(fake_model):
    jobs = [{"id": "a", "text": "Java", "title": "A", "score": 9.0},
            {"id": "b", "text": "Python", "score": 1.0}]
    out = rerank.rerank("cv", jobs)
    assert sorted(j["id"] for j in out) == ["a", "b"]
    assert out[0]["id"] == "b" and out[0]["score"] == 1.0   # retrieval score replaced, best first
    assert out[1]["title"] == "A"                           # other job fields kept
    assert rerank.rerank("cv", []) == []


def test_full_strategy_reads_whole_texts(fake_model, monkeypatch):
    monkeypatch.setattr(rerank, "STRATEGY", "full")
    jobs = [{"id": "a", "text": "word " * 1000 + "python"}, {"id": "b", "text": "java"}]
    rerank.rerank("my cv", jobs)
    assert fake_model.pairs == [("my cv", jobs[0]["text"]), ("my cv", "java")]   # one pair per job, no passages
