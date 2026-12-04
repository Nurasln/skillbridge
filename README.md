# SkillBridge: Explainable CV–Job Matching

SWE015 – Introduction to Large Language Models, final project (Topic 10: Semantic Search and Matching).

A student uploads a CV; SkillBridge ranks job postings by fit and explains each match
(matched skills / missing skills).

## Pipeline

1. **CV upload** (Streamlit, PDF, DOCX or text)
2. **Text extraction and cleaning**
3. **Candidate retrieval**: BM25 + dense embeddings (FAISS), top 20
4. **Cross-encoder reranker + rank fusion**: the reranker scores the 20 candidates, then RRF merges the BM25, dense and reranker rankings → top 5 (default method `hybrid_fused`)
5. **LLM explanation**: matched / missing skills
6. **Result screen**: ranked jobs with explanation cards

Methods compared on the same test set: TF-IDF, BM25, dense, hybrid, hybrid + reranker, hybrid_fused (default)
(Hit@5, Hit@10, Recall@5, Recall@10, MRR@10, latency, cost per query).

## Setup

Requires Python 3.11+.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # Windows cmd: copy .env.example .env
```

Put your own Gemini API key in `.env` as `GEMINI_API_KEY=...` (create one at
[Google AI Studio](https://aistudio.google.com/apikey); a Gemini app subscription is not an API key).
Without a key the app still runs and ranks jobs; the explanations stay empty.

The first run downloads the models (all-MiniLM-L6-v2, BAAI/bge-reranker-base) and the datasets
from the Hugging Face Hub, about 1.3 GB, once; later runs use the local cache.

## Run

```bash
streamlit run app.py
```

## Reproduce the results

All numbers in the report come from these commands. `results/README.md` lists every result
file with the commit and device of its run. The quality metrics reproduce exactly on other
machines; latency depends on the device.

```bash
python -m pytest -q                       # unit tests
cd src
python -m skillbridge.pipeline            # quick check: runs all six methods on one sample CV
python -m skillbridge.data report         # writes data/dataset_report.md (datasets, split, gold review, short CV)
python -m skillbridge.evaluate quality --out ../results_check   # 6 methods x 40 gold CVs
python -m skillbridge.evaluate cost --price-in 0.25 --price-out 1.5 --out ../results_check   # needs GEMINI_API_KEY
python -m skillbridge.data gold --sheet <filled workbook>   # data/gold/agreement.md; needs the team's filled review workbook (not in git)
```

## Module contract

Every module passes jobs as `{"id", "text", ...}` dicts; rankers add `"score"`,
`explain` returns `{"matched", "missing", "summary"}`. `pipeline.py` calls the modules in
order and falls back to safe defaults for anything still `NotImplementedError`, so each
member can work on their own file independently. Quick check: `cd src && python -m skillbridge.pipeline`.

## Repository layout

```
app.py                  Streamlit interface (display only)
src/skillbridge/
    pipeline.py         wires all modules together; shared data contract
    data.py             dataset loading, CV text extraction, cleaning
    baselines.py        TF-IDF and BM25 rankers
    retrieval.py        embeddings, FAISS index, dense + hybrid search
    rerank.py           cross-encoder reranker
    explain.py          LLM match explanations
    evaluate.py         Hit@k, Recall@k, MRR, latency, cost
tests/                  unit tests (pytest)
results/                evaluation outputs (quality, cost, pool bias); see results/README.md
data/
    gold/               team gold labels, review key and agreement figures
    demo/               two fictional demo CVs (PDF, DOCX and text)
    dataset_report.md   dataset statistics behind report Section 5
docs/                   related work and report material (architecture diagram)
AGENTS.md               file owners, frozen interfaces, branch/PR workflow
```

Datasets and models are downloaded from the Hugging Face Hub and are not stored in git.

## Team

| Member | Role | Component |
| --- | --- | --- |
| Dilara Gültekin | Team Leader / Project Manager | Pipeline integration, repository, README |
| Arda Kocadoru | Data Engineer | `data.py` |
| Efe Kunttaş | Research & Literature | `baselines.py` |
| Recep Kamil Fırat | Model / Retrieval Engineer | `retrieval.py` |
| Asiye Nur Aslan | AI / LLM Engineer | `rerank.py`, `explain.py` |
| Efe Muhammed Orhan | Evaluation & Testing | `evaluate.py` |
| Eren Acar | Frontend / UI Developer | `app.py` |

## Rules for this repo

**Team and AI agents: read [AGENTS.md](AGENTS.md) first** (who owns which file, frozen interfaces, branch/PR workflow).


- Never commit API keys: keep them in `.env` (already in `.gitignore`).
- No model weights or large data files in git; link to Hugging Face Hub instead.
- Every number in the report must come from our own runs (`results/`, `data/dataset_report.md`, `data/gold/agreement.md`).
