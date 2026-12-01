"""SkillBridge Streamlit interface.

Owner: Frontend / UI Developer
Run: streamlit run app.py
All matching logic lives in src/skillbridge/pipeline.py; this file only shows results.
"""

import json
import re
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))

from skillbridge import explain  # noqa: E402
from skillbridge.pipeline import DEFAULT_METHOD, METHODS, Pipeline, read_cv  # noqa: E402

RESULTS_DIR = ROOT / "results"
DEMO_DIR = ROOT / "data" / "demo"
DEMO_CVS = {
    "Demo CV (English)": "cv_normal_en.txt",
    "Demo CV (Turkish, hard)": "cv_hard_tr.txt",
}

# Display names only. "(default)" is added automatically from DEFAULT_METHOD.
METHOD_LABELS = {
    "tfidf": "TF-IDF (baseline)",
    "bm25": "BM25 (baseline)",
    "dense": "Dense embeddings",
    "hybrid": "Hybrid (BM25 + dense)",
    "hybrid_rerank": "Hybrid + reranker",
    "hybrid_fused": "Fused: BM25 + dense + reranker (RRF)",
}

METHOD_HELP = {
    "hybrid_rerank": "Retrieves 20 candidates, the reranker picks the top 5.",
    "hybrid_fused": "Combines BM25, dense and reranker rankings with RRF.",
}


def method_label(m: str) -> str:
    # A method without a name yet still gets a readable one (hybrid_x -> "Hybrid X").
    label = METHOD_LABELS.get(m) or m.replace("_", " ").title()
    return f"{label} (default)" if m == DEFAULT_METHOD else label


@st.cache_resource(show_spinner="Loading models and indexing jobs...")
def get_pipeline() -> Pipeline:
    return Pipeline()  # loads and indexes jobs once per server


def read_usage():
    """Current explain usage counters, or None if unavailable."""
    try:
        usage = explain.get_usage()
    except Exception:  # noqa: BLE001 - metrics must never break the page
        return None
    return usage if isinstance(usage, dict) else None


def usage_delta(before, after) -> dict:
    if before is None or after is None:
        return {}
    return {
        k: after[k] - before.get(k, 0)
        for k in after
        if isinstance(after[k], (int, float)) and isinstance(before.get(k, 0), (int, float))
    }


def usage_text(delta: dict) -> str:
    """Tokens and cost of one query, from the difference of two get_usage() readings."""
    if not delta:
        return ""
    if "total_tokens" in delta:
        tokens = delta["total_tokens"]
    else:
        tokens = sum(v for k, v in delta.items() if "token" in k)
    cost = next((v for k, v in delta.items() if "cost" in k or "usd" in k), None)
    parts = [f"Tokens: {tokens:,.0f}"]
    if cost is not None:
        parts.append(f"Cost: ${cost:.5f}")
    return " · ".join(parts)


def load_json(name: str):
    try:
        return json.loads((RESULTS_DIR / name).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def pick(row, *names):
    """Value from a dict by key name, ignoring case and punctuation ('Hit@5' == 'hit_5')."""
    if not isinstance(row, dict):
        return row if isinstance(row, (int, float)) else None
    keys = {_norm(k): k for k in row}
    for n in names:
        if _norm(n) in keys:
            return row[keys[_norm(n)]]
    return None


def fmt(v, digits=3, prefix=""):
    return f"{prefix}{v:.{digits}f}" if isinstance(v, (int, float)) else "–"


def cost_line(cost) -> str:
    """One line for the Gemini explanation cost; it does not depend on the ranking method."""
    if not isinstance(cost, dict):
        return ""
    usd = pick(cost, "cost_per_query_usd", "cost_per_query")
    if not isinstance(usd, (int, float)):
        return ""
    details = []
    n_exp = pick(cost, "explanations_per_query")
    if isinstance(n_exp, (int, float)):
        details.append(f"{n_exp:.0f} explanations")
    n_cvs = pick(cost, "n_cvs")
    if isinstance(n_cvs, (int, float)):
        details.append(f"measured on {n_cvs:.0f} CVs")
    extra = f" ({', '.join(details)})" if details else ""
    return f"Gemini explanations: ≈ ${usd:.4f} per query{extra}."


def show_evaluation():
    """Quality table from results/quality.json, cost line from results/cost.json.
    Hidden when the files are missing."""
    quality = load_json("quality.json")
    quality = quality.get("methods", quality) if isinstance(quality, dict) else {}
    rows = []
    for m in METHODS:
        q = quality.get(m)
        if not isinstance(q, dict):
            continue
        rows.append({
            "Method": method_label(m),
            "Recall@5": fmt(pick(q, "recall@5", "recall_at_5")),
            "Recall@10": fmt(pick(q, "recall@10", "recall_at_10")),
            "Hit@5": fmt(pick(q, "hit@5", "hit_at_5")),
            "Hit@10": fmt(pick(q, "hit@10", "hit_at_10")),
            "MRR@10": fmt(pick(q, "mrr@10", "mrr")),
            "Latency (s)": fmt(pick(q, "latency_mean_s", "latency_mean"), 3),
        })
    cost = cost_line(load_json("cost.json"))
    if not rows and not cost:
        return
    with st.expander("Evaluation"):
        if rows:
            st.dataframe(rows, hide_index=True, use_container_width=True)
            st.caption("Latency: mean seconds per query, without explanations.")
        if cost:
            st.markdown(cost.replace("$", "\\$"))
        st.caption("From results/quality.json and results/cost.json (evaluate.py runs).")


def load_demo(filename: str) -> None:
    try:
        st.session_state["cv_text"] = (DEMO_DIR / filename).read_text(encoding="utf-8")
        st.session_state.pop("demo_error", None)
    except OSError:
        st.session_state["demo_error"] = f"Demo file not found: data/demo/{filename}"


st.title("SkillBridge")
st.caption("Explainable CV–job matching")

method = st.sidebar.selectbox(
    "Matching method",
    options=METHODS,
    index=METHODS.index(DEFAULT_METHOD),
    format_func=method_label,
)
st.sidebar.caption(METHOD_HELP.get(method, ""))

uploaded = st.file_uploader("Upload your CV (PDF or text)", type=["pdf", "txt"])

demo_cols = st.columns(len(DEMO_CVS))
for col, (label, filename) in zip(demo_cols, DEMO_CVS.items()):
    col.button(label, on_click=load_demo, args=(filename,), use_container_width=True)
if "demo_error" in st.session_state:
    st.error(st.session_state["demo_error"])

cv_text = st.text_area("...or paste your CV text", height=200, key="cv_text")

if st.button("Find matching jobs"):
    try:
        text = read_cv(uploaded) if uploaded else cv_text
    except ValueError as e:  # scanned or encrypted PDF, etc.
        st.error(str(e))
        st.stop()
    if not text.strip():
        st.warning("Please upload or paste a CV.")
        st.stop()
    try:
        usage_before = read_usage()
        st.session_state["result"] = get_pipeline().match(text, method=method)
        st.session_state["usage"] = usage_delta(usage_before, read_usage())
        st.session_state["used_method"] = method
    except NotImplementedError:
        st.session_state.pop("result", None)
        st.error(f"'{method_label(method)}' is not implemented yet. Pick another method.")

result = st.session_state.get("result")
if result:
    st.caption(f"Method: {method_label(st.session_state['used_method'])}")

    if result.fallbacks:
        st.warning(
            "Some modules are using fallbacks, so these results may not reflect the full pipeline:\n\n"
            + "\n".join(f"- {f}" for f in result.fallbacks)
        )

    for rank, job in enumerate(result.matches, start=1):
        exp = job["explanation"]
        with st.container(border=True):
            st.markdown(f"**#{rank} · {job.get('title', job['id'])}** · score {job['score']:.3f}")
            st.write(job["text"][:500])
            if exp["summary"] or exp["matched"] or exp["missing"]:
                if exp["summary"]:
                    st.write(exp["summary"])
                if exp["matched"]:
                    st.markdown("✅ " + ", ".join(exp["matched"]))
                if exp["missing"]:
                    st.markdown("❌ " + ", ".join(exp["missing"]))
            else:
                st.caption("Explanation unavailable (see the warning above)")

    st.caption(" · ".join(f"{k} {v*1000:.0f} ms" for k, v in result.timings.items()))
    usage = usage_text(st.session_state.get("usage", {}))
    if usage:
        st.caption(usage)

show_evaluation()
