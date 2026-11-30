"""SkillBridge Streamlit interface.

Owner: Frontend / UI Developer
Run: streamlit run app.py
All matching logic lives in src/skillbridge/pipeline.py; this file only shows results.
"""

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))

from skillbridge.pipeline import DEFAULT_METHOD, METHODS, Pipeline, read_cv  # noqa: E402

METHOD_LABELS = {
    "tfidf": "TF-IDF (baseline)",
    "bm25": "BM25 (baseline)",
    "dense": "Dense embeddings",
    "hybrid": "Hybrid (BM25 + dense)",
    "hybrid_rerank": "Hybrid + reranker (default)",
}


@st.cache_resource
def get_pipeline() -> Pipeline:
    return Pipeline()  # loads and indexes jobs once per server


st.title("SkillBridge")
st.caption("Explainable CV–job matching")

method = st.sidebar.selectbox(
    "Matching method",
    options=METHODS,
    index=METHODS.index(DEFAULT_METHOD),
    format_func=lambda m: METHOD_LABELS.get(m, m),
)

uploaded = st.file_uploader("Upload your CV (PDF or text)", type=["pdf", "txt"])
cv_text = st.text_area("...or paste your CV text", height=200)

if st.button("Find matching jobs"):
    text = read_cv(uploaded) if uploaded else cv_text
    if not text.strip():
        st.warning("Please upload or paste a CV.")
        st.stop()
    try:
        st.session_state["result"] = get_pipeline().match(text, method=method)
        st.session_state["used_method"] = method
    except NotImplementedError:
        st.session_state.pop("result", None)
        st.error(f"'{METHOD_LABELS.get(method, method)}' is not implemented yet. Pick another method.")

result = st.session_state.get("result")
if result:
    st.caption(f"Method: {METHOD_LABELS.get(st.session_state['used_method'])}")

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
            st.write(exp["summary"])
            if exp["matched"]:
                st.markdown("✅ " + ", ".join(exp["matched"]))
            if exp["missing"]:
                st.markdown("❌ " + ", ".join(exp["missing"]))
    st.caption(" · ".join(f"{k} {v*1000:.0f} ms" for k, v in result.timings.items()))