"""SkillBridge Streamlit interface.

Owner: Frontend / UI Developer
Run: streamlit run app.py
All matching logic lives in src/skillbridge/pipeline.py; this file only shows results.
"""

import html
import json
import re
from collections import Counter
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
    "English demo": "cv_normal_en.txt",
    "Turkish demo (hard)": "cv_hard_tr.txt",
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
        st.info("No evaluation results yet. Run evaluate.py to create "
                "results/quality.json and results/cost.json.")
        return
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


# ---------------------------------------------------------------- presentation
# Everything below only changes how results look; the calls into the pipeline
# (get_pipeline().match, read_cv, explain.get_usage) are the same as before.

CSS = """
<style>
.block-container {padding-top: 2rem; max-width: 1200px;}
.sb-hero {padding: 1.4rem 1.6rem; border-radius: 14px; margin-bottom: 1.2rem;
          background: linear-gradient(120deg, #1e3a8a 0%, #4338ca 55%, #6d28d9 100%);
          color: #fff;}
.sb-hero h1 {color: #fff; margin: 0; padding: 0; font-size: 2.1rem; letter-spacing: -0.5px;}
.sb-hero p {margin: .35rem 0 0; opacity: .85; font-size: 1rem;}
.sb-step {font-size: .78rem; font-weight: 700; letter-spacing: .08em; text-transform: uppercase;
          opacity: .6; margin: .2rem 0 .4rem;}
.sb-card-head {display: flex; align-items: center; gap: .75rem; margin-bottom: .35rem;}
.sb-rank {flex: 0 0 auto; width: 2.1rem; height: 2.1rem; border-radius: 50%;
          display: flex; align-items: center; justify-content: center;
          font-weight: 700; background: #4338ca; color: #fff;}
.sb-rank.top {background: linear-gradient(135deg, #f59e0b, #d97706);}
.sb-title {font-size: 1.12rem; font-weight: 650; line-height: 1.25;}
.sb-company {font-size: .85rem; opacity: .65;}
.sb-bar {height: 8px; border-radius: 6px; background: rgba(128,128,128,.18); overflow: hidden;}
.sb-bar > div {height: 100%; border-radius: 6px; background: linear-gradient(90deg, #6366f1, #22c55e);}
.sb-barlabel {display: flex; justify-content: space-between; font-size: .78rem;
              opacity: .7; margin: .15rem 0 .6rem;}
.sb-summary {margin: .2rem 0 .7rem; line-height: 1.5;}
.sb-label {font-size: .78rem; font-weight: 700; opacity: .7; margin: .3rem 0 .25rem;}
.sb-chip {display: inline-block; padding: .18rem .6rem; margin: 0 .3rem .35rem 0;
          border-radius: 999px; font-size: .82rem; font-weight: 500;}
.sb-chip.ok {background: rgba(34,197,94,.14); color: #15803d; border: 1px solid rgba(34,197,94,.35);}
.sb-chip.miss {background: rgba(239,68,68,.10); color: #b91c1c; border: 1px solid rgba(239,68,68,.30);}
.sb-none {font-size: .82rem; opacity: .55;}
button[kind="primary"] {background: #4338ca; border-color: #4338ca;}
button[kind="primary"]:hover {background: #3730a3; border-color: #3730a3;}
.sb-source {font-size: .85rem; padding: .5rem .75rem; margin: .3rem 0 .5rem;
             border-left: 3px solid #4338ca; background: rgba(67,56,202,.07); border-radius: 4px;}
/* active tab in the theme colour (selectors for old and new Streamlit tab markup) */
.stTabs [data-baseweb="tab-highlight"], .stTabs .react-aria-SelectionIndicator {background-color: #4338ca !important;}
.stTabs [aria-selected="true"], .stTabs [aria-selected="true"] p {color: #4338ca;}
.sb-gap {padding: .8rem 1rem; border-radius: 12px; margin: .4rem 0 1rem;
          border: 1px solid rgba(128,128,128,.22);}
.sb-count {font-size: .72rem; font-weight: 700; opacity: .75; margin-left: .3rem;}
.sb-row {display: flex; align-items: center; gap: .6rem; padding: .5rem .2rem;
         border-bottom: 1px solid rgba(128,128,128,.15);}
.sb-row:last-child {border-bottom: none;}
.sb-mini {flex: 0 0 auto; width: 1.6rem; height: 1.6rem; border-radius: 50%; font-size: .8rem;
          display: flex; align-items: center; justify-content: center; font-weight: 700;
          background: rgba(67,56,202,.12); color: #4338ca;}
.sb-row-title {flex: 1 1 auto; line-height: 1.25;}
.sb-move {flex: 0 0 auto; font-size: .75rem; font-weight: 700; padding: .1rem .45rem; border-radius: 6px;}
.sb-move.up {color: #15803d; background: rgba(34,197,94,.14);}
.sb-move.down {color: #b91c1c; background: rgba(239,68,68,.10);}
.sb-move.same {opacity: .55;}
.sb-move.new {color: #92400e; background: rgba(245,158,11,.18);}
.sb-empty {text-align: center; padding: 3rem 1rem; opacity: .6;
           border: 2px dashed rgba(128,128,128,.3); border-radius: 14px;}
</style>
"""


def esc(s) -> str:
    """LLM output and job text go into HTML, so always escape them."""
    return html.escape(str(s))


def chips(items, kind: str) -> str:
    if not items:
        return '<span class="sb-none">none</span>'
    return "".join(f'<span class="sb-chip {kind}">{esc(i)}</span>' for i in items)


def relative_fit(scores: list[float]) -> list[float]:
    """Bar width per match, relative to the shown matches (0.35 .. 1.0).
    Raw scores are not comparable across methods (RRF, cosine, cross-encoder
    logits), so the bar only shows the order and gaps within one result list."""
    if not scores:
        return []
    hi, lo = max(scores), min(scores)
    if hi == lo:
        return [1.0] * len(scores)
    return [0.35 + 0.65 * (s - lo) / (hi - lo) for s in scores]


def render_match(rank: int, job: dict, fit: float) -> None:
    exp = job.get("explanation") or {}
    matched, missing = exp.get("matched") or [], exp.get("missing") or []
    summary = exp.get("summary") or ""
    title = job.get("title") or job.get("id", "Job")
    company = job.get("company")
    score = job.get("score")

    rank_cls = "sb-rank top" if rank == 1 else "sb-rank"
    head = (f'<div class="sb-card-head"><div class="{rank_cls}">{rank}</div>'
            f'<div><div class="sb-title">{esc(title)}</div>')
    if company:
        head += f'<div class="sb-company">{esc(company)}</div>'
    head += "</div></div>"
    if isinstance(score, (int, float)):
        head += (f'<div class="sb-bar"><div style="width:{fit * 100:.0f}%"></div></div>'
                 f'<div class="sb-barlabel"><span>Relative fit</span>'
                 f'<span>score {score:.3f}</span></div>')

    with st.container(border=True):
        st.markdown(head, unsafe_allow_html=True)
        if summary or matched or missing:
            if summary:
                st.markdown(f'<div class="sb-summary">{esc(summary)}</div>', unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            c1.markdown(f'<div class="sb-label">✓ MATCHED SKILLS ({len(matched)})</div>'
                        + chips(matched, "ok"), unsafe_allow_html=True)
            c2.markdown(f'<div class="sb-label">✗ MISSING SKILLS ({len(missing)})</div>'
                        + chips(missing, "miss"), unsafe_allow_html=True)
        else:
            st.caption("Explanation unavailable (see the warning above)")
        with st.expander("Job posting"):
            st.write(job.get("text", ""))


MIN_CV_WORDS = 50  # below this the extraction probably failed (scanned PDF, image-only CV)


def word_count(text: str) -> int:
    return len(text.split())


def extracted_upload(uploaded) -> tuple[str, str | None]:
    """(text, error) for the uploaded file, extracted once per file.
    Streamlit reruns the script on every click; the cache keeps a large PDF from
    being parsed again each time."""
    key = (uploaded.name, uploaded.size, getattr(uploaded, "file_id", None))
    cached = st.session_state.get("upload_cache")
    if cached and cached[0] == key:
        return cached[1], cached[2]
    try:
        text, error = read_cv(uploaded), None
    except ValueError as e:  # scanned or encrypted PDF, unsupported file, etc.
        text, error = "", str(e)
    st.session_state["upload_cache"] = (key, text, error)
    return text, error


def show_cv_preview(text: str, source: str) -> None:
    """What the pipeline will actually read, so a bad extraction is visible before matching."""
    words = word_count(text)
    st.markdown(f'<div class="sb-source">Using <b>{esc(source)}</b> · '
                f'{words:,} words · {len(text):,} characters</div>', unsafe_allow_html=True)
    if 0 < words < MIN_CV_WORDS:
        st.warning(f"Only {words} words were found. If this is a scanned PDF, "
                   "paste the CV text instead.")
    with st.expander("Preview extracted text"):
        with st.container(height=280):  # scrolls instead of pushing the page down
            st.text(text[:6000] + ("\n\n[...]" if len(text) > 6000 else ""))


def total_time(timings: dict) -> float | None:
    """Wall time of one match(). pipeline adds a "total" entry next to the steps;
    summing every entry would count the steps twice."""
    if not timings:
        return None
    return timings.get("total", sum(timings.values()))


def skill_counts(matches: list[dict], key: str) -> list[tuple[str, int]]:
    """How many of the shown jobs list each skill under explanation[key].
    Case and spacing are ignored ('sql', 'SQL ' -> one skill); the first spelling is shown."""
    counts, shown = Counter(), {}
    for job in matches:
        seen = set()
        for skill in (job.get("explanation") or {}).get(key) or []:
            k = " ".join(str(skill).lower().split())
            if k and k not in seen:  # count a job once even if the LLM repeats a skill
                seen.add(k)
                counts[k] += 1
                shown.setdefault(k, str(skill).strip())
    return [(shown[k], n) for k, n in counts.most_common()]


def counted_chips(items: list[tuple[str, int]], kind: str, total: int, limit: int = 8) -> str:
    if not items:
        return '<span class="sb-none">none</span>'
    return "".join(f'<span class="sb-chip {kind}">{esc(name)}'
                   f'<span class="sb-count">{n}/{total}</span></span>'
                   for name, n in items[:limit])


def show_skill_gap(matches: list[dict]) -> None:
    """Skills summed over the top matches: what to learn next, and the strengths to stress."""
    missing = skill_counts(matches, "missing")
    matched = skill_counts(matches, "matched")
    if not missing and not matched:
        return
    n = len(matches)
    st.markdown(
        '<div class="sb-gap">'
        f'<div class="sb-label">📚 SKILLS TO LEARN NEXT · missing in how many of your top {n} jobs</div>'
        + counted_chips(missing, "miss", n)
        + '<div class="sb-label" style="margin-top:.6rem">💪 YOUR STRONGEST SKILLS · '
        "matched in how many jobs</div>"
        + counted_chips(matched, "ok", n)
        + "</div>",
        unsafe_allow_html=True,
    )


def move_badge(job_id, rank: int, other_ranks: dict) -> str:
    """Rank change of a job compared with the other method's list."""
    if job_id not in other_ranks:
        return '<span class="sb-move new">NEW</span>'
    d = other_ranks[job_id] - rank
    if d > 0:
        return f'<span class="sb-move up">▲ {d}</span>'
    if d < 0:
        return f'<span class="sb-move down">▼ {-d}</span>'
    return '<span class="sb-move same">=</span>'


def ranked_list(matches: list[dict], other_ranks: dict | None = None) -> str:
    rows = []
    for rank, job in enumerate(matches, start=1):
        title = esc(job.get("title") or job.get("id", "Job"))
        company = job.get("company")
        sub = f'<div class="sb-company">{esc(company)}</div>' if company else ""
        badge = move_badge(job.get("id"), rank, other_ranks) if other_ranks is not None else ""
        rows.append(f'<div class="sb-row"><div class="sb-mini">{rank}</div>'
                    f'<div class="sb-row-title">{title}{sub}</div>{badge}</div>')
    return "".join(rows) or '<span class="sb-none">no results</span>'


def run_method(text: str, m: str) -> dict:
    """One ranking without LLM explanations (fast and free). Never raises."""
    try:
        r = get_pipeline().match(text, method=m, with_explanations=False)
    except NotImplementedError:
        return {"error": f"'{method_label(m)}' is not implemented yet."}
    return {"matches": r.matches, "time": total_time(r.timings), "fallbacks": r.fallbacks}


def show_compare(text: str) -> None:
    st.subheader("Compare two methods on your CV")
    st.caption("Ranks only, without LLM explanations, so it is fast and costs nothing. "
               "Badges on the right show how each job moved compared with method A.")
    if not text.strip():
        st.info("Add a CV in the 🎯 Match tab first (upload, paste or a demo).")
        return

    default_a = "bm25" if "bm25" in METHODS else METHODS[0]
    c1, c2 = st.columns(2)
    m_a = c1.selectbox("Method A", METHODS, index=METHODS.index(default_a),
                       format_func=method_label, key="cmp_a")
    m_b = c2.selectbox("Method B", METHODS, index=METHODS.index(DEFAULT_METHOD),
                       format_func=method_label, key="cmp_b")
    if st.button("Compare", type="primary", disabled=(m_a == m_b)):
        with st.spinner("Ranking with both methods..."):
            st.session_state["compare"] = {"a": m_a, "b": m_b, "text": text,
                                           "ra": run_method(text, m_a), "rb": run_method(text, m_b)}
    if m_a == m_b:
        st.caption("Pick two different methods.")

    cmp = st.session_state.get("compare")
    if not cmp:
        return
    if cmp["text"] != text:
        st.caption("⚠️ The CV changed since this comparison; press Compare again.")
    ra, rb = cmp["ra"], cmp["rb"]
    ranks_a = {j.get("id"): i for i, j in enumerate(ra.get("matches", []), start=1)}
    ranks_b = {j.get("id"): i for i, j in enumerate(rb.get("matches", []), start=1)}
    if "matches" in ra and "matches" in rb:
        common = len(set(ranks_a) & set(ranks_b))
        k = max(len(ranks_a), len(ranks_b))
        st.markdown(f"**{common} of {k}** jobs appear in both top lists.")

    for col, label, m, r, other in ((c1, "A", cmp["a"], ra, None), (c2, "B", cmp["b"], rb, ranks_a)):
        with col:
            with st.container(border=True):
                st.markdown(f"**{label} · {esc(method_label(m))}**")
                if "error" in r:
                    st.error(r["error"])
                    continue
                st.markdown(ranked_list(r["matches"], other), unsafe_allow_html=True)
                if r["time"] is not None:
                    st.caption(f"{r['time']*1000:.0f} ms")
                if r["fallbacks"]:
                    st.warning("Fallbacks: " + "; ".join(r["fallbacks"]))


# ---------------------------------------------------------------- page
st.set_page_config(page_title="SkillBridge", page_icon="🎯", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)
st.markdown(
    '<div class="sb-hero"><h1>🎯 SkillBridge</h1>'
    "<p>Upload your CV, get the best-fitting job postings, and see exactly which "
    "skills match and which are missing.</p></div>",
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Settings")
    method = st.selectbox(
        "Matching method",
        options=METHODS,
        index=METHODS.index(DEFAULT_METHOD),
        format_func=method_label,
    )
    st.caption(METHOD_HELP.get(method, ""))
    st.divider()
    st.caption("SWE015 · Topic 10: Semantic Search and Matching")

tab_match, tab_compare, tab_eval, tab_about = st.tabs(
    ["🎯 Match", "⚖️ Compare", "📊 Evaluation", "ℹ️ How it works"]
)

with tab_match:
    left, right = st.columns([2, 3], gap="large")

    with left:
        st.markdown('<div class="sb-step">1 · Your CV</div>', unsafe_allow_html=True)
        uploaded = st.file_uploader("Upload your CV (PDF, DOCX or text)", type=["pdf", "docx", "txt"])

        if uploaded:
            text, upload_error = extracted_upload(uploaded)
            if upload_error:
                st.error(upload_error)
            else:
                show_cv_preview(text, uploaded.name)
            st.caption("The uploaded file is used. Remove it (✕) to paste text instead.")
        else:
            st.caption("No CV at hand? Try a demo:")
            demo_cols = st.columns(len(DEMO_CVS))
            for col, (label, filename) in zip(demo_cols, DEMO_CVS.items()):
                col.button(label, on_click=load_demo, args=(filename,), use_container_width=True)
            if "demo_error" in st.session_state:
                st.error(st.session_state["demo_error"])

            cv_text = st.text_area("...or paste your CV text", height=220, key="cv_text")
            text, upload_error = cv_text, None
            if cv_text.strip():
                words = word_count(cv_text)
                st.caption(f"{words:,} words · {len(cv_text):,} characters")

        st.markdown('<div class="sb-step">2 · Match</div>', unsafe_allow_html=True)
        clicked = st.button("Find matching jobs", type="primary", use_container_width=True,
                            disabled=bool(upload_error))
        if clicked:
            if not text.strip():
                st.warning("Please upload or paste a CV.")
            else:
                try:
                    with st.spinner("Ranking jobs and writing explanations..."):
                        usage_before = read_usage()
                        st.session_state["result"] = get_pipeline().match(text, method=method)
                        st.session_state["usage"] = usage_delta(usage_before, read_usage())
                        st.session_state["used_method"] = method
                except NotImplementedError:
                    st.session_state.pop("result", None)
                    st.error(f"'{method_label(method)}' is not implemented yet. Pick another method.")

    with right:
        st.markdown('<div class="sb-step">3 · Your best matches</div>', unsafe_allow_html=True)
        result = st.session_state.get("result")
        if not result:
            st.markdown(
                '<div class="sb-empty">📄<br><br>Upload or paste a CV and press '
                "<b>Find matching jobs</b>.<br>Your top matches will appear here.</div>",
                unsafe_allow_html=True,
            )
        else:
            matches = result.matches
            n_matched = sum(len((j.get("explanation") or {}).get("matched") or []) for j in matches)
            total = total_time(result.timings)
            m1, m2, m3 = st.columns(3)
            m1.metric("Top postings", len(matches))
            m2.metric("Skills matched", n_matched)
            m3.metric("Time", f"{total:.1f} s" if total is not None else "–")
            st.caption(f"Method: {method_label(st.session_state['used_method'])}")

            if result.fallbacks:
                st.warning(
                    "Some modules are using fallbacks, so these results may not reflect the full pipeline:\n\n"
                    + "\n".join(f"- {f}" for f in result.fallbacks)
                )
            if not matches:
                st.info("No matching jobs found for this CV.")
            show_skill_gap(matches)

            scores = [j["score"] for j in matches if isinstance(j.get("score"), (int, float))]
            fits = relative_fit(scores) if len(scores) == len(matches) else [1.0] * len(matches)
            for rank, (job, fit) in enumerate(zip(matches, fits), start=1):
                render_match(rank, job, fit)

            st.caption(" · ".join(f"{k} {v*1000:.0f} ms" for k, v in result.timings.items()))
            usage = usage_text(st.session_state.get("usage", {}))
            if usage:
                st.caption(usage)

with tab_compare:
    show_compare(text if not upload_error else "")

with tab_eval:
    st.subheader("How the methods compare")
    st.caption("All methods are run on the same gold test set by evaluate.py.")
    show_evaluation()

with tab_about:
    st.subheader("How SkillBridge works")
    st.markdown(
        """
1. **Read the CV**: text is extracted from the PDF, DOCX or text file and cleaned.
2. **Retrieve candidates**: BM25 (keywords) and dense embeddings (meaning, FAISS) each
   rank all jobs; the hybrid search keeps the top 20.
3. **Rerank**: a cross-encoder reads the CV and each candidate together and scores the fit.
   The default method fuses the BM25, dense and reranker rankings with RRF.
4. **Explain**: an LLM compares the CV with each of the top 5 jobs and lists the
   matched and missing skills.

Pick another method in the sidebar to compare it with the TF-IDF and BM25 baselines.
"""
    )
