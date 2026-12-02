# 4. Technical Architecture

Owner: Recep Kamil Fırat. Final text: Dilara's draft, Recep's corrections (`recep-sections-4-5.md`) and Eren's application layer, merged. Written from main with PR #28 (default `hybrid_fused`). Paste over Section 4 in the docx.

Everything runs on the demo machine except the explanation step, which calls the Gemini API in Google's cloud. Models and the dataset are downloaded once from the Hugging Face Hub and cached. One entry point, Pipeline.match() in pipeline.py, connects the components, so the application and the evaluation run exactly the same code.

**Figure: SkillBridge architecture** (`docs/report/architecture.png`) · one query, 7 components, 1 external API.
Solid arrows are the path of one query; the dashed arrow is the one-time download. The highlighted call is the only step that sends data off the machine: the masked CV and one posting per request. After the reranker, an RRF fusion box merges the BM25, dense and reranker ranks into the top 5; if the reranker fails, only BM25 and dense are fused.

**Models.** No precision is set in the code, so the libraries' default (fp32) applies. Each model can be swapped through an environment variable (SKILLBRIDGE_EMBED_MODEL, SKILLBRIDGE_RERANK_MODEL, SKILLBRIDGE_LLM_MODEL).

| Model | Role | Provider | Runs on | Precision |
|---|---|---|---|---|
| sentence-transformers/all-MiniLM-L6-v2 | Dense embeddings | Open source (Hugging Face) | Demo machine, CPU or GPU | fp32 (default) |
| BAAI/bge-reranker-base | Cross-encoder reranker | Open source (Hugging Face) | Demo machine, CPU or GPU | fp32 (default) |
| gemini-3.1-flash-lite | Match explanations | Google, commercial API | Google cloud | Set by the provider |

**Components, in the order the data flows.**

- **Interface (app.py, Streamlit).** The user uploads a CV as PDF or plain text, or pastes it. The page shows the five best postings, each with its score, matched and missing skills and a summary. If a step fell back, the page says so.
- **CV reading and cleaning (data.py).** extract_cv_text() reads PDF, DOCX or plain text, detecting the type from the content; scanned or encrypted PDFs get a clear error message. clean_text() repairs broken characters, normalises Unicode, removes bullets and separators, re-joins hyphenated words and masks e-mail addresses, URLs and phone numbers. Postings are cleaned the same way once, at start-up.
- **Job pool (data.py).** load_jobs() loads the 71 postings of the evaluation pool from a pinned revision of the cnamuangtoun/resume-job-description-fit dataset.
- **Indexing (retrieval.py).** At start-up every posting is embedded with all-MiniLM-L6-v2 and stored in a FAISS IndexFlatIP index (exact inner-product search); a BM25 index (rank-bm25) is built over the same postings. CVs and postings are longer than the model's 256-token input. Each text is split into overlapping whole-word windows sized with the model's own tokenizer (at most 254 tokens plus [CLS]/[SEP], about 50 tokens overlap). Every window is embedded, and the windows are mean-pooled into one L2-normalised vector, so inner product equals cosine similarity. No window is cut by the model (0 of 1,568 windows over the limit, 306 texts checked). The BM25 index uses the same tokenizer as the BM25 baseline (lower-case words, English stop words removed, Unicode letters kept whole so Turkish words are not split). The BM25 inside hybrid is therefore exactly the bm25 baseline: same ranking and scores on 233/233 gold and dev CVs.
- **Candidate retrieval (retrieval.py).** hybrid_search() takes the BM25 ranking and the dense ranking of the CV and fuses them with Reciprocal Rank Fusion (k = 60). Because RRF uses only ranks, the two very different score scales need no tuning. BM25 and dense each rank max(5k, 100) postings (capped at the pool size); RRF fuses the two lists and keeps the top 20.
- **Reranking (rerank.py).** The cross-encoder BAAI/bge-reranker-base reads each CV–posting pair together and re-scores the 20 candidates. The cross-encoder reads at most 512 tokens per pair. With MaxP (Dai & Callan, 2019) it reads the CV's summary and skills (200 tokens) with each 250-token passage of the posting and keeps the best passage score, so no pair is cut.
- **Fusion (pipeline.py, hybrid_fused, the default).** The reranker does not replace the hybrid order. Over the same 20 candidates, the BM25 rank, the dense rank and the reranker rank are fused again with RRF (k = 60), and the top 5 are kept. If the reranker fails, only BM25 and dense are fused and the reason is listed in result.fallbacks.
- **Explanation (explain.py).** For each of the five postings, Gemini returns matched skills, missing skills and a summary as JSON in a fixed schema, at temperature 0, with a prompt that allows only facts written in the two texts. Inputs are cut to 6,000 characters (CV) and 4,000 (posting). Each request has a 20-second timeout and one retry on server errors and timeouts; token usage is recorded for the cost table.
- **Orchestration (pipeline.py).** Pipeline loads and indexes the postings once. match() can run any of six methods (tfidf, bm25, dense, hybrid, hybrid_rerank, hybrid_fused). The default is hybrid_fused. If the reranker or Gemini fails, the user still gets results and the reason is listed in result.fallbacks; in strict mode, used for evaluation, a failure stops the run instead, so a number is never silently measured on a different method.
- **Baselines (baselines.py).** TF-IDF with cosine similarity (scikit-learn) and Okapi BM25 (rank-bm25), with the CV as the query and the postings as documents. They are the comparison methods in Sections 3 and 5.
- **Evaluation (evaluate.py).** Computes Hit@k, Recall@k and MRR against the gold labels. It runs offline and is not on the user's path.

### Application layer (app.py)

Owner: Eren Acar. Written from app.py on main (commit 0d3703d).

app.py only displays results and holds no matching logic. Every query goes through Pipeline.match(), the same call that evaluate.py makes, so the page shows the method we measured. Streamlit runs the whole script again after every click; three choices keep this fast and stable.

- **Loading once.** get_pipeline() is wrapped in st.cache_resource. The first query loads the embedding model and the reranker and indexes the 71 postings; later queries and other browser sessions on the same server reuse that Pipeline.
- **Keeping the result.** The last Result, the method used and the token usage of the query are kept in st.session_state, so changing a widget or opening the evaluation panel does not run the query or call Gemini again.
- **Showing only measured numbers.** The evaluation panel reads results/quality.json and results/cost.json, which evaluate.py writes; no figure is typed into the app. If the files are missing, the panel is hidden.

One query on the page.

- **Input.** A sidebar selector offers the six methods; the default comes from pipeline.DEFAULT_METHOD (hybrid_fused) and is marked "(default)". The CV is uploaded (PDF or .txt, read by pipeline.read_cv() and data.extract_cv_text()), pasted, or loaded with one of two demo buttons (data/demo/cv_normal_en.txt and cv_hard_tr.txt).
- **Checks.** A scanned or encrypted PDF shows the error message from data.py, empty input shows a warning, and a method that is not implemented shows a message instead of stopping the page.
- **Query.** explain.get_usage() is read before and after match(); the difference is the tokens and cost of this query.
- **Result screen.** The method used; a warning that lists result.fallbacks if any step fell back; five cards, each with rank, title (or posting id), score, the first 500 characters of the posting, the summary, matched skills (✅) and missing skills (❌), or "Explanation unavailable"; then the time of each step in ms and the tokens and cost of the query.
